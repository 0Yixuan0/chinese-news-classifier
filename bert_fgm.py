# -*- coding: utf-8 -*-
"""基于预训练语言模型 BERT 的中文新闻分类（含 FGM 对抗训练 + 学习率调度）。

本模块是本项目的主模型，核心设计包括：

1. 模型结构：bert-base-chinese 编码器 + 单层全连接分类头；
2. 对抗训练：使用 FGM（Fast Gradient Method）在词向量层注入扰动，
   提升模型对输入扰动的鲁棒性与泛化能力；
3. 学习率调度：采用带 warmup 的线性衰减（get_linear_schedule_with_warmup），
   使训练前期稳定、后期精细收敛；
4. 训练策略：早停（基于验证集 macro-F1）保存最优权重，避免过拟合。

可复现说明：固定随机种子，保证结果可重复。
"""
from __future__ import annotations

import argparse
import os
import random
import sys

# 国内网络建议使用 HuggingFace 镜像下载预训练模型；如已配置官方源可注释掉。
if not os.environ.get("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 将 HuggingFace 缓存目录重定向到工作区，避免写用户主目录失败
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(_WORKSPACE, ".hf_cache"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_WORKSPACE, ".hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(_WORKSPACE, ".hf_cache"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import NUM_CLASSES, load_thucnews  # noqa: E402
from utils import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix,
    plot_training_curves,
    save_classification_report,
    save_metrics,
)

MODEL_NAME = "bert-base-chinese"
MAX_LEN = 128


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    """将文本一次性批量编码为 BERT 输入张量（预 tokenize，训练时只做索引切片）。"""

    def __init__(self, texts, labels, tokenizer: BertTokenizer, max_len: int = MAX_LEN):
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        # 批量编码全部文本，避免训练时逐条 tokenize 成为瓶颈
        encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.token_type_ids = encodings["token_type_ids"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "token_type_ids": self.token_type_ids[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class FGM:
    """Fast Gradient Method 对抗训练。

    在 embedding 上沿损失梯度方向施加扰动，使模型在对抗样本下依然预测正确。
    用法：
        fgm = FGM(model)
        # 正常前向 + 反向得到梯度后：
        fgm.attack(epsilon=0.5)
        # 再前向一次并反向累加梯度：
        loss_adv.backward()
        fgm.restore()
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.backup = {}

    def attack(self, epsilon: float = 0.5, emb_name: str = "word_embeddings"):
        # 找出需要扰动的参数：bert 的词嵌入层权重
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name: str = "word_embeddings"):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def train_epoch(model, loader, optimizer, scheduler, criterion, device, fgm, use_fgm, epsilon):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        loss = criterion(outputs.logits, labels)
        loss.backward()

        # FGM 对抗训练：注入扰动后二次前向，累加对抗梯度
        if use_fgm:
            fgm.attack(epsilon=epsilon)
            outputs_adv = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            loss_adv = criterion(outputs_adv.logits, labels)
            loss_adv.backward()
            fgm.restore()

        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        loss = criterion(outputs.logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds = outputs.logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
    preds = torch.cat(all_preds).tolist()
    labels = torch.cat(all_labels).tolist()
    return total_loss / total, correct / total, preds, labels


def main():
    parser = argparse.ArgumentParser(description="BERT + FGM 中文新闻分类")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--use_fgm", action="store_true", default=False, help="是否启用 FGM 对抗训练")
    parser.add_argument("--epsilon", type=float, default=0.5, help="FGM 扰动强度")
    parser.add_argument("--patience", type=int, default=2, help="早停耐心轮数")
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"使用设备：{device}")

    train, val, test = load_thucnews()
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_loader = DataLoader(
        TextDataset(train.texts, train.labels, tokenizer, args.max_len),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TextDataset(val.texts, val.labels, tokenizer, args.max_len),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        TextDataset(test.texts, test.labels, tokenizer, args.max_len),
        batch_size=args.batch_size,
    )

    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss()
    fgm = FGM(model)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_f1 = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, fgm, args.use_fgm, args.epsilon
        )
        va_loss, va_acc, va_preds, va_labels = evaluate(model, val_loader, criterion, device)
        va_f1 = compute_metrics(va_labels, va_preds)["macro_f1"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch}/{args.epochs} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}")

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"早停：验证集 F1 连续 {args.patience} 轮未提升，停止训练。")
                break

    # 载入最优权重评估测试集
    model.load_state_dict(best_state)
    model.to(device)
    _, _, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(test_labels, test_preds)
    name = "bert_fgm" if args.use_fgm else "bert"
    print(f"[{name}] 测试集指标：{metrics}")

    save_metrics(metrics, name)
    save_classification_report(test_labels, test_preds, name)
    plot_confusion_matrix(test_labels, test_preds, name)
    plot_training_curves(history, name.upper())

    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"), exist_ok=True)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", f"{name}.pt")
    torch.save({"state_dict": best_state, "args": vars(args)}, model_path)
    print(f"[{name}] 模型已保存至 {model_path}")


if __name__ == "__main__":
    main()
