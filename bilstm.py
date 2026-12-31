# -*- coding: utf-8 -*-
"""BiLSTM 文本分类模型。

实现「字嵌入 + 双向 LSTM + 池化 + 全连接」的中文文本分类模型，作为
传统基线与 BERT 之间的中间方案，用于展示序列建模能力的递进提升。

结构：
    Embedding(字符级) -> BiLSTM -> [max-pool + mean-pool 拼接] -> Dropout -> Linear -> Softmax
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import NUM_CLASSES, load_thucnews  # noqa: E402
from utils import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix,
    plot_training_curves,
    save_classification_report,
    save_metrics,
)

PAD_IDX = 0
UNK_IDX = 1
MAX_LEN = 128


def build_vocab(texts, min_freq=1, max_vocab=50000):
    """按字符频率构建词表，返回 {char: idx}。"""
    counter = Counter()
    for t in texts:
        counter.update(t)
    vocab = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
    for char, freq in counter.most_common():
        if freq < min_freq or len(vocab) >= max_vocab:
            continue
        if char not in vocab:
            vocab[char] = len(vocab)
    return vocab


def encode_texts(texts, vocab, max_len=MAX_LEN):
    """将文本列表编码为定长整数序列（截断或填充）。"""
    ids = []
    for t in texts:
        seq = [vocab.get(c, UNK_IDX) for c in t[:max_len]]
        if len(seq) < max_len:
            seq = seq + [PAD_IDX] * (max_len - len(seq))
        ids.append(seq)
    return torch.tensor(ids, dtype=torch.long)


class BiLSTMModel(nn.Module):
    """字符级 BiLSTM 分类器。"""

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=2,
                 num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2 * 2, num_classes)  # max-pool + mean-pool 拼接

    def forward(self, x):
        emb = self.embedding(x)                      # (B, L, E)
        out, _ = self.lstm(emb)                      # (B, L, 2H)
        max_pool = out.max(dim=1).values             # (B, 2H)
        mean_pool = out.mean(dim=1)                  # (B, 2H)
        pooled = torch.cat([max_pool, mean_pool], dim=1)  # (B, 4H)
        return self.fc(self.dropout(pooled))


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds = []
    for x, _ in loader:
        x = x.to(device)
        preds.append(model(x).argmax(1).cpu())
    return torch.cat(preds).tolist()


def main():
    parser = argparse.ArgumentParser(description="BiLSTM 中文文本分类")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    train, val, test = load_thucnews()

    print("构建词表...")
    vocab = build_vocab(train.texts)
    print(f"词表大小：{len(vocab)}")

    train_x = encode_texts(train.texts, vocab)
    train_y = torch.tensor(train.labels, dtype=torch.long)
    val_x = encode_texts(val.texts, vocab)
    val_y = torch.tensor(val.labels, dtype=torch.long)
    test_x = encode_texts(test.texts, vocab)
    test_y = torch.tensor(test.labels, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=args.batch_size)

    model = BiLSTMModel(len(vocab), embed_dim=args.embed_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch}/{args.epochs} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    y_pred = predict(model, test_loader, device)
    metrics = compute_metrics(test.labels, y_pred)
    print(f"[bilstm] 测试集指标：{metrics}")

    save_metrics(metrics, "bilstm")
    save_classification_report(test.labels, y_pred, "bilstm")
    plot_confusion_matrix(test.labels, y_pred, "bilstm")
    plot_training_curves(history, "BiLSTM")

    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"), exist_ok=True)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "bilstm.pt")
    torch.save({"state_dict": best_state, "vocab": vocab, "args": vars(args)}, model_path)
    print(f"[bilstm] 模型已保存至 {model_path}")


if __name__ == "__main__":
    main()
