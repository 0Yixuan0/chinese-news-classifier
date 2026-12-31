# -*- coding: utf-8 -*-
"""基线模型：TF-IDF + 逻辑回归（及朴素贝叶斯对比）。

该模块实现传统机器学习文本分类基线：
    1. 使用 jieba 分词后以 TF-IDF 提取特征；
    2. 训练逻辑回归（主基线）与朴素贝叶斯（辅助对比）；
    3. 在测试集上输出准确率、宏平均 F1 等指标与混淆矩阵。

用途：作为与深度模型（BiLSTM、BERT）对比的下界，体现预训练语言模型带来的提升。
"""
from __future__ import annotations

import argparse
import os
import sys

import joblib
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import load_thucnews  # noqa: E402
from utils import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix,
    save_classification_report,
    save_metrics,
)

# 分词函数：jieba 精确模式，空格拼接
def _tokenize(text: str) -> str:
    return " ".join(jieba.cut(text))


def build_pipeline(classifier):
    """构建「分词 -> TF-IDF -> 分类器」流水线。"""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(tokenizer=_tokenize, min_df=2, max_df=0.9)),
            ("clf", classifier),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="TF-IDF + 传统分类器基线")
    parser.add_argument("--classifier", default="lr", choices=["lr", "nb"], help="分类器：lr 逻辑回归 / nb 朴素贝叶斯")
    parser.add_argument("--max_samples", type=int, default=None, help="可选：限制训练样本数以加速实验")
    args = parser.parse_args()

    train, val, test = load_thucnews()
    # 合并训练集与验证集作为基线训练数据（传统模型无需验证集调参）
    train_texts = train.texts + val.texts
    train_labels = train.labels + val.labels
    if args.max_samples:
        train_texts = train_texts[: args.max_samples]
        train_labels = train_labels[: args.max_samples]

    if args.classifier == "lr":
        clf = LogisticRegression(max_iter=500, C=4.0)
        name = "tfidf_lr"
    else:
        clf = MultinomialNB(alpha=0.1)
        name = "tfidf_nb"

    print(f"[{name}] 训练集 {len(train_texts)} 条，开始训练...")
    pipe = build_pipeline(clf)
    pipe.fit(train_texts, train_labels)

    y_pred = pipe.predict(test.texts)
    metrics = compute_metrics(test.labels, y_pred)
    print(f"[{name}] 测试集指标：{metrics}")

    save_metrics(metrics, name)
    save_classification_report(test.labels, y_pred, name)
    plot_confusion_matrix(test.labels, y_pred, name)

    # 保存模型供复现使用
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"), exist_ok=True)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", f"{name}.joblib")
    joblib.dump(pipe, model_path)
    print(f"[{name}] 模型已保存至 {model_path}")


if __name__ == "__main__":
    main()
