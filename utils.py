# -*- coding: utf-8 -*-
"""公共工具：模型评估指标计算与结果可视化。"""
from __future__ import annotations

import json
import os
from typing import Dict, List

# 将 matplotlib 缓存目录重定向到工作区，避免在受限环境写用户主目录失败
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_WORKSPACE, ".tmp", "mplconfig"))

import matplotlib
matplotlib.use("Agg")  # 无显示环境下保存图片
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 配置中文字体，避免混淆矩阵/曲线中的中文显示为方块
for _font_path in (
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
):
    if os.path.exists(_font_path):
        font_manager.fontManager.addfont(_font_path)
        _font_name = font_manager.FontProperties(fname=_font_path).get_name()
        plt.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        break
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_loader import CLASS_NAMES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """计算多分类宏观指标。

    返回:
        含 accuracy / macro-precision / macro-recall / macro-f1 的字典。
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_classification_report(y_true: List[int], y_pred: List[int], model_name: str) -> str:
    """生成并保存 sklearn 分类报告（含各类别指标）。"""
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    path = os.path.join(RESULTS_DIR, f"{model_name}_classification_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    return path


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], model_name: str) -> str:
    """绘制混淆矩阵并保存为 PNG。"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="真实类别",
        xlabel="预测类别",
        title=f"{model_name} 混淆矩阵",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(history: Dict[str, List[float]], model_name: str) -> str:
    """绘制训练/验证损失与准确率曲线。

    history 需包含键：train_loss / val_loss / train_acc / val_acc（等长列表）。
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="训练损失", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="验证损失", marker="s")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} 损失曲线")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="训练准确率", marker="o")
    axes[1].plot(epochs, history["val_acc"], label="验证准确率", marker="s")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} 准确率曲线")
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, f"{model_name}_training_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_metrics(metrics: Dict[str, float], model_name: str) -> str:
    """将指标字典保存为 JSON 文件。"""
    path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return path
