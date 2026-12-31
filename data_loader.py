# -*- coding: utf-8 -*-
"""数据加载与预处理模块。

从 THUCNews 中文新闻分类数据集（10 类）加载训练/验证/测试集。
数据集原始格式为 Arrow 文件，包含 text（新闻正文）与 label（0-9 类别编号）两列。

类别映射（THUCNews 10 类标准划分）：
    0 体育  1 娱乐  2 房产  3 教育  4 时尚
    5 时政  6 游戏  7 社会  8 科技  9 财经
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

import pyarrow as pa

# 类别中文名（下标与 label 一一对应）
CLASS_NAMES = [
    "体育", "娱乐", "房产", "教育", "时尚",
    "时政", "游戏", "社会", "科技", "财经",
]

NUM_CLASSES = len(CLASS_NAMES)

# 数据文件相对位置
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")

_SPLIT_FILES = {
    "train": "thuc_news-train.arrow",
    "validation": "thuc_news-validation.arrow",
    "test": "thuc_news-test.arrow",
}


@dataclass
class Dataset:
    """简单的数据容器，保存文本与标签。"""

    texts: List[str]
    labels: List[int]

    def __len__(self) -> int:
        return len(self.labels)


def _read_arrow(path: str) -> Dataset:
    """读取单个 Arrow 文件，返回文本列表与标签列表。

    数据文件为 Arrow IPC stream 格式（HuggingFace datasets 导出格式），
    使用 open_stream 读取；同时兼容 file 格式（open_file）。
    """
    try:
        reader = pa.ipc.open_stream(path)
    except pa.ArrowInvalid:
        reader = pa.ipc.open_file(path)
    table = reader.read_all()
    texts = table.column("text").to_pylist()
    labels = table.column("label").to_pylist()
    return Dataset(texts=texts, labels=[int(x) for x in labels])


def load_thucnews() -> Tuple[Dataset, Dataset, Dataset]:
    """加载 THUCNews 训练集、验证集、测试集。

    返回:
        (train, validation, test) 三个 Dataset 对象。
    """
    result = []
    for split in ("train", "validation", "test"):
        path = os.path.join(_DATA_DIR, _SPLIT_FILES[split])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"未找到数据文件 {path}，请先按 README 下载数据集到 data/raw/ 目录。"
            )
        result.append(_read_arrow(path))
    return result[0], result[1], result[2]


def label_name(label: int) -> str:
    """返回类别编号对应的中文名。"""
    return CLASS_NAMES[label]


def print_dataset_info(train: Dataset, validation: Dataset, test: Dataset) -> None:
    """打印数据集规模与类别分布概况，用于报告与日志。"""
    print(f"训练集 {len(train)} 条，验证集 {len(validation)} 条，测试集 {len(test)} 条")
    print(f"类别数：{NUM_CLASSES} -> {CLASS_NAMES}")
