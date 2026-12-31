# -*- coding: utf-8 -*-
"""下载 THUCNews 中文新闻分类数据集（10 类）到 data/raw/ 目录。

数据来源：HuggingFace 数据集 seamew/THUCNews（THUCNews 10 类子集，
train 50000 / validation 5000 / test 10000，各类均衡）。

使用方式：
    python scripts/download_data.py

国内网络建议使用 HF 镜像（脚本默认已配置 hf-mirror.com）。
"""
from __future__ import annotations

import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")

# 使用国内镜像加速下载（可改为 https://huggingface.co 官方源）
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
BASE = f"{MIRROR}/datasets/seamew/THUCNews/resolve/main"

FILES = {
    "thuc_news-train.arrow": "train",
    "thuc_news-validation.arrow": "validation",
    "thuc_news-test.arrow": "test",
}


def download(url: str, dst: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            block = r.read(1024 * 1024)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MB", end="")
        print()


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    for filename, _ in FILES.items():
        dst = os.path.join(RAW_DIR, filename)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[skip] {filename} 已存在")
            continue
        url = f"{BASE}/{filename}"
        print(f"[download] {filename}")
        for attempt in range(5):
            try:
                download(url, dst)
                print(f"  完成，{os.path.getsize(dst)} 字节")
                break
            except Exception as e:
                print(f"  尝试 {attempt + 1} 失败：{type(e).__name__} {e}")
                if os.path.exists(dst):
                    os.remove(dst)
                import time

                time.sleep(5)
    print("数据下载完成。")


if __name__ == "__main__":
    main()
