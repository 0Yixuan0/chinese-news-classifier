# -*- coding: utf-8 -*-
"""一键运行脚本：依次训练三个模型并汇总对比结果。

用法：
    python run_all.py                # 依次运行 TF-IDF+LR、BiLSTM、BERT+FGM
    python run_all.py --skip-baseline --skip-bilstm   # 只跑 BERT

运行前提：
    1. 已按 README 将 THUCNews 数据集放到 data/raw/ 目录；
    2. 已 pip install -r requirements.txt 并装好 PyTorch。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")


def run(cmd: list, step: str) -> None:
    print(f"\n{'=' * 60}\n>>> {step}\n{'=' * 60}")
    subprocess.run(cmd, cwd=SRC, check=True)


def summarize() -> None:
    """汇总各模型的测试集指标并打印对比表。"""
    results_dir = os.path.join(ROOT, "results")
    names = ["tfidf_lr", "tfidf_nb", "bilstm", "bert", "bert_fgm"]
    print(f"\n{'=' * 60}\n>>> 结果汇总\n{'=' * 60}")
    print(f"{'模型':<12}{'准确率':>10}{'宏平均P':>10}{'宏平均R':>10}{'宏平均F1':>10}")
    summary = {}
    for name in names:
        path = os.path.join(results_dir, f"{name}_metrics.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        summary[name] = m
        print(f"{name:<12}{m['accuracy']:>10.4f}{m['macro_precision']:>10.4f}"
              f"{m['macro_recall']:>10.4f}{m['macro_f1']:>10.4f}")
    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n汇总已保存至 {os.path.join(results_dir, 'summary.json')}")


def main():
    parser = argparse.ArgumentParser(description="一键训练并汇总")
    parser.add_argument("--skip-baseline", action="store_true", help="跳过 TF-IDF 基线")
    parser.add_argument("--skip-bilstm", action="store_true", help="跳过 BiLSTM")
    parser.add_argument("--skip-bert", action="store_true", help="跳过 BERT")
    args = parser.parse_args()

    py = sys.executable
    if not args.skip_baseline:
        run([py, "baseline_tfidf.py", "--classifier", "lr"], "TF-IDF + 逻辑回归")
        run([py, "baseline_tfidf.py", "--classifier", "nb"], "TF-IDF + 朴素贝叶斯")
    if not args.skip_bilstm:
        run([py, "bilstm.py"], "BiLSTM")
    if not args.skip_bert:
        run([py, "bert_fgm.py", "--use_fgm"], "BERT + FGM（主模型）")
        run([py, "bert_fgm.py"], "BERT（无对抗训练，消融对比）")

    summarize()


if __name__ == "__main__":
    main()
