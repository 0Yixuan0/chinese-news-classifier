# 基于预训练语言模型的中文新闻主题分类系统

> **代码仓库**：https://github.com/<用户名>/chinese-news-classification
> （请将本项目源码上传至 GitHub/Gitee/GitLab 公开仓库后，在此处填写实际链接）

## 一、项目简介

本项目完成一个**中文新闻主题分类系统**，将新闻文本自动归类为 10 个主题类别：
体育、娱乐、房产、教育、时尚、时政、游戏、社会、科技、财经。

系统实现了**三种由浅入深的技术方案**，通过对比实验展示预训练语言模型的优势：

| 方案 | 技术路线 | 定位 |
|------|----------|------|
| 基线 | TF-IDF + 逻辑回归 / 朴素贝叶斯 | 传统机器学习下界 |
| 中间 | 字符级 BiLSTM | 序列深度模型 |
| 主模型 | bert-base-chinese 微调 + FGM 对抗训练 + 学习率调度 | 预训练语言模型 |

**核心自主设计**：在主模型上引入 **FGM（Fast Gradient Method）对抗训练**与**带 warmup 的线性学习率衰减**，提升模型鲁棒性与泛化能力，并对比有无对抗训练的效果差异。

---

## 二、环境依赖与安装

- Python 3.10 及以上（本项目在 3.13 上验证）
- 推荐使用 NVIDIA GPU（CUDA 12.x），也可 CPU 运行（仅更慢）

```bash
# 1. 创建虚拟环境（可选）
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 PyTorch（按官网选择与本机 CUDA 匹配的版本，CUDA 12.8 示例）
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

依赖清单见 [`requirements.txt`](requirements.txt)。

---

## 三、数据集

使用 **THUCNews** 中文新闻分类数据集的 10 类子集（经典 cnews 划分）：

- 训练集 50,000 条，验证集 5,000 条，测试集 10,000 条（各类均衡）
- 字段：`text`（新闻正文）、`label`（0-9 类别编号）

### 数据准备

将三个 Arrow 数据文件放入 `data/raw/` 目录：

```
data/raw/
├── thuc_news-train.arrow
├── thuc_news-validation.arrow
└── thuc_news-test.arrow
```

数据来源与下载说明（示例，二选一）：

- 通过 HuggingFace 镜像下载（国内推荐）：
  - `https://hf-mirror.com/datasets/seamew/THUCNews/resolve/main/thuc_news-train.arrow`
  - `https://hf-mirror.com/datasets/seamew/THUCNews/resolve/main/thuc_news-validation.arrow`
  - `https://hf-mirror.com/datasets/seamew/THUCNews/resolve/main/thuc_news-test.arrow`
- 或使用 `datasets` 库加载（需能访问 HuggingFace）：

```python
from datasets import load_dataset
ds = load_dataset("seamew/THUCNews")
```

---

## 四、运行教程与使用说明

### 1. 基线模型（TF-IDF + 逻辑回归）

```bash
cd src
python baseline_tfidf.py --classifier lr    # 逻辑回归（主基线）
python baseline_tfidf.py --classifier nb    # 朴素贝叶斯（对比）
```

### 2. BiLSTM 模型

```bash
cd src
python bilstm.py --epochs 8 --batch_size 256
```

### 3. BERT + FGM 主模型

```bash
cd src
python bert_fgm.py --use_fgm --epochs 4 --batch_size 32 --lr 2e-5
```

- `--use_fgm`：启用 FGM 对抗训练；去掉该参数则训练普通 BERT 以作消融对比
- `--epsilon`：FGM 扰动强度（默认 0.5）

### 4. 一键运行全部模型

```bash
python run_all.py                       # 依次运行三个方案
python run_all.py --skip-baseline       # 跳过基线
```

所有结果（指标 JSON、分类报告、混淆矩阵、训练曲线）输出到 `results/` 目录。

---

## 五、项目目录结构

```
.
├── README.md                 # 本说明文档
├── requirements.txt          # 依赖清单
├── run_all.py                # 一键训练与结果汇总
├── data/
│   └── raw/                  # 原始 Arrow 数据文件
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # 数据加载与预处理
│   ├── utils.py              # 评估指标与可视化工具
│   ├── baseline_tfidf.py     # TF-IDF + 传统分类器基线
│   ├── bilstm.py             # BiLSTM 模型
│   └── bert_fgm.py           # BERT + FGM 对抗训练 + 学习率调度
├── models/                   # 训练得到的模型权重
└── results/                  # 实验输出（指标、混淆矩阵、曲线）
```

---

## 六、实验结果样例

> 注：以下为在 THUCNews 测试集（10,000 条）上的实测结果。

### 测试集指标对比

| 模型 | 准确率 | 宏平均精确率 | 宏平均召回率 | 宏平均 F1 |
|------|--------|-------------|-------------|-----------|
| TF-IDF + 朴素贝叶斯 | 0.8969 | 0.8975 | 0.8969 | 0.8967 |
| TF-IDF + 逻辑回归 | 0.9251 | 0.9254 | 0.9251 | 0.9249 |
| BiLSTM | 0.9111 | 0.9121 | 0.9111 | 0.9108 |
| BERT（无对抗训练） | 0.9546 | 0.9550 | 0.9546 | 0.9544 |
| **BERT + FGM（主模型）** | **0.9615** | **0.9616** | **0.9615** | **0.9612** |

### 可视化

- 各模型混淆矩阵：`results/*_confusion_matrix.png`
- 训练曲线：`results/*_training_curves.png`

---

## 七、可复现性说明

- 固定随机种子（`--seed 42`），BERT 训练结果可复现
- 数据划分固定（train/validation/test 由数据集给定）
- 详细超参数见各脚本 `argparse` 默认值与实验报告

---

## 八、大模型使用情况说明

详见实验报告第八章。本项目将大模型（如 DeepSeek、GPT 系列）仅作为**辅助工具**使用，用于思路梳理、代码调试与文档润色；核心模型设计、实验分析与结果解读均由组员独立完成。
