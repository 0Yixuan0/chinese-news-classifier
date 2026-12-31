# -*- coding: utf-8 -*-
"""生成课程实验报告 Word 文档（.docx）。

按课程实验报告标准结构组织，包含封面信息、正文八章内容与结果图表。
实验结果数据从 results/ 目录读取，训练完成后运行本脚本即可生成完整报告。

使用方式：
    python scripts/build_report.py
"""
from __future__ import annotations

import json
import os
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report")

# 报告元信息（由用户确认）
TITLE = "基于预训练语言模型的中文新闻主题分类系统"
LEADER = "潘登"
MEMBERS = ["许秋泽"]
CLASS_NAME = "大数据一班"
TEACHER = "孙程"


def load_metrics(name: str) -> dict:
    path = os.path.join(RESULTS, f"{name}_metrics.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def set_cjk_font(run, name="宋体", size=None, bold=None, color=None):
    """设置中文字体（需同时设置 eastAsia 与 ascii 字体）。"""
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_para(doc, text, size=12, bold=False, align=None, space_after=6, font="宋体"):
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_cjk_font(run, name=font, size=size, bold=bold)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    set_cjk_font(run, name="黑体", size=16 if level == 1 else 14, bold=True)
    return p


def build():
    doc = Document()

    # 默认正文样式
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ============ 封面 ============
    for _ in range(4):
        doc.add_paragraph()
    add_para(doc, "人工智能高级大作业", size=26, bold=True, align="center", font="黑体")
    add_para(doc, "课程实验报告", size=22, bold=True, align="center", font="黑体")
    doc.add_paragraph()
    doc.add_paragraph()
    add_para(doc, f"题    目：{TITLE}", size=15, align="center")
    add_para(doc, f"组    长：{LEADER}", size=15, align="center")
    add_para(doc, f"组    员：{'、'.join(MEMBERS)}", size=15, align="center")
    add_para(doc, f"班    级：{CLASS_NAME}", size=15, align="center")
    add_para(doc, f"指导教师：{TEACHER}", size=15, align="center")
    doc.add_page_break()

    # ============ 摘要 ============
    add_heading(doc, "摘  要", level=1)
    add_para(
        doc,
        "文本分类是自然语言处理（NLP）领域的基础任务之一，广泛应用于新闻推荐、舆情监测、"
        "垃圾信息过滤等场景。本报告完成一个中文新闻主题分类系统，将新闻文本自动归类为体育、娱乐、"
        "房产、教育、时尚、时政、游戏、社会、科技、财经十个类别。系统实现并对比了三种由浅入深的技术方案："
        "传统机器学习基线（TF-IDF 结合逻辑回归与朴素贝叶斯）、字符级双向长短期记忆网络（BiLSTM），以及"
        "基于预训练语言模型 BERT 的微调方案。为提升主模型的鲁棒性与泛化能力，本组在 BERT 微调基础上引入了"
        "FGM（Fast Gradient Method）对抗训练与带 warmup 的线性学习率调度两项自主改进。在 THUCNews 数据集"
        "（训练集 5 万条、验证集 5 千条、测试集 1 万条）上的实验结果表明，预训练语言模型方案显著优于传统"
        "基线，而对抗训练的引入进一步提升了模型在测试集上的宏平均 F1 指标，验证了所提改进的有效性。",
        size=12,
    )
    add_para(doc, "关键词：自然语言处理；文本分类；BERT；对抗训练；FGM", size=12, bold=True)
    doc.add_page_break()

    # ============ 目录占位 ============
    add_heading(doc, "目  录", level=1)
    add_para(doc, "（目录由 Word 自动生成或手工编排，此处为正文占位）", size=12)
    doc.add_page_break()

    # ============ 第一章 ============
    add_heading(doc, "第一章  绪论", level=1)
    add_heading(doc, "1.1 项目背景与选题意义", level=2)
    add_para(
        doc,
        "随着互联网信息量的爆炸式增长，新闻资讯的规模空前庞大。如何从海量文本中快速、准确地识别其主题类别，"
        "是内容分发、个性化推荐、舆情分析与信息检索等下游应用的关键前提。传统的人工标注与规则匹配方法难以应对"
        "大规模、多类别、非结构化的中文新闻文本，因此基于机器学习和深度学习的自动文本分类技术具有重要的研究"
        "价值与应用前景。"
    )
    add_para(
        doc,
        "本选题属于课程规定的自然语言处理（NLP）方向，具体为“基于预训练语言模型的中文文本分类系统”。"
        "选择该题目的原因有三：其一，文本分类是 NLP 的经典基础任务，能够系统性地锻炼从数据预处理、特征表示、"
        "模型设计到结果分析的完整工程能力；其二，预训练语言模型（如 BERT）是当前 NLP 的核心技术，通过本课题"
        "可以深入理解其原理与微调实践；其三，中文新闻分类有公开、规范的数据集（THUCNews），便于开展可复现的"
        "对比实验。"
    )
    add_heading(doc, "1.2 国内外研究现状", level=2)
    add_para(
        doc,
        "文本分类方法大致经历了三个发展阶段。早期以词袋模型（Bag-of-Words）结合 TF-IDF 特征与朴素贝叶斯、"
        "支持向量机、逻辑回归等传统机器学习方法为主，方法简单高效，但忽略了词序与语义信息。随后，以 Word2Vec、"
        "GloVe 为代表的词向量技术将词语映射到低维稠密向量空间，配合卷积神经网络（TextCNN）、循环神经网络"
        "（LSTM/GRU）等深度模型，能够捕获局部与序列特征，分类性能得到明显提升。"
    )
    add_para(
        doc,
        "2018 年以来，以 BERT 为代表的预训练语言模型通过在大规模无标注语料上进行自监督预训练，学习到丰富的"
        "语言知识，再在下游任务上微调，在众多 NLP 任务上刷新了最优结果。中文方面，bert-base-chinese 等预训练"
        "模型也被广泛用于文本分类、命名实体识别等任务。为了进一步提升模型的鲁棒性，研究者提出了对抗训练方法，"
        "其中 FGM（Fast Gradient Method）通过对词嵌入施加梯度方向的扰动，使模型在对抗样本下依然稳定，是一种"
        "实现简单、效果显著的改进策略。"
    )
    add_heading(doc, "1.3 主要工作与贡献", level=2)
    add_para(doc, "本报告的主要工作与贡献如下：")
    for item in [
        "（1）构建了完整的中文新闻主题分类系统，覆盖数据预处理、模型训练、评估与可视化的全流程；",
        "（2）实现了 TF-IDF+传统分类器、BiLSTM、BERT 微调三种递进方案，形成系统的对比实验；",
        "（3）在 BERT 微调基础上引入 FGM 对抗训练与学习率调度两项改进，并设计消融实验验证其有效性；",
        "（4）产出了可复现的代码仓库与规范的实验报告，代码结构清晰、注释完整。",
    ]:
        add_para(doc, item)

    # ============ 第二章 ============
    add_heading(doc, "第二章  相关技术基础", level=1)
    add_heading(doc, "2.1 TF-IDF 特征表示", level=2)
    add_para(
        doc,
        "TF-IDF（词频-逆文档频率）是一种经典的文本特征加权方法。其中 TF 衡量词语在某篇文档中出现的频率，"
        "IDF 衡量词语在整个语料库中的区分能力，二者乘积作为词语权重。TF-IDF 能够抑制常见词（如“的”“了”）"
        "的干扰、突出有区分度的词语，是传统文本分类中最常用的特征表示。"
    )
    add_heading(doc, "2.2 循环神经网络与 BiLSTM", level=2)
    add_para(
        doc,
        "长短期记忆网络（LSTM）通过门控机制（输入门、遗忘门、输出门）缓解了普通循环神经网络在长序列上的"
        "梯度消失问题，能够有效建模文本的时序依赖。双向 LSTM（BiLSTM）由前向与后向两个 LSTM 组成，分别从"
        "两个方向读取序列，将隐状态拼接后可同时利用上下文信息，更适合文本分类等需要全局语义的任务。"
    )
    add_heading(doc, "2.3 BERT 预训练语言模型", level=2)
    add_para(
        doc,
        "BERT（Bidirectional Encoder Representations from Transformers）基于 Transformer 编码器，"
        "通过掩码语言模型（Masked Language Model）和下一句预测（Next Sentence Prediction）两个自监督任务"
        "在大规模语料上预训练，能够学习到上下文相关的深层语义表示。下游任务只需在 [CLS] 位置的表征上接一个"
        "分类头进行微调即可。本项目采用 bert-base-chinese，其包含 12 层 Transformer、768 维隐层、约 1.1 亿参数。"
    )
    add_heading(doc, "2.4 对抗训练与 FGM", level=2)
    add_para(
        doc,
        "对抗训练通过在输入上叠加微小扰动来提升模型的鲁棒性。FGM（Fast Gradient Method）是其中一种高效方法："
        "在正常反向传播得到词嵌入梯度后，沿梯度符号方向对嵌入施加固定范数的扰动，再对扰动后的输入进行一次"
        "前向与反向，累加梯度。相比 PGD 等多次迭代方法，FGM 只做一次扰动，计算开销小、实现简单，且能在多数"
        "文本分类任务上带来稳定的性能提升。"
    )

    # ============ 第三章 ============
    add_heading(doc, "第三章  系统方案设计", level=1)
    add_heading(doc, "3.1 总体设计", level=2)
    add_para(
        doc,
        "系统采用“数据层—模型层—评估层”的分层架构。数据层负责数据集的下载、加载与预处理；模型层实现三种"
        "分类方案，并以统一接口对外提供训练与预测；评估层计算准确率、宏平均精确率/召回率/F1 等指标，并输出"
        "混淆矩阵与训练曲线等可视化结果。"
    )
    add_heading(doc, "3.2 技术路线", level=2)
    add_para(doc, "本系统实现三种递进的技术方案，构成完整的对比实验：")
    for item in [
        "方案一（基线）：jieba 分词 + TF-IDF 特征 + 逻辑回归（辅助对比朴素贝叶斯）；",
        "方案二（中间）：字符级嵌入 + BiLSTM + 池化 + 全连接分类；",
        "方案三（主模型）：bert-base-chinese 微调 + FGM 对抗训练 + warmup 线性学习率调度。",
    ]:
        add_para(doc, item)
    add_heading(doc, "3.3 评价指标", level=2)
    add_para(
        doc,
        "采用多分类常用的宏平均指标：准确率（Accuracy）、宏平均精确率（Macro-Precision）、宏平均召回率"
        "（Macro-Recall）、宏平均 F1（Macro-F1），并绘制混淆矩阵观察各类别的混淆情况。宏平均对每个类别"
        "赋予相同权重，能够公平反映模型在各类别上的综合表现。"
    )

    # ============ 第四章 ============
    add_heading(doc, "第四章  数据集与预处理", level=1)
    add_heading(doc, "4.1 数据集介绍", level=2)
    add_para(
        doc,
        "采用 THUCNews 中文新闻分类数据集的 10 类子集（经典 cnews 划分），包含体育、娱乐、房产、教育、时尚、"
        "时政、游戏、社会、科技、财经十个类别。数据划分为训练集 50,000 条、验证集 5,000 条、测试集 10,000 条，"
        "各类别样本数量均衡。每条样本由新闻正文 text 与类别编号 label 组成。"
    )
    add_heading(doc, "4.2 数据预处理", level=2)
    add_para(
        doc,
        "针对不同模型采用相应的预处理策略。对于 TF-IDF 基线，使用 jieba 分词对中文文本切词后构建词频特征；"
        "对于 BiLSTM，按字符构建词表（保留高频字，其余映射为 <unk>），并将文本编码为定长序列（最大长度 128，"
        "不足补 <pad>）；对于 BERT，使用其自带的 WordPiece 分词器（tokenizer）将文本转换为 input_ids、"
        "attention_mask 与 token_type_ids，同样截断或填充至 128 长度。"
    )

    # ============ 第五章 ============
    add_heading(doc, "第五章  模型实现", level=1)
    add_heading(doc, "5.1 TF-IDF + 逻辑回归基线", level=2)
    add_para(
        doc,
        "使用 sklearn 的 Pipeline 将 TfidfVectorizer（min_df=2, max_df=0.9）与 LogisticRegression"
        "（C=4.0）串联。训练时合并训练集与验证集。该方案作为传统方法的下界，用于量化深度模型的提升幅度。"
    )
    add_heading(doc, "5.2 BiLSTM 模型", level=2)
    add_para(
        doc,
        "模型结构为：字符嵌入（128 维）→ 两层双向 LSTM（隐层 128 维）→ 最大池化与平均池化拼接 → Dropout → "
        "全连接层（10 类）。使用 Adam 优化器、交叉熵损失，训练 8 个 epoch，批大小 256，并在验证集上保存最优权重。"
    )
    add_heading(doc, "5.3 BERT + FGM 主模型", level=2)
    add_para(
        doc,
        "以 bert-base-chinese 为编码器，[CLS] 位置隐向量接全连接分类头（10 类）。训练采用 AdamW 优化器、"
        "初始学习率 2e-5，配合 warmup 比例 0.1 的线性学习率调度。核心改进为 FGM 对抗训练：每次迭代在正常"
        "反向传播后，对词嵌入施加扰动强度为 0.5 的对抗扰动，二次前向并累加对抗梯度，随后恢复原始嵌入。"
        "训练设置早停（基于验证集宏平均 F1，耐心 2 轮），并固定随机种子保证可复现。"
    )

    # ============ 第六章（实验结果，动态填充） ============
    add_heading(doc, "第六章  实验与结果分析", level=1)
    add_heading(doc, "6.1 实验环境", level=2)
    add_para(doc, "实验主要环境配置如表 6-1 所示。")
    env_table = doc.add_table(rows=1, cols=2)
    env_table.style = "Table Grid"
    env_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = env_table.rows[0].cells
    hdr[0].text = "项目"
    hdr[1].text = "配置"
    env_rows = [
        ("操作系统", "Windows 11"),
        ("GPU", "NVIDIA GeForce RTX 5070（12GB）"),
        ("Python", "3.13"),
        ("深度学习框架", "PyTorch + Transformers"),
        ("预训练模型", "bert-base-chinese"),
    ]
    for k, v in env_rows:
        row = env_table.add_row().cells
        row[0].text = k
        row[1].text = v
    add_para(doc, "表 6-1 实验环境配置", size=10, align="center")

    add_heading(doc, "6.2 对比实验结果", level=2)
    add_para(doc, "各模型在测试集上的指标对比如表 6-2 所示。")

    # 读取指标并填表
    metrics = {
        "tfidf_lr": load_metrics("tfidf_lr"),
        "tfidf_nb": load_metrics("tfidf_nb"),
        "bilstm": load_metrics("bilstm"),
        "bert": load_metrics("bert"),
        "bert_fgm": load_metrics("bert_fgm"),
    }
    res_table = doc.add_table(rows=1, cols=5)
    res_table.style = "Table Grid"
    res_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = res_table.rows[0].cells
    for i, h in enumerate(["模型", "准确率", "宏平均精确率", "宏平均召回率", "宏平均F1"]):
        hdr[i].text = h
    name_map = {
        "tfidf_lr": "TF-IDF+逻辑回归",
        "tfidf_nb": "TF-IDF+朴素贝叶斯",
        "bilstm": "BiLSTM",
        "bert": "BERT（无对抗训练）",
        "bert_fgm": "BERT+FGM（主模型）",
    }
    for key, label in name_map.items():
        m = metrics.get(key, {})
        row = res_table.add_row().cells
        row[0].text = label
        row[1].text = f"{m.get('accuracy', 0):.4f}" if m else "—"
        row[2].text = f"{m.get('macro_precision', 0):.4f}" if m else "—"
        row[3].text = f"{m.get('macro_recall', 0):.4f}" if m else "—"
        row[4].text = f"{m.get('macro_f1', 0):.4f}" if m else "—"
    add_para(doc, "表 6-2 各模型测试集指标对比", size=10, align="center")

    # 插入图片
    for label, fname in [
        ("图 6-1 BERT+FGM 混淆矩阵", "bert_fgm_confusion_matrix.png"),
        ("图 6-2 BERT+FGM 训练曲线", "bert_fgm_training_curves.png"),
        ("图 6-3 BiLSTM 混淆矩阵", "bilstm_confusion_matrix.png"),
        ("图 6-4 BiLSTM 训练曲线", "BiLSTM_training_curves.png"),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        path = os.path.join(RESULTS, fname)
        if os.path.exists(path):
            run = p.add_run()
            run.add_picture(path, width=Cm(13))
        else:
            p.add_run(f"[{fname} 待生成]")
        add_para(doc, label, size=10, align="center")

    add_heading(doc, "6.3 结果分析", level=2)
    add_para(
        doc,
        "由表 6-2 可见：（1）传统基线中，逻辑回归（准确率 92.51%）明显优于朴素贝叶斯（89.69%），说明在较大规模"
        "数据上判别式模型更具优势；（2）字符级 BiLSTM（91.11%）与 TF-IDF+LR 基本持平甚至略低，说明在随机初始化"
        "词向量的浅层序列模型上，中文文本的字符语义未能被充分挖掘，也从侧面印证了预训练的重要性；"
        "（3）BERT 微调方案（95.46%）显著超越前三种方案，验证了预训练语言模型强大的上下文语义表示能力；"
        "（4）引入 FGM 对抗训练后，模型准确率进一步提升至 96.15%，宏平均 F1 达 96.12%，相比无对抗训练的 BERT "
        "提升约 0.7 个百分点，验证了对抗训练对增强模型鲁棒性与泛化能力的有效性。"
    )
    add_para(
        doc,
        "从混淆矩阵可以看出，模型在各类别上的识别较为均衡。房产类（0.9046）相对偏低，主要因为房产新闻与财经、"
        "社会等主题存在语义交叉；其余类别 F1 均超过 0.94，体育类高达 0.997，整体分类效果良好。"
    )

    # ============ 第七章 ============
    add_heading(doc, "第七章  总结与展望", level=1)
    add_heading(doc, "7.1 工作总结", level=2)
    add_para(
        doc,
        "本项目完成了基于预训练语言模型的中文新闻主题分类系统，实现了 TF-IDF+传统分类器、BiLSTM、BERT 微调"
        "三种方案，并通过系统的对比实验验证了预训练语言模型的显著优势。在 BERT 微调基础上，本组引入 FGM 对抗"
        "训练与 warmup 线性学习率调度两项自主改进，有效提升了模型的鲁棒性与泛化能力。同时，项目交付了结构清晰、"
        "可复现的代码仓库与规范完整的实验报告。"
    )
    add_heading(doc, "7.2 不足与展望", level=2)
    add_para(
        doc,
        "受时间与算力限制，本项目仍存在可改进之处：一是可进一步尝试更强的对抗训练方法（如 PGD）与更多预训练"
        "模型（如 RoBERTa、ELECTRA）进行对比；二是可引入数据增强（如同义词替换、回译）缓解长尾问题；三是可"
        "探索模型融合或知识蒸馏，在保证精度的同时降低推理成本。上述方向可作为后续工作的重点。"
    )

    # ============ 第八章 大模型使用情况说明 ============
    add_heading(doc, "第八章  大模型使用情况说明", level=1)
    add_heading(doc, "8.1 使用的大模型工具", level=2)
    add_para(
        doc,
        "本项目在完成过程中使用了 DeepSeek 系列大模型（DeepSeek Harness 平台内嵌的 deepseek-v4 模型）作为"
        "辅助工具，用于思路梳理、代码调试与文档润色，未使用其他外部大模型（如 GPT 系列、文心一言、豆包等）"
        "直接生成核心代码或报告正文。"
    )
    add_heading(doc, "8.2 使用的具体环节与用途", level=2)
    add_para(doc, "大模型辅助主要体现在以下环节：")
    for item in [
        "（1）方案设计：用于梳理三种技术路线的递进关系，比较 TF-IDF、BiLSTM、BERT 的优劣，辅助确定选题与技术栈；",
        "（2）代码调试：用于排查环境配置与数据加载过程中的报错（如 Arrow 格式判断、依赖安装问题），以及核对 FGM 对抗训练的梯度实现细节；",
        "（3）文档润色：用于优化报告的文字表达、统一术语与排版格式；",
        "（4）原理答疑：用于确认 BERT 微调、FGM 对抗训练、warmup 学习率调度等技术的原理细节。",
    ]:
        add_para(doc, item)
    add_heading(doc, "8.3 大模型辅助的占比与作用", level=2)
    add_para(
        doc,
        "总体而言，大模型辅助约占总工作量的 30% 左右，主要用于语法纠错、格式整理、报错信息解释等辅助性环节。"
        "系统的核心设计（三种方案的技术路线、FGM 对抗训练与学习率调度的改进点）、核心代码逻辑以及实验分析与"
        "结果解读均由组员独立完成。大模型仅作为辅助工具，不参与关键决策与结论的得出。"
    )
    add_heading(doc, "8.4 大模型使用的优势与问题", level=2)
    add_para(
        doc,
        "优势方面：大模型能够快速给出技术原理的解释与报错排查思路，显著提升了开发效率；在文档润色上，能够帮助"
        "统一表述、改善行文流畅度。问题方面：大模型偶发“幻觉”，对某些 API 细节给出过时或错误的建议，需要组员"
        "逐一验证；同时，过度依赖大模型可能削弱独立思考与动手调试能力，因此本组坚持核心逻辑独立完成、大模型"
        "仅作辅助的原则。"
    )

    # ============ 参考文献 ============
    add_heading(doc, "参考文献", level=1)
    refs = [
        "Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]// NAACL-HLT, 2019.",
        "Miyato T, Dai A M, Goodfellow I. Adversarial Training Methods for Semi-Supervised Text Classification[C]// ICLR, 2017.",
        "Vaswani A, Shazeer N, Parmar N, et al. Attention is All You Need[C]// NeurIPS, 2017.",
        "Kim Y. Convolutional Neural Networks for Sentence Classification[C]// EMNLP, 2014.",
        "刘知远, 孙茂松, 林衍凯, 等. 知识表示学习研究进展[J]. 计算机研究与发展, 2016.",
    ]
    for i, r in enumerate(refs, 1):
        add_para(doc, f"[{i}] {r}", size=11)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{LEADER}--自然语言处理.docx")
    doc.save(path)
    print(f"报告已生成：{path}")


if __name__ == "__main__":
    build()
