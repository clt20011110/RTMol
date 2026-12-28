[**English**](README.md) | [**中文**](README.zh-CN.md)

# RTMol: Rethinking Molecule-text Alignment in a Round-trip View

[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue.svg)]()
[![arXiv](https://img.shields.io/badge/arXiv-2511.12135-b31b1b.svg)](https://arxiv.org/abs/2511.12135)

**附录**：[Appendix.pdf](assets/Appendix.pdf)（LaTeX 源码：[Appendix.tex](assets/Appendix.tex)）

---

## 摘要

将分子序列表示（如 SMILES）与文本描述对齐，对于药物发现、材料设计和化学文献自动分析等应用至关重要。现有方法通常将分子描述生成（molecule-to-text）和基于文本的分子设计（text-to-molecule）视为彼此独立的任务，导致三个关键局限：

1. **指标失配（Wrong Metric）：** 传统的文本指标（如 BLEU）侧重于语言流畅度而非化学结构准确性。
2. **低质量数据（Low-quality Dataset）：** 现有分子-文本数据集常包含化学上模糊或不完整的描述。
3. **缺乏双向映射（Lack of Bidirectional Mapping）：** 对两个生成方向独立优化会导致双向语义不一致。

针对上述问题，我们提出了 **RTMol**，一种基于自监督**轮转强化学习（Round-Trip Reinforcement Learning, GRPO）**的双向分子-文本对齐框架。通过让单一模型同时担任 **Captioner**（分子→文本）与 **Generator**（文本→分子），并以冻结 Generator 重建分子的化学指纹相似度作为可验证奖励，RTMol 无需人工参考文本即可显著提升双向分子-文本对齐能力。

## 框架：轮转对齐（Round-Trip Alignment）

RTMol 利用统一模型同时承担 **Captioner** 和 **Generator** 两个互补角色，通过交替的两阶段 GRPO 轮转训练强化双向化学一致性：

![RTMol 框架图](assets/framework.png)

## 代码与复现指南

详见 [src/usage.md](src/usage.md)，涵盖：

- 解码器大语言模型（`ChemDFM-v1.5-8B`、`Qwen3-8B`）基于 VERL + vLLM 的端到端多轮闭环训练（`src/run_roundtrip.sh`）；
- 编码器-解码器模型（`ChemT5-0.2B`）的 PyTorch GRPO 轮转训练（`src/train_chemt5_rtmol.py`）；
- 外部无泄漏基准构建（`src/data_preprocess/prepare_external_datasets.py`）与统一评测脚本（`src/valid_final.py`）；
- 消融实验支持（`RTMOL_REWARD_TYPE=chem | text | unidirectional`）。

## 如何引用

如果您在研究中使用了本工作，请引用我们的论文：

```bibtex
@misc{chen2025rtmolrethinkingmoleculetextalignment,
      title={RTMol: Rethinking Molecule-text Alignment in a Round-trip View},
      author={Letian Chen and Runhan Shi and Gufeng Yu and Yang Yang},
      year={2025},
      eprint={2511.12135},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2511.12135},
}
```
