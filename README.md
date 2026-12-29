[**English**](README.md) | [**中文**](README.zh-CN.md)

# RTMol: Rethinking Molecule-text Alignment in a Round-trip View

[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-blue.svg)]()
[![arXiv](https://img.shields.io/badge/arXiv-2511.12135-b31b1b.svg)](https://arxiv.org/abs/2511.12135)

**Appendix**: [Appendix.pdf](assets/Appendix.pdf) (LaTeX source: [Appendix.tex](assets/Appendix.tex))

---

## Abstract

Aligning molecular sequence representations (e.g., SMILES notations) with textual descriptions is critical for applications spanning drug discovery, materials design, and automated chemical literature analysis. Existing methodologies typically treat molecular captioning (molecule-to-text) and text-based molecular design (text-to-molecule) as separate tasks, which leads to three key limitations:

1. **Wrong Metric:** Conventional metrics (e.g., BLEU) prioritize linguistic fluency over chemical accuracy.
2. **Low-quality Dataset:** Training datasets frequently contain chemically ambiguous or incomplete narratives.
3. **Lack of Bidirectional Mapping:** Independent optimization of generation directions leads to bidirectional inconsistency.

To address these issues, we propose **RTMol**, a bidirectional alignment framework that unifies molecular captioning and text-to-SMILES generation through self-supervised **round-trip reinforcement learning (GRPO)**. Experiments demonstrate that RTMol consistently enhances bidirectional alignment performance across decoder-only LLMs (`ChemDFM-8B`, `Qwen3-8B`) and encoder-decoder models (`ChemT5-0.2B`).

## Framework: Round-Trip Alignment

The core idea of RTMol is to use a single unified model to serve two complementary roles: a **Captioner** (molecule → text) and a **Generator** (text → molecule), optimized via alternating two-phase GRPO with a frozen Generator snapshot and verifiable multi-fingerprint chemical rewards.

![RTMol Framework](assets/framework.png)

## Code & Reproduction

See [src/usage.md](src/usage.md) for complete setup, training, ablation, and evaluation instructions covering:

- **Decoder-only LLMs (`ChemDFM-v1.5-8B`, `Qwen3-8B`)**: End-to-end multi-round closed-loop GRPO orchestrator (`src/run_roundtrip.sh`) built on VERL + vLLM with a decoupled persistent frozen Generator server (supporting both multi-GPU and 2-GPU vLLM sleep-mode), exact normalized Paper Eq. (7)–(8) multi-fingerprint chemical rewards (`src/reward/rtmol_reward.py`), zero-length-threshold Anti-SMILES-Leakage guard, and 35% Generator replay.
- **Encoder-decoder (`ChemT5-0.2B`)**: Equivalent PyTorch seq2seq GRPO trainer (`src/train_chemt5_rtmol.py`) using ChemT5's native task prefixes with full per-sample `.xlsx` logging.
- **Zero-leakage Data Preparation**: Strict train/dev/val/test ChEBI-20/100 shard builder (`src/data_preprocess/prepare_rtmol_data.py`) and filtered external benchmarks `L+M-F` & `Mol-Instruct-F` (`src/data_preprocess/prepare_external_datasets.py`).
- **Unified Evaluation, Ablations & Statistical Audit**: Standalone evaluator (`src/valid_final.py`, including independent Table 3 `--mode direct_t2m`), equal-budget Table 4 ablations (`RTMOL_REWARD_TYPE=chem | text | unidirectional`), and paired statistical audit (`src/audit_tables.py`).

## How to Cite

If you find our work useful in your research, please cite our paper:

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
