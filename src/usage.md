# RTMol Usage Guide

## 1. Environment Setup

Recommended environment (`Python 3.10`):

```
torch == 2.6.0
vllm == 0.8.4
verl == 0.4.0.dev0
transformers >= 4.51.0
rdkit >= 2025.3.3
pandas
pyarrow
nltk
rouge-score
python-Levenshtein
openpyxl
selfies
sentencepiece
```

> **Note:** No manual patching of VERL internals is required. RTMol hooks cleanly into VERL via `reward_model.reward_manager=batch` and `custom_reward_function.path=src/reward/rtmol_reward.py`.

## 2. Repository Structure

| File | Description |
| :--- | :--- |
| `src/run_roundtrip.sh` | End-to-end multi-round closed-loop GRPO orchestrator for decoder-only backbones (`ChemDFM-v1.5-8B`, `Qwen3-8B`). Auto-detects 2×H100 (vLLM sleep mode), 2×H200, or 4+ GPUs. |
| `src/train_chemt5_rtmol.py` | Equivalent PyTorch seq2seq GRPO trainer + evaluator for encoder-decoder `ChemT5-0.2B` (`GT4SD/multitask-text-and-chemistry-t5-base-augm`). |
| `src/reward/rtmol_reward.py` | Unified reward module: exact normalized Paper Eq. (7)–(8) chemical similarity $S(x,\hat{x}) = \frac{1}{4}(\mathrm{MACCS} + \mathrm{RDK} + \mathrm{Morgan}_{r=3} + \mathbb{I}[\mathrm{exact}]) \in [0,1]$, concurrent HTTP scoring against a frozen Generator vLLM server (`T=0.0`), zero-length-threshold Anti-SMILES-Leakage guard, strict single-token RDKit parser, and normalized Table 4 ablation modes (`chem`, `text`, `unidirectional`). |
| `src/data_preprocess/prepare_rtmol_data.py` | Strict train/dev/val500/test ChEBI-20/100 shard builder (canonical-SMILES deduplicated; `ChEBI-100` untouched during training) + aligned chat templates for `ChemDFM` (`Human:/Assistant:`) and `Qwen3` (non-thinking `<think>\n\n</think>` with identical anti-SMILES instruction for Base & RTMol). |
| `src/data_preprocess/prepare_external_datasets.py` | Builds ChEBI-20-disjoint evaluation benchmarks `L+M-F` and `Mol-Instruct-F` (converting SELFIES → canonical SMILES) for Table 3 & Table 4. |
| `src/valid_final.py` | Unified evaluator reporting Round-Trip (Table 1), Reference Text-to-Molecule (Table 2), independent Direct T2M (`--mode direct_t2m` + `--save_generated_tsv`, Table 3), Mol2Text (BLEU/ROUGE/METEOR), and zero-length-threshold SMILES-leakage diagnostics. |
| `src/audit_tables.py` | Independent per-sample `.xlsx` verifier and paired statistical test helper (exact two-sided McNemar $p$-values + paired bootstrap 95% CIs). |
| `src/phase_1.sh`, `src/phase_2.sh` | Standalone single-phase VERL GRPO scripts for custom multi-node or manual round workflows. |

## 3. Training & Reproducing Paper Tables

### A. ChemDFM-v1.5-8B + RTMol (Tables 1 & 2)

```bash
export VERL_ROOT=/path/to/verl
export WORK_DIR=/path/to/runs/chemdfm_rtmol
export BASE_MODEL_RAW=/path/to/ChemDFM-v1.5-8B
export TRAIN_TSV=/path/to/ChEBI-20/train.txt
export VAL_TSV=/path/to/ChEBI-20/validation.txt
export TEST_TSV=/path/to/ChEBI-100/test_chemdfm.txt
export PROMPT_MODE=human_assistant
export RTMOL_REWARD_TYPE=chem
export ROUNDS=2

bash src/run_roundtrip.sh
```

### B. Qwen3-8B + RTMol (Tables 1 & 2)

```bash
export VERL_ROOT=/path/to/verl
export WORK_DIR=/path/to/runs/qwen3_rtmol
export BASE_MODEL_RAW=/path/to/Qwen3-8B
export TRAIN_TSV=/path/to/ChEBI-20/train.txt
export VAL_TSV=/path/to/ChEBI-20/validation.txt
export TEST_TSV=/path/to/ChEBI-100/test_chemdfm.txt
export PROMPT_MODE=qwen3_nothink
export RTMOL_REWARD_TYPE=chem
export ROUNDS=2

bash src/run_roundtrip.sh
```

### C. ChemT5-0.2B + RTMol (Tables 1 & 2)

```bash
python3 src/train_chemt5_rtmol.py \
  --model_path GT4SD/multitask-text-and-chemistry-t5-base-augm \
  --train_tsv /path/to/ChEBI-20/train.txt \
  --test_tsv /path/to/ChEBI-100/test_chemdfm.txt \
  --out_dir /path/to/runs/chemt5_rtmol \
  --rounds 2 --p1_steps 50 --p2_steps 60 --batch_size 16 --group_size 8
```

### D. External Noisy Benchmarks: L+M-F & Mol-Instruct-F (Table 3)

```bash
# 1. Build ChEBI-20-disjoint external evaluation sets
python3 src/data_preprocess/prepare_external_datasets.py \
  --chebi_dir /path/to/ChEBI-20 \
  --lpm_dir /path/to/LPM-24_train_parquets \
  --mol_inst_zip /path/to/Molecule-oriented_Instructions.zip \
  --out_dir /path/to/external_data \
  --n_eval 1000

# 2. Materialize fixed generated descriptions once (zero-leakage TSV)
python3 src/valid_final.py \
  --model_path /path/to/runs/chemdfm_rtmol/hf_models_v2/r2_phase2_hf \
  --test_tsv /path/to/external_data/lpm_f_1000.tsv \
  --output_file /path/to/eval_lpm_f_rt.xlsx \
  --summary_json /path/to/eval_lpm_f_rt.json \
  --save_generated_tsv /path/to/external_data/lpm_f_generated.tsv \
  --prompt_mode human_assistant --tp 1

# 3. Independent direct Text-to-Molecule evaluation (Table 3: reference vs generated)
#    Can be evaluated with either untouched Base ChemDFM or ChemDFM+RTMol
python3 src/valid_final.py \
  --model_path /path/to/ChemDFM-v1.5-8B \
  --test_tsv /path/to/external_data/lpm_f_1000.tsv \
  --mode direct_t2m \
  --output_file /path/to/t3_ref_lpm_f.xlsx \
  --summary_json /path/to/t3_ref_lpm_f.json \
  --prompt_mode human_assistant --tp 1

python3 src/valid_final.py \
  --model_path /path/to/ChemDFM-v1.5-8B \
  --test_tsv /path/to/external_data/lpm_f_generated.tsv \
  --mode direct_t2m \
  --output_file /path/to/t3_gen_lpm_f.xlsx \
  --summary_json /path/to/t3_gen_lpm_f.json \
  --prompt_mode human_assistant --tp 1
```

### E. Ablation Studies (Table 4)

Set `RTMOL_REWARD_TYPE` before running `src/run_roundtrip.sh`:

- `RTMOL_REWARD_TYPE=chem` — full RTMol (**chem. with RT (ours)**)
- `RTMOL_REWARD_TYPE=text` — textual BLEU + METEOR round-trip reward (**text. with RT**)
- `RTMOL_REWARD_TYPE=unidirectional` — unidirectional supervised captioning + generator without round-trip (**without RT**)

## 4. Standalone Evaluation

```bash
# Use --prompt_mode human_assistant (ChemDFM) or qwen3_nothink (Qwen3)
python3 src/valid_final.py \
  --model_path /path/to/checkpoint_hf \
  --test_tsv /path/to/test_chemdfm.txt \
  --output_file /path/to/eval.xlsx \
  --summary_json /path/to/eval.json \
  --prompt_mode human_assistant \
  --tp 1
```
