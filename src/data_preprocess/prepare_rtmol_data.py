"""Clean, parameterized data preparation for RTMol v2.

Fixes over original src/data_preprocess/{chebi,molcap}.py & src/process_data.py:
- Removes all hardcoded private paths.
- Enforces strict canonical-SMILES zero-leakage filtering between ChEBI-20 train and ChEBI-100 test.
- Preserves BOTH ground-truth description AND SMILES in extra_info (fixing valid_final.py's bug).
- Generates clean multi-round shards for Phase 1 (Generator) and Phase 2 (Joint 75% unsupervised
  molcap + 25% chebi replay to prevent catastrophic forgetting).
- Optionally creates a symlinked base model directory with ChemDFM-v1.5-8B's native
  'Human: ...\\nAssistant:' chat template aligned for VERL + vLLM.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Dict, List, Set

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

INSTRUCTION_T2M = (
    "You are an expert chemist. Given the molecular requirement description, your task is to "
    "design a new molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided. You should only "
    "reply with SMILES string notations to represent the designed molecule. The SMILES must be "
    "valid and chemically reasonable.\n"
    "Molecular requirement description: {}\n"
    "Molecule SMILES:"
)

INSTRUCTION_M2T = (
    "You are an expert chemist. Given the molecule SMILES, your task is to provide the detailed "
    "description of the molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided.\n"
    "Molecule SMILES: {}\n"
    "Description:\n"
)

CHEMDFM_NATIVE_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}Human: {{ message['content'] }}\nAssistant:"
    "{% elif message['role'] == 'assistant' %} {{ message['content'] }}{{ eos_token }}"
    "{% endif %}"
    "{% endfor %}"
)

QWEN3_NOTHINK_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{% elif message['role'] == 'assistant' %}<|im_start|>assistant\n<think>\n\n</think>\n{{ message['content'] }}<|im_end|>\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n{% endif %}"
)


def canon_smi(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def load_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", on_bad_lines="skip")
    if not {"SMILES", "description"}.issubset(df.columns):
        raise ValueError(f"{path} must contain 'SMILES' and 'description' columns")
    df = df.dropna(subset=["SMILES", "description"]).copy()
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    df["canon"] = df["SMILES"].map(canon_smi)
    df = df[df["canon"] != ""].reset_index(drop=True)
    return df


def make_chebi_row(row: Dict, split: str, idx: int) -> Dict:
    return {
        "data_source": "chebi_v2",
        "prompt": [{"role": "user", "content": INSTRUCTION_T2M.format(row["description"])}],
        "ability": "chem",
        "reward_model": {"style": "rule", "ground_truth": row["SMILES"]},
        "extra_info": {
            "split": split,
            "index": int(idx),
            "smiles": row["SMILES"],
            "description": row["description"],
            "answer": row["SMILES"],
            "question": row["description"],
        },
    }


def make_molcap_row(row: Dict, split: str, idx: int) -> Dict:
    return {
        "data_source": "molcap_v2",
        "prompt": [{"role": "user", "content": INSTRUCTION_M2T.format(row["SMILES"])}],
        "ability": "chem",
        "reward_model": {"style": "rule", "ground_truth": row["SMILES"]},
        "extra_info": {
            "split": split,
            "index": int(idx),
            "smiles": row["SMILES"],
            "description": row["description"],
            "answer": row["SMILES"],
            "question": row["SMILES"],
        },
    }


def prepare_aligned_model(src_model_dir: str, dst_model_dir: str, prompt_mode: str = "human_assistant") -> None:
    """Create a zero-copy symlinked copy of a decoder-only model with aligned chat_template."""
    os.makedirs(dst_model_dir, exist_ok=True)
    template = (
        QWEN3_NOTHINK_CHAT_TEMPLATE
        if prompt_mode == "qwen3_nothink"
        else CHEMDFM_NATIVE_CHAT_TEMPLATE
    )
    for entry in os.listdir(src_model_dir):
        src_p = os.path.join(src_model_dir, entry)
        dst_p = os.path.join(dst_model_dir, entry)
        if entry == "tokenizer_config.json":
            with open(src_p, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["chat_template"] = template
            with open(dst_p, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
        else:
            if os.path.lexists(dst_p):
                os.unlink(dst_p)
            os.symlink(src_p, dst_p)
    print(f"[prepare_rtmol_data] Prepared {prompt_mode}-aligned model dir at {dst_model_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tsv", required=True, help="Path to ChEBI-20 train.txt")
    parser.add_argument("--val_tsv", required=True, help="Path to ChEBI-20 validation.txt")
    parser.add_argument("--test_tsv", required=True, help="Path to ChEBI-100 test_chemdfm.txt")
    parser.add_argument("--out_dir", required=True, help="Output directory for parquet files")
    parser.add_argument("--rounds", type=int, default=2, help="Number of round-trip rounds")
    parser.add_argument("--phase1_size", type=int, default=2560, help="Samples per Phase 1 round")
    parser.add_argument("--phase2_size", type=int, default=3200, help="Total samples per Phase 2 round")
    parser.add_argument("--replay_ratio", type=float, default=0.25, help="Fraction of chebi replay in Phase 2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--align_chemdfm_src", default="", help="Optional source model dir to align chat_template")
    parser.add_argument("--align_chemdfm_dst", default="", help="Optional target aligned model dir")
    parser.add_argument(
        "--prompt_mode",
        default="human_assistant",
        choices=["human_assistant", "qwen3_nothink"],
        help="Chat template alignment mode (human_assistant for ChemDFM, qwen3_nothink for Qwen3)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_df = load_tsv(args.train_tsv)
    val_df = load_tsv(args.val_tsv)
    test_df = load_tsv(args.test_tsv)

    # Strict canonical SMILES & description zero-leakage filtering against test_100
    test_canons: Set[str] = set(test_df["canon"].tolist())
    test_descs: Set[str] = set(test_df["description"].tolist())
    before = len(train_df)
    train_df = train_df[
        (~train_df["canon"].isin(test_canons)) & (~train_df["description"].isin(test_descs))
    ].reset_index(drop=True)
    # Also remove extreme outlier SMILES > 220 chars so responses fit cleanly in 256 tokens
    train_df = train_df[train_df["SMILES"].str.len() <= 220].reset_index(drop=True)
    print(f"[prepare_rtmol_data] Train loaded={before}, after zero-leak & length filter={len(train_df)}; test={len(test_df)}; val={len(val_df)}")

    # Shuffle train deterministically
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # Validation sets (ChEBI-100)
    chebi_val_rows = [make_chebi_row(r, "test_100", i) for i, r in enumerate(test_df.to_dict("records"))]
    molcap_val_rows = [make_molcap_row(r, "test_100", i) for i, r in enumerate(test_df.to_dict("records"))]
    pd.DataFrame(chebi_val_rows).to_parquet(os.path.join(args.out_dir, "chebi_val_100.parquet"), index=False)
    pd.DataFrame(molcap_val_rows).to_parquet(os.path.join(args.out_dir, "molcap_val_100.parquet"), index=False)

    # Held-out ChEBI-20 validation subset (500 samples, disjoint from test_100 & train)
    val_clean = val_df[~val_df["canon"].isin(test_canons)].sample(n=min(500, len(val_df)), random_state=args.seed).reset_index(drop=True)
    val_clean[["SMILES", "description"]].to_csv(os.path.join(args.out_dir, "chebi_val_500.tsv"), sep="\t", index=False)

    # Build round shards cleanly without reusing the exact same slice in consecutive rounds
    cursor = 0
    n_train = len(train_df)
    for r in range(1, args.rounds + 1):
        # Phase 1: Generator (text -> mol)
        p1_indices = [(cursor + i) % n_train for i in range(args.phase1_size)]
        cursor = (cursor + args.phase1_size) % n_train
        p1_records = train_df.iloc[p1_indices].to_dict("records")
        p1_rows = [make_chebi_row(rec, f"r{r}_p1", i) for i, rec in enumerate(p1_records)]
        p1_path = os.path.join(args.out_dir, f"phase1_round{r}.parquet")
        pd.DataFrame(p1_rows).to_parquet(p1_path, index=False)

        # Phase 2: Joint Unsupervised Round-Trip Captioner (1 - replay_ratio) + Generator Replay (replay_ratio)
        n_replay = int(round(args.phase2_size * args.replay_ratio))
        n_molcap = args.phase2_size - n_replay

        m_indices = [(cursor + i) % n_train for i in range(n_molcap)]
        cursor = (cursor + n_molcap) % n_train
        r_indices = [(cursor + i) % n_train for i in range(n_replay)]
        cursor = (cursor + n_replay) % n_train

        p2_rows: List[Dict] = []
        for i, rec in enumerate(train_df.iloc[m_indices].to_dict("records")):
            p2_rows.append(make_molcap_row(rec, f"r{r}_p2_molcap", i))
        for i, rec in enumerate(train_df.iloc[r_indices].to_dict("records")):
            p2_rows.append(make_chebi_row(rec, f"r{r}_p2_replay", i))

        p2_df = pd.DataFrame(p2_rows).sample(frac=1.0, random_state=args.seed + r).reset_index(drop=True)
        p2_path = os.path.join(args.out_dir, f"phase2_round{r}.parquet")
        p2_df.to_parquet(p2_path, index=False)
        print(f"[prepare_rtmol_data] Round {r}: phase1={len(p1_rows)} -> {p1_path}; phase2={len(p2_df)} (molcap={n_molcap}, replay={n_replay}) -> {p2_path}")

    if args.align_chemdfm_src and args.align_chemdfm_dst:
        prepare_aligned_model(args.align_chemdfm_src, args.align_chemdfm_dst, prompt_mode=args.prompt_mode)


if __name__ == "__main__":
    main()
