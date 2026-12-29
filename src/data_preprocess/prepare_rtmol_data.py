"""Clean, parameterized, zero-leakage data preparation for RTMol v3.

Key rigor guarantees:
1. Strict train / dev / held-out-val500 / test separation by canonical isomeric SMILES AND description:
   - Training shards come strictly from train.txt (disjoint from validation.txt and test_chemdfm.txt).
   - Training-time VERL validation files (chebi_dev_100.parquet, molcap_dev_100.parquet) come
     strictly from validation.txt — NEVER from the ChEBI-100 test set!
   - Held-out chebi_val_500.tsv comes from validation.txt, strictly disjoint from dev_100, train, and test_100.
2. Uses explicit anti-SMILES-copying M2T instruction for general-purpose Qwen3 (identically for Base & RTMol).
3. Zero-copy symlinked base model alignment for ChemDFM (Human:/Assistant:) and Qwen3 (non-thinking).
"""

from __future__ import annotations

import argparse
import json
import os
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

INSTRUCTION_M2T_NO_SMILES = (
    "You are an expert chemist. Given the molecule SMILES, your task is to provide the detailed "
    "description of the molecule in natural language using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided. "
    "Do not include any SMILES string or SMILES notation in your description.\n"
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
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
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
        "data_source": "chebi_v3",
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


def make_molcap_row(row: Dict, split: str, idx: int, m2t_template: str) -> Dict:
    return {
        "data_source": "molcap_v3",
        "prompt": [{"role": "user", "content": m2t_template.format(row["SMILES"])}],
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
    parser.add_argument("--test_tsv", required=True, help="Path to ChEBI-100 test_chemdfm.txt (NEVER used for val)")
    parser.add_argument("--out_dir", required=True, help="Output directory for parquet files")
    parser.add_argument("--rounds", type=int, default=2, help="Number of round-trip rounds")
    parser.add_argument("--phase1_size", type=int, default=1920, help="Samples per Phase 1 round")
    parser.add_argument("--phase2_size", type=int, default=2560, help="Total samples per Phase 2 round")
    parser.add_argument("--replay_ratio", type=float, default=0.35, help="Fraction of chebi replay in Phase 2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--align_chemdfm_src", default="", help="Optional source model dir to align chat_template")
    parser.add_argument("--align_chemdfm_dst", default="", help="Optional target aligned model dir")
    parser.add_argument(
        "--prompt_mode",
        default="human_assistant",
        choices=["human_assistant", "qwen3_nothink"],
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    m2t_template = INSTRUCTION_M2T_NO_SMILES if args.prompt_mode == "qwen3_nothink" else INSTRUCTION_M2T

    train_df = load_tsv(args.train_tsv)
    val_df = load_tsv(args.val_tsv)
    test_df = load_tsv(args.test_tsv)

    # Strict canonical SMILES & description zero-leakage separation
    test_canons: Set[str] = set(test_df["canon"].tolist())
    test_descs: Set[str] = set(test_df["description"].tolist())
    val_canons: Set[str] = set(val_df["canon"].tolist())

    before_train = len(train_df)
    train_df = train_df[
        (~train_df["canon"].isin(test_canons))
        & (~train_df["description"].isin(test_descs))
        & (~train_df["canon"].isin(val_canons))
        & (train_df["SMILES"].str.len() <= 220)
    ].reset_index(drop=True)

    # Clean validation pool strictly disjoint from test_100
    val_clean = val_df[
        (~val_df["canon"].isin(test_canons))
        & (~val_df["description"].isin(test_descs))
        & (val_df["SMILES"].str.len() <= 220)
    ].drop_duplicates(subset=["canon"]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Split validation.txt into disjoint dev_100 (for VERL training val_files) and heldout_val_500 (never seen during training)
    dev_100 = val_clean.iloc[:100].reset_index(drop=True)
    val_500 = val_clean.iloc[100:600].reset_index(drop=True)

    assert set(dev_100["canon"]).isdisjoint(test_canons), "dev_100 overlaps test_100!"
    assert set(val_500["canon"]).isdisjoint(test_canons), "val_500 overlaps test_100!"
    assert set(dev_100["canon"]).isdisjoint(set(val_500["canon"])), "dev_100 overlaps val_500!"
    assert set(train_df["canon"]).isdisjoint(test_canons), "train overlaps test_100!"

    print(
        f"[prepare_rtmol_data] train={len(train_df)} (raw={before_train}), "
        f"dev_100={len(dev_100)} (from validation.txt), heldout_val_500={len(val_500)}, "
        f"test_100={len(test_df)} (strictly untouched), seed={args.seed}"
    )

    # Save dev_100 parquets for VERL data.val_files (test_100 is NEVER passed to VERL!)
    chebi_dev_rows = [make_chebi_row(r, "dev_100", i) for i, r in enumerate(dev_100.to_dict("records"))]
    molcap_dev_rows = [make_molcap_row(r, "dev_100", i, m2t_template) for i, r in enumerate(dev_100.to_dict("records"))]
    pd.DataFrame(chebi_dev_rows).to_parquet(os.path.join(args.out_dir, "chebi_dev_100.parquet"), index=False)
    pd.DataFrame(molcap_dev_rows).to_parquet(os.path.join(args.out_dir, "molcap_dev_100.parquet"), index=False)

    # Save held-out 500-sample evaluation TSV (deterministic across seeds via fixed split seed 42)
    val_500[["SMILES", "description"]].to_csv(os.path.join(args.out_dir, "chebi_val_500.tsv"), sep="\t", index=False)

    # Shuffle train with experiment seed
    train_df = train_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    cursor = 0
    n_train = len(train_df)
    for r in range(1, args.rounds + 1):
        p1_indices = [(cursor + i) % n_train for i in range(args.phase1_size)]
        cursor = (cursor + args.phase1_size) % n_train
        p1_rows = [make_chebi_row(rec, f"r{r}_p1", i) for i, rec in enumerate(train_df.iloc[p1_indices].to_dict("records"))]
        p1_path = os.path.join(args.out_dir, f"phase1_round{r}.parquet")
        pd.DataFrame(p1_rows).to_parquet(p1_path, index=False)

        n_replay = int(round(args.phase2_size * args.replay_ratio))
        n_molcap = args.phase2_size - n_replay

        m_indices = [(cursor + i) % n_train for i in range(n_molcap)]
        cursor = (cursor + n_molcap) % n_train
        r_indices = [(cursor + i) % n_train for i in range(n_replay)]
        cursor = (cursor + n_replay) % n_train

        p2_rows: List[Dict] = []
        for i, rec in enumerate(train_df.iloc[m_indices].to_dict("records")):
            p2_rows.append(make_molcap_row(rec, f"r{r}_p2_molcap", i, m2t_template))
        for i, rec in enumerate(train_df.iloc[r_indices].to_dict("records")):
            p2_rows.append(make_chebi_row(rec, f"r{r}_p2_replay", i))

        p2_df = pd.DataFrame(p2_rows).sample(frac=1.0, random_state=args.seed + r * 100).reset_index(drop=True)
        p2_path = os.path.join(args.out_dir, f"phase2_round{r}.parquet")
        p2_df.to_parquet(p2_path, index=False)
        print(f"[prepare_rtmol_data] Round {r}: phase1={len(p1_rows)}, phase2={len(p2_df)} (molcap={n_molcap}, replay={n_replay})")

    if args.align_chemdfm_src and args.align_chemdfm_dst:
        prepare_aligned_model(args.align_chemdfm_src, args.align_chemdfm_dst, prompt_mode=args.prompt_mode)


if __name__ == "__main__":
    main()
