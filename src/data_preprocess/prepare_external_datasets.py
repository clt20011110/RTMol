"""Build filtered external evaluation benchmarks (L+M-F and Mol-Instruct-F) for Table 3 & Table 4.

Removes molecules overlapping with ChEBI-20 (by canonical SMILES) to prevent data leakage,
converting SELFIES -> SMILES for Mol-Instructions.
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from typing import Set

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def canon_smi(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""
    except Exception:
        return ""


def load_chebi_canons(chebi_dir: str) -> Set[str]:
    canons: Set[str] = set()
    for fn in ("train.txt", "validation.txt", "test.txt", "test_chemdfm.txt"):
        fp = os.path.join(chebi_dir, fn)
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp, sep="\t", on_bad_lines="skip")
        if "SMILES" in df.columns:
            for s in df["SMILES"].dropna().astype(str):
                c = canon_smi(s)
                if c:
                    canons.add(c)
    return canons


def build_lpm_f(lpm_parquet_dir: str, chebi_canons: Set[str], out_tsv: str, n_eval: int, seed: int) -> None:
    dfs = []
    for fn in sorted(os.listdir(lpm_parquet_dir)):
        if fn.endswith(".parquet"):
            dfs.append(pd.read_parquet(os.path.join(lpm_parquet_dir, fn)))
    df = pd.concat(dfs, ignore_index=True)
    # LPM-24 columns are typically 'molecule' (SMILES) and 'caption'
    smi_col = "molecule" if "molecule" in df.columns else ("SMILES" if "SMILES" in df.columns else df.columns[0])
    desc_col = "caption" if "caption" in df.columns else ("description" if "description" in df.columns else df.columns[1])
    df = df.dropna(subset=[smi_col, desc_col]).copy()
    df["SMILES"] = df[smi_col].astype(str).str.strip()
    df["description"] = df[desc_col].astype(str).str.strip()
    df = df[df["SMILES"].str.len() <= 220].copy()
    df["canon"] = df["SMILES"].map(canon_smi)
    df = df[(df["canon"] != "") & (~df["canon"].isin(chebi_canons))].drop_duplicates(subset=["canon"]).reset_index(drop=True)
    print(f"[L+M-F] Filtered unique molecules (disjoint from ChEBI-20): {len(df)}")
    eval_df = df.sample(n=min(n_eval, len(df)), random_state=seed).reset_index(drop=True)
    eval_df[["SMILES", "description"]].to_csv(out_tsv, sep="\t", index=False)
    print(f"[L+M-F] Saved {len(eval_df)} eval samples -> {out_tsv}")


def build_mol_instruct_f(mol_inst_zip: str, chebi_canons: Set[str], out_tsv: str, n_eval: int, seed: int) -> None:
    import selfies as sf

    with zipfile.ZipFile(mol_inst_zip) as z:
        data = json.loads(z.read("Molecule-oriented_Instructions/molecular_description_generation.json"))
    print(f"[Mol-Instruct-F] Loaded {len(data)} raw rows from zip")
    # Shuffle first so we can sample cleanly without converting all 298k SELFIES when only building eval TSV,
    # or convert a large pool (20,000) to guarantee exact dedup + ChEBI filtering.
    import random
    rng = random.Random(seed)
    idxs = list(range(len(data)))
    rng.shuffle(idxs)

    rows = []
    seen: Set[str] = set()
    for i in idxs:
        item = data[i]
        selfies_str = str(item.get("input", "")).strip()
        desc = str(item.get("output", "")).strip()
        if not selfies_str or not desc:
            continue
        try:
            smi = sf.decoder(selfies_str)
        except Exception:
            continue
        if not smi or len(smi) > 220:
            continue
        c = canon_smi(smi)
        if not c or c in chebi_canons or c in seen:
            continue
        seen.add(c)
        rows.append({"SMILES": c, "description": desc})
        if len(rows) >= n_eval:
            break

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[Mol-Instruct-F] Saved {len(eval_df)} ChEBI-disjoint eval samples -> {out_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chebi_dir", required=True)
    parser.add_argument("--lpm_dir", default="")
    parser.add_argument("--mol_inst_zip", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_eval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    chebi_canons = load_chebi_canons(args.chebi_dir)
    print(f"[prepare_external] Loaded {len(chebi_canons)} unique ChEBI-20 canonical SMILES for leak exclusion")

    if args.lpm_dir and os.path.isdir(args.lpm_dir):
        build_lpm_f(args.lpm_dir, chebi_canons, os.path.join(args.out_dir, "lpm_f_1000.tsv"), args.n_eval, args.seed)
    if args.mol_inst_zip and os.path.isfile(args.mol_inst_zip):
        build_mol_instruct_f(args.mol_inst_zip, chebi_canons, os.path.join(args.out_dir, "mol_instruct_f_1000.tsv"), args.n_eval, args.seed)


if __name__ == "__main__":
    main()
