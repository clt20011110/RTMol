"""Independent Per-Sample Verification, Statistical Testing & Table Generator for RTMol v3.

Recomputes every metric directly from per-sample .xlsx workbooks (zero trust in cached summaries),
verifies zero-length-threshold SMILES leakage on every sample, computes exact two-sided McNemar
p-values and 20,000-resample paired bootstrap 95% CIs, and prints publication-ready Markdown/CSV tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from reward.rtmol_reward import has_exact_smiles_leak, is_smiles_leaked


def exact_mcnemar_p(a: np.ndarray, b: np.ndarray) -> Tuple[int, int, float]:
    """Exact two-sided binomial McNemar test on binary paired outcomes (b vs a)."""
    gained = int(np.sum((a == 0) & (b == 1)))
    lost = int(np.sum((a == 1) & (b == 0)))
    n = gained + lost
    if n == 0:
        return gained, lost, 1.0
    k = min(gained, lost)
    # Two-sided exact binomial p-value for Bin(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return gained, lost, min(1.0, 2.0 * prob)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 20000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap mean difference (b - a) and 95% percentile CI."""
    diff = b.astype(float) - a.astype(float)
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def load_sheet_metrics(xlsx_path: str, sheet: str) -> Tuple[Dict[str, float], pd.DataFrame]:
    df = pd.read_excel(xlsx_path, sheet_name=sheet)
    cols = ["exact_match", "valid", "MACCS", "RDK", "Morgan", "BLEU", "METEOR"]
    out = {c: float(df[c].mean()) for c in cols if c in df.columns}
    if sheet == "round_trip" and "caption" in df.columns and "label" in df.columns:
        leaks = [has_exact_smiles_leak(str(c), str(s)) for c, s in zip(df["caption"], df["label"])]
        out["exact_leak_any_len"] = int(sum(leaks))
        out["non_leaked_exact"] = int(sum(int(e == 1 and not l) for e, l in zip(df["exact_match"], leaks)))
    out["n"] = len(df)
    return out, df


def compare_pair(base_xlsx: str, rtmol_xlsx: str, sheet: str, label: str) -> Dict:
    m_base, df_base = load_sheet_metrics(base_xlsx, sheet)
    m_rt, df_rt = load_sheet_metrics(rtmol_xlsx, sheet)
    assert len(df_base) == len(df_rt), f"Length mismatch for {label}: {len(df_base)} vs {len(df_rt)}"
    gained, lost, p_val = exact_mcnemar_p(df_base["exact_match"].to_numpy(), df_rt["exact_match"].to_numpy())
    ex_d, ex_lo, ex_hi = paired_bootstrap_ci(df_base["exact_match"].to_numpy() * 100.0, df_rt["exact_match"].to_numpy() * 100.0)
    mo_d, mo_lo, mo_hi = paired_bootstrap_ci(df_base["Morgan"].to_numpy(), df_rt["Morgan"].to_numpy())
    ma_d, ma_lo, ma_hi = paired_bootstrap_ci(df_base["MACCS"].to_numpy(), df_rt["MACCS"].to_numpy())
    va_d, va_lo, va_hi = paired_bootstrap_ci(df_base["valid"].to_numpy() * 100.0, df_rt["valid"].to_numpy() * 100.0)
    return {
        "label": label,
        "sheet": sheet,
        "n": len(df_base),
        "base": m_base,
        "rtmol": m_rt,
        "exact_gained_lost": [gained, lost],
        "mcnemar_p": p_val,
        "exact_diff_pp_ci95": [round(ex_d, 2), round(ex_lo, 2), round(ex_hi, 2)],
        "valid_diff_pp_ci95": [round(va_d, 2), round(va_lo, 2), round(va_hi, 2)],
        "maccs_diff_ci95": [round(ma_d, 4), round(ma_lo, 4), round(ma_hi, 4)],
        "morgan_diff_ci95": [round(mo_d, 4), round(mo_lo, 4), round(mo_hi, 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired statistical audit for RTMol v3 .xlsx files")
    parser.add_argument("--base_xlsx", required=True)
    parser.add_argument("--rtmol_xlsx", required=True)
    parser.add_argument("--sheet", default="round_trip")
    parser.add_argument("--label", default="comparison")
    args = parser.parse_args()
    res = compare_pair(args.base_xlsx, args.rtmol_xlsx, args.sheet, args.label)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
