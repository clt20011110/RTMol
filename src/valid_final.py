"""Unified, bug-free RTMol v3 evaluation script.

Key rigor guarantees:
- Strict single-token RDKit SMILES parsing (rejects internal whitespace / trailing prose).
- Unified metric convention across all tables:
  * Exact: canonical isomeric SMILES equality
  * Validity: strict single-token RDKit validity
  * MACCS, RDK, Morgan (radius 3, 2048 bits): 0.0 if invalid
  * BLEU & METEOR: character-level SMILES BLEU and METEOR over ALL predictions (invalid included)
- Zero-length-threshold SMILES leakage diagnostics (exact_any_len + guard_flagged + non_leaked_exact).
- Supports BOTH:
  * --mode full       : Round-Trip (Table 1/4) + Ref-T2M (Table 2) + Mol2Text + optional --save_generated_tsv
  * --mode direct_t2m : Independent direct text-to-molecule evaluation (Table 3 protocol)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import Levenshtein
import nltk
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rouge_score import rouge_scorer
from vllm import LLM, SamplingParams

RDLogger.DisableLog("rdApp.*")

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from reward.rtmol_reward import (
    has_exact_smiles_leak,
    is_smiles_leaked,
    strict_extract_smiles,
    strict_mol_from_smiles,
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

INSTRUCTION_T2M = (
    "You are an expert chemist. Given the molecular requirement description, your task is to "
    "design a new molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided. You should only "
    "reply with SMILES string notations to represent the designed molecule. The SMILES must be "
    "valid and chemically reasonable.\n"
    "Molecular requirement description: {}\n"
    "Molecule SMILES:"
)


def canonicalize(smiles: str) -> str:
    mol = strict_mol_from_smiles(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return ""


def generate_batch(
    llm: LLM,
    prompts: List[str],
    prompt_mode: str = "human_assistant",
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> List[str]:
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    if prompt_mode == "chat":
        messages = [[{"role": "user", "content": p}] for p in prompts]
        outputs = llm.chat(messages, sampling_params)
    elif prompt_mode == "human_assistant":
        formatted = [f"Human: {p}\nAssistant:" for p in prompts]
        outputs = llm.generate(formatted, sampling_params)
    elif prompt_mode == "qwen3_nothink":
        formatted = [
            f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            for p in prompts
        ]
        outputs = llm.generate(formatted, sampling_params)
    else:
        outputs = llm.generate(prompts, sampling_params)
    return [o.outputs[0].text.strip() for o in outputs]


def evaluate_text2mol(labels: List[str], preds: List[str]) -> pd.DataFrame:
    smoothie = SmoothingFunction().method4
    rows = []
    for label, pred in zip(labels, preds):
        label_s = str(label).strip()
        pred_s, _ = strict_extract_smiles(pred)

        ref_chars = [list(label_s)]
        hyp_chars = list(pred_s)
        bleu = sentence_bleu(ref_chars, hyp_chars, smoothing_function=smoothie) if hyp_chars else 0.0
        meteor_all = meteor_score(ref_chars, hyp_chars) if hyp_chars else 0.0
        lev = Levenshtein.distance(label_s, pred_s)

        mol_l = strict_mol_from_smiles(label_s)
        mol_p = strict_mol_from_smiles(pred_s)
        if mol_l is None or mol_p is None:
            rows.append(
                {
                    "label": label_s,
                    "pred": pred_s,
                    "exact_match": 0,
                    "valid": 0,
                    "MACCS": 0.0,
                    "RDK": 0.0,
                    "Morgan": 0.0,
                    "Morgan_r2": 0.0,
                    "BLEU": bleu,
                    "METEOR": meteor_all,
                    "METEOR_valid_only": 0.0,
                    "Levenshtein": lev,
                }
            )
            continue

        c_l = Chem.MolToSmiles(mol_l, canonical=True, isomericSmiles=True)
        c_p = Chem.MolToSmiles(mol_p, canonical=True, isomericSmiles=True)
        exact = int(c_l == c_p)
        maccs = DataStructs.TanimotoSimilarity(
            AllChem.GetMACCSKeysFingerprint(mol_l), AllChem.GetMACCSKeysFingerprint(mol_p)
        )
        rdk = DataStructs.TanimotoSimilarity(
            AllChem.RDKFingerprint(mol_l), AllChem.RDKFingerprint(mol_p)
        )
        morgan_r3 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(mol_l, 3, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(mol_p, 3, nBits=2048),
        )
        morgan_r2 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(mol_l, 2, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(mol_p, 2, nBits=2048),
        )
        rows.append(
            {
                "label": label_s,
                "pred": pred_s,
                "exact_match": exact,
                "valid": 1,
                "MACCS": maccs,
                "RDK": rdk,
                "Morgan": morgan_r3,
                "Morgan_r2": morgan_r2,
                "BLEU": bleu,
                "METEOR": meteor_all,
                "METEOR_valid_only": meteor_all,
                "Levenshtein": lev,
            }
        )
    return pd.DataFrame(rows)


def evaluate_mol2text(labels: List[str], preds: List[str]) -> pd.DataFrame:
    smoothie = SmoothingFunction().method4
    r_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for label, pred in zip(labels, preds):
        l_s = str(label).strip()
        p_s = str(pred).strip()
        ref_tok = [l_s.split()]
        hyp_tok = p_s.split()
        b2 = sentence_bleu(ref_tok, hyp_tok, weights=(0.5, 0.5), smoothing_function=smoothie) if hyp_tok else 0.0
        b4 = sentence_bleu(ref_tok, hyp_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie) if hyp_tok else 0.0
        rs = r_scorer.score(l_s, p_s)
        met = meteor_score(ref_tok, hyp_tok) if hyp_tok else 0.0
        rows.append(
            {
                "label": l_s,
                "pred": p_s,
                "BLEU-2": b2,
                "BLEU-4": b4,
                "ROUGE-1": rs["rouge1"].fmeasure,
                "ROUGE-2": rs["rouge2"].fmeasure,
                "ROUGE-L": rs["rougeL"].fmeasure,
                "METEOR": met,
            }
        )
    return pd.DataFrame(rows)


def summarize_df(df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
    return {c: round(float(df[c].mean()), 4) for c in cols if c in df.columns}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified RTMol v3 Evaluator")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--test_tsv", required=True, help="TSV with 'SMILES' and 'description' columns")
    parser.add_argument("--output_file", required=True, help="Output .xlsx path")
    parser.add_argument("--summary_json", default="", help="Optional path to save summary metrics JSON")
    parser.add_argument("--save_generated_tsv", default="", help="Optional path to save (SMILES, generated_description) TSV")
    parser.add_argument("--mode", default="full", choices=["full", "direct_t2m"])
    parser.add_argument("--prompt_mode", default="human_assistant", choices=["human_assistant", "qwen3_nothink", "chat", "raw"])
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--gpu_mem", type=float, default=0.85)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--nltk_data", default=os.environ.get("NLTK_DATA", ""))
    args = parser.parse_args()

    if args.nltk_data:
        nltk.data.path.insert(0, args.nltk_data)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    df = pd.read_csv(args.test_tsv, sep="\t", on_bad_lines="skip").dropna(subset=["SMILES", "description"]).reset_index(drop=True)
    gt_smiles = df["SMILES"].astype(str).str.strip().tolist()
    gt_descs = df["description"].astype(str).str.strip().tolist()

    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2048,
    )

    t2m_cols = ["exact_match", "valid", "MACCS", "RDK", "Morgan", "Morgan_r2", "BLEU", "METEOR", "METEOR_valid_only"]

    if args.mode == "direct_t2m":
        print(f">>> [direct_t2m] text -> mol ({len(gt_descs)} samples, mode={args.prompt_mode})", flush=True)
        t2m_prompts = [INSTRUCTION_T2M.format(d) for d in gt_descs]
        t2m_smiles = generate_batch(llm, t2m_prompts, prompt_mode=args.prompt_mode, max_tokens=256)
        df_t2m = evaluate_text2mol(gt_smiles, t2m_smiles)
        df_t2m["input_description"] = gt_descs
        summary = {
            "model_path": args.model_path,
            "test_tsv": args.test_tsv,
            "mode": "direct_t2m",
            "n_samples": len(gt_smiles),
            "prompt_mode": args.prompt_mode,
            "direct_t2m": summarize_df(df_t2m, t2m_cols),
        }
        print("\n=== DIRECT T2M EVALUATION SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        with pd.ExcelWriter(args.output_file) as writer:
            df_t2m.to_excel(writer, sheet_name="direct_t2m", index=False)
        if args.summary_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
            with open(args.summary_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        return

    m2t_template = INSTRUCTION_M2T_NO_SMILES if args.prompt_mode == "qwen3_nothink" else INSTRUCTION_M2T

    print(f">>> [1/3] mol -> text ({len(gt_smiles)} samples, mode={args.prompt_mode})", flush=True)
    m2t_prompts = [m2t_template.format(s) for s in gt_smiles]
    gen_descs = generate_batch(llm, m2t_prompts, prompt_mode=args.prompt_mode, max_tokens=args.max_tokens)

    if args.save_generated_tsv:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_generated_tsv)), exist_ok=True)
        pd.DataFrame({"SMILES": gt_smiles, "description": gen_descs}).to_csv(
            args.save_generated_tsv, sep="\t", index=False
        )
        print(f"Saved materialized generated dataset to {args.save_generated_tsv}", flush=True)

    print(f">>> [2/3] generated text -> mol (Round-Trip)", flush=True)
    rt_prompts = [INSTRUCTION_T2M.format(d) for d in gen_descs]
    rt_smiles = generate_batch(llm, rt_prompts, prompt_mode=args.prompt_mode, max_tokens=256)

    print(f">>> [3/3] reference text -> mol (Ref-T2M)", flush=True)
    t2m_prompts = [INSTRUCTION_T2M.format(d) for d in gt_descs]
    t2m_smiles = generate_batch(llm, t2m_prompts, prompt_mode=args.prompt_mode, max_tokens=256)

    df_rt = evaluate_text2mol(gt_smiles, rt_smiles)
    df_t2m = evaluate_text2mol(gt_smiles, t2m_smiles)
    df_m2t = evaluate_mol2text(gt_descs, gen_descs)

    # Zero-length-threshold SMILES leakage auditing
    exact_leak_flags = [has_exact_smiles_leak(d, s) for s, d in zip(gt_smiles, gen_descs)]
    guard_leak_flags = []
    for s, d in zip(gt_smiles, gen_descs):
        leaked, reason = is_smiles_leaked(d, s)
        guard_leak_flags.append(bool(leaked and ("smiles" in reason or reason == "rdkit_parsable_token")))

    df_rt["caption"] = gen_descs
    df_rt["exact_smiles_leak"] = [int(x) for x in exact_leak_flags]
    df_rt["guard_smiles_leak"] = [int(x) for x in guard_leak_flags]

    non_leaked_exact = sum(
        int(ex == 1 and not lk) for ex, lk in zip(df_rt["exact_match"].tolist(), exact_leak_flags)
    )

    m2t_cols = ["BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR"]
    summary = {
        "model_path": args.model_path,
        "test_tsv": args.test_tsv,
        "mode": "full",
        "n_samples": len(gt_smiles),
        "prompt_mode": args.prompt_mode,
        "round_trip": summarize_df(df_rt, t2m_cols),
        "ref_t2m": summarize_df(df_t2m, t2m_cols),
        "mol2text": summarize_df(df_m2t, m2t_cols),
        "smiles_leakage": {
            "exact_any_len": sum(exact_leak_flags),
            "guard_flagged": sum(guard_leak_flags),
            "non_leaked_rt_exact": non_leaked_exact,
            "total": len(gt_smiles),
        },
    }

    print("\n=== EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    with pd.ExcelWriter(args.output_file) as writer:
        df_rt.to_excel(writer, sheet_name="round_trip", index=False)
        df_t2m.to_excel(writer, sheet_name="text2mol", index=False)
        df_m2t.to_excel(writer, sheet_name="mol2text", index=False)
    print(f"Saved Excel to {args.output_file}", flush=True)

    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
