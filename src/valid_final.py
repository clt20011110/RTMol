"""Fixed & comprehensive evaluation script for RTMol (Table 1 Round-Trip + Table 2 Ref-T2M + Mol2Text + SMILES Leakage Audit).

Fixes over original src/valid_final.py:
1. Adds `if __name__ == "__main__":` guard (fixes vLLM 0.8.4 multiprocessing.spawn crash).
2. Fixes line 169 bug where `descriptions_label` mistakenly read SMILES instead of descriptions.
3. Parameterizes model path, test TSV/parquet, prompt mode (`human_assistant`, `chat`, `raw`),
   tensor parallel size, and output JSON/Excel paths (removes all hardcoded HPC paths).
4. Reports both Morgan(r=3) (matching original valid_final.py) and Morgan(r=2) (ECFP4),
   both raw METEOR and zero-on-invalid METEOR, and strict SMILES leakage rate in captions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("VLLM_USE_V1", "0")

import Levenshtein
import nltk
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rouge_score import rouge_scorer

RDLogger.DisableLog("rdApp.*")

# Allow importing anti-SMILES-leakage checker from sibling reward module
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from reward.rtmol_reward import is_smiles_leaked

M2T_PROMPT = (
    "You are an expert chemist. Given the molecule SMILES, your task is to provide the detailed "
    "description of the molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided.\n"
    "Molecule SMILES: {}\n"
    "Description:\n"
)

T2M_PROMPT = (
    "You are an expert chemist. Given the molecular requirement description, your task is to "
    "design a new molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided. You should only "
    "reply with SMILES string notations to represent the designed molecule. The SMILES must be "
    "valid and chemically reasonable.\n"
    "Molecular requirement description: {}\n"
    "Molecule SMILES:"
)


def ensure_nltk_data(nltk_dir: str = "") -> None:
    if nltk_dir:
        nltk.data.path.insert(0, nltk_dir)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


def standardize_smiles(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def evaluate_text2mol(label: str, pred: str) -> dict:
    label_s = (label or "").strip()
    pred_s = (pred or "").strip()
    pred_line = pred_s.splitlines()[0].strip() if pred_s else ""

    exact_raw = int(label_s == pred_line)
    smoothie = SmoothingFunction().method4
    reference = [list(label_s)]
    hypothesis = list(pred_line)
    bleu = sentence_bleu(reference, hypothesis, smoothing_function=smoothie) if hypothesis else 0.0
    dis = Levenshtein.distance(label_s, pred_line)
    meteor_raw = meteor_score(reference, hypothesis) if hypothesis else 0.0

    std_l = standardize_smiles(label_s)
    std_p = standardize_smiles(pred_line)
    valid = int(std_p != "")
    if not valid:
        return {
            "original_smiles": label_s,
            "restored_smiles": pred_line,
            "Exact": exact_raw,
            "BLEU": bleu,
            "Dis": dis,
            "valid": 0,
            "exact_match": 0,
            "MACCS": 0.0,
            "RDK": 0.0,
            "Morgan": 0.0,
            "Morgan_r2": 0.0,
            "METEOR": 0.0,
            "METEOR_raw": meteor_raw,
        }

    exact_match = int(std_l == std_p)
    mol1 = Chem.MolFromSmiles(label_s)
    mol2 = Chem.MolFromSmiles(pred_line)
    if mol1 is None or mol2 is None:
        maccs = rdk = morgan3 = morgan2 = 0.0
    else:
        maccs = DataStructs.TanimotoSimilarity(
            AllChem.GetMACCSKeysFingerprint(mol1), AllChem.GetMACCSKeysFingerprint(mol2)
        )
        rdk = DataStructs.TanimotoSimilarity(AllChem.RDKFingerprint(mol1), AllChem.RDKFingerprint(mol2))
        morgan3 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(mol1, 3, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(mol2, 3, nBits=2048),
        )
        morgan2 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=2048),
        )

    return {
        "original_smiles": label_s,
        "restored_smiles": pred_line,
        "Exact": exact_raw,
        "BLEU": bleu,
        "Dis": dis,
        "valid": 1,
        "exact_match": exact_match,
        "MACCS": maccs,
        "RDK": rdk,
        "Morgan": morgan3,
        "Morgan_r2": morgan2,
        "METEOR": meteor_raw,
        "METEOR_raw": meteor_raw,
    }


def evaluate_mol2text(label: str, pred: str) -> dict:
    label_s = (label or "").strip()
    pred_s = (pred or "").strip()
    smoothie = SmoothingFunction().method4
    reference = [label_s.split()]
    hypothesis = pred_s.split()

    bleu2 = sentence_bleu(reference, hypothesis, weights=(0.5, 0.5), smoothing_function=smoothie) if hypothesis else 0.0
    bleu4 = sentence_bleu(reference, hypothesis, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie) if hypothesis else 0.0
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rs = scorer.score(label_s, pred_s)
    meteor = meteor_score(reference, hypothesis) if hypothesis else 0.0

    return {
        "BLEU-2": bleu2,
        "BLEU-4": bleu4,
        "ROUGE-1": rs["rouge1"].fmeasure,
        "ROUGE-2": rs["rouge2"].fmeasure,
        "ROUGE-L": rs["rougeL"].fmeasure,
        "METEOR": meteor,
    }


def run_generation(llm, raw_prompts, prompt_mode: str, max_tokens: int) -> list:
    from vllm import SamplingParams

    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    if prompt_mode == "chat":
        msgs = [[{"role": "user", "content": p}] for p in raw_prompts]
        outs = llm.chat(msgs, sp)
    elif prompt_mode == "human_assistant":
        formatted = [f"Human: {p}\nAssistant:" for p in raw_prompts]
        outs = llm.generate(formatted, sp)
    elif prompt_mode == "qwen3_nothink":
        formatted = [f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n" for p in raw_prompts]
        outs = llm.generate(formatted, sp)
    else:
        outs = llm.generate(raw_prompts, sp)
    return [o.outputs[0].text.strip() for o in outs]


def main() -> None:
    parser = argparse.ArgumentParser(description="RTMol v2 Evaluation Suite")
    parser.add_argument("--model_path", type=str, required=True, help="Path to HF model directory")
    parser.add_argument("--test_tsv", type=str, required=True, help="TSV file with SMILES and description columns")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save Excel file (.xlsx)")
    parser.add_argument("--summary_json", type=str, default="", help="Optional path to save summary JSON")
    parser.add_argument("--prompt_mode", choices=["human_assistant", "qwen3_nothink", "chat", "raw"], default="human_assistant")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--gpu_mem", type=float, default=0.80, help="vLLM gpu_memory_utilization")
    parser.add_argument("--max_tokens_desc", type=int, default=512)
    parser.add_argument("--max_tokens_smi", type=int, default=256)
    parser.add_argument("--nltk_data", type=str, default=os.environ.get("NLTK_DATA", ""))
    args = parser.parse_args()

    ensure_nltk_data(args.nltk_data)

    df_test = pd.read_csv(args.test_tsv, sep="\t", on_bad_lines="skip")
    gt_smiles = df_test["SMILES"].astype(str).str.strip().tolist()
    gt_descs = df_test["description"].astype(str).str.strip().tolist()

    from vllm import LLM

    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
    )

    print(f">>> [1/3] mol -> text ({len(gt_smiles)} samples, mode={args.prompt_mode})", flush=True)
    m2t_prompts = [M2T_PROMPT.format(s) for s in gt_smiles]
    gen_descs = run_generation(llm, m2t_prompts, args.prompt_mode, args.max_tokens_desc)

    print(">>> [2/3] generated text -> mol (Round-Trip)", flush=True)
    rt_prompts = [T2M_PROMPT.format(d) for d in gen_descs]
    rt_smiles = run_generation(llm, rt_prompts, args.prompt_mode, args.max_tokens_smi)

    print(">>> [3/3] reference text -> mol (Ref-T2M)", flush=True)
    t2m_prompts = [T2M_PROMPT.format(d) for d in gt_descs]
    t2m_smiles = run_generation(llm, t2m_prompts, args.prompt_mode, args.max_tokens_smi)

    mol2text_rows = [evaluate_mol2text(lbl, pred) for lbl, pred in zip(gt_descs, gen_descs)]
    t2m_rows = [evaluate_text2mol(lbl, pred) for lbl, pred in zip(gt_smiles, t2m_smiles)]
    rt_rows = [evaluate_text2mol(lbl, pred) for lbl, pred in zip(gt_smiles, rt_smiles)]

    # SMILES leakage audit
    exact_leak = 0
    guard_leak = 0
    leak_flags = []
    for smi, desc in zip(gt_smiles, gen_descs):
        if len(smi) >= 8 and smi in desc:
            exact_leak += 1
        leaked, reason = is_smiles_leaked(desc, smi)
        if leaked and ("smiles" in reason or reason == "rdkit_parsable_token"):
            guard_leak += 1
        leak_flags.append(reason)

    df1 = pd.DataFrame(mol2text_rows)
    df1["description_label"] = gt_descs
    df1["description_pred"] = gen_descs
    df1["leak_check"] = leak_flags
    df2 = pd.DataFrame(t2m_rows)
    df3 = pd.DataFrame(rt_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with pd.ExcelWriter(args.output_file) as writer:
        df1.to_excel(writer, sheet_name="mol2text", index=False)
        df2.to_excel(writer, sheet_name="text2mol", index=False)
        df3.to_excel(writer, sheet_name="round-trip", index=False)

    def _agg(df: pd.DataFrame, cols: list) -> dict:
        return {c: round(float(df[c].mean()), 4) for c in cols if c in df.columns}

    summary = {
        "model_path": args.model_path,
        "test_tsv": args.test_tsv,
        "n_samples": len(gt_smiles),
        "prompt_mode": args.prompt_mode,
        "round_trip": _agg(df3, ["exact_match", "valid", "MACCS", "RDK", "Morgan", "Morgan_r2", "BLEU", "METEOR", "METEOR_raw"]),
        "ref_t2m": _agg(df2, ["exact_match", "valid", "MACCS", "RDK", "Morgan", "Morgan_r2", "BLEU", "METEOR", "METEOR_raw"]),
        "mol2text": _agg(df1, ["BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L", "METEOR"]),
        "smiles_leakage": {"exact_substring": exact_leak, "guard_flagged": guard_leak, "total": len(gt_smiles)},
    }
    print("\n=== EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(f"Saved Excel to {args.output_file}", flush=True)


if __name__ == "__main__":
    main()
