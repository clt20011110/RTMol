"""Unified RTMol v3 Reward Module (Exact Paper Eq. 7-8 Aligned).

Key guarantees:
1. Exact normalized Paper Eq. (7)-(8) chemical reward S(x, x') in [0, 1]:
   - Invalid SMILES (or strings with trailing prose/internal whitespace): 0.0
   - Valid SMILES: 0.25 * (MACCS + RDK + Morgan(r=3) + Exact(canonical isomeric)) in [0, 1].
2. Strict single-token SMILES parsing (prevents RDKit from accepting trailing prose as molecule name).
3. Zero-length-threshold Anti-SMILES-Leakage Guard in Phase 2 (catches both long SMILES >= 6
   and short SMILES 2 <= len < 6 such as [25Mg] or C1CC1 via boundary matching).
4. Normalized [0, 1] textual rewards for equal-scale Table 4 ablations:
   - RTMOL_REWARD_TYPE=chem           : Paper Eq. (7)-(8) chemical reward + round-trip
   - RTMOL_REWARD_TYPE=text           : 0.5 * (char-BLEU + char-METEOR) + round-trip
   - RTMOL_REWARD_TYPE=unidirectional : chem reward on T2M + 0.5 * (BLEU-4 + METEOR) on M2T (no RT)
5. Concurrent HTTP batching to a persistent frozen Generator vLLM server (T=0.0, optional sleep-mode).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

T2M_INSTRUCTION = (
    "You are an expert chemist. Given the molecular requirement description, your task is to "
    "design a new molecule using your experienced chemical knowledge.\n"
    "Please strictly follow the format, no other information can be provided. You should only "
    "reply with SMILES string notations to represent the designed molecule. The SMILES must be "
    "valid and chemically reasonable.\n"
    "Molecular requirement description: {}\n"
    "Molecule SMILES:"
)

_SMILES_SYNTAX_PATTERNS = [
    re.compile(r"\[C@{1,2}H?\]"),               # chiral SMILES brackets e.g. [C@H], [C@@H]
    re.compile(r"\[nH\]|\[O-\]|\[N\+\]"),       # explicit SMILES atom brackets
    re.compile(r"\[\d+[A-Z][a-z]?[+-]?\d*\]"),  # isotope/ion brackets e.g. [25Mg], [13C]
    re.compile(r"\(=O\)|C\(=O\)|S\(=O\)"),      # SMILES branch double-bond carbonyl/sulfonyl
    re.compile(r"c1[cnos]|c2[cnos]"),           # lowercase aromatic ring closures
    re.compile(r"C1[CNOS]|C2[CNOS]"),           # aliphatic ring closures e.g. C1CC1
    re.compile(r"=C[/\\]|[/\\]C="),             # E/Z cis-trans SMILES slashes
    re.compile(r"O\[C@|N\[C@|C\[C@"),           # chiral attachment
]

_SMILES_PUNCT_RE = re.compile(r"[()=#\[\]@\\/]")


def strict_extract_smiles(text: str) -> Tuple[str, bool]:
    """Extract first non-empty line as candidate SMILES; flag extra lines."""
    if not text:
        return "", False
    stripped = str(text).strip()
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return "", False
    return lines[0], len(lines) > 1


def strict_mol_from_smiles(smiles: str):
    """Strict RDKit SMILES parser rejecting any internal whitespace / trailing prose."""
    if not smiles:
        return None
    s = str(smiles).strip()
    if not s or any(ch.isspace() for ch in s):
        return None
    try:
        return Chem.MolFromSmiles(s)
    except Exception:
        return None


def _canonical_smiles(smiles: str, isomeric: bool = True) -> str:
    mol = strict_mol_from_smiles(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    except Exception:
        return ""


def compute_generator_metrics(pred_raw: str, true_smi: str) -> Dict[str, float]:
    """Compute exact normalized Paper Eq. (7)-(8) chemical similarity reward S(x, x') in [0, 1]."""
    pred_smi, has_extra_lines = strict_extract_smiles(pred_raw)
    if not pred_smi or not true_smi:
        return {
            "score": 0.0,
            "valid": 0.0,
            "exact": 0.0,
            "maccs": 0.0,
            "rdk": 0.0,
            "morgan": 0.0,
            "morgan_r2": 0.0,
        }

    pred_mol = strict_mol_from_smiles(pred_smi)
    true_mol = strict_mol_from_smiles(true_smi)
    if pred_mol is None or true_mol is None:
        return {
            "score": 0.0,
            "valid": 0.0,
            "exact": 0.0,
            "maccs": 0.0,
            "rdk": 0.0,
            "morgan": 0.0,
            "morgan_r2": 0.0,
        }

    try:
        canon_pred_iso = Chem.MolToSmiles(pred_mol, canonical=True, isomericSmiles=True)
        canon_true_iso = Chem.MolToSmiles(true_mol, canonical=True, isomericSmiles=True)
        exact = 1.0 if canon_pred_iso == canon_true_iso else 0.0

        maccs = DataStructs.TanimotoSimilarity(
            AllChem.GetMACCSKeysFingerprint(pred_mol),
            AllChem.GetMACCSKeysFingerprint(true_mol),
        )
        rdk = DataStructs.TanimotoSimilarity(
            AllChem.RDKFingerprint(pred_mol),
            AllChem.RDKFingerprint(true_mol),
        )
        morgan_r3 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(pred_mol, 3, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(true_mol, 3, nBits=2048),
        )
        morgan_r2 = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(pred_mol, 2, nBits=2048),
            AllChem.GetMorganFingerprintAsBitVect(true_mol, 2, nBits=2048),
        )

        # Exact normalized Paper Eq. (7)-(8): S(x, x') in [0, 1]
        score = 0.25 * (maccs + rdk + morgan_r3 + exact)
        if has_extra_lines:
            score = 0.5 * score

        return {
            "score": float(score),
            "valid": 1.0,
            "exact": exact,
            "maccs": float(maccs),
            "rdk": float(rdk),
            "morgan": float(morgan_r3),
            "morgan_r2": float(morgan_r2),
        }
    except Exception:
        return {
            "score": 0.0,
            "valid": 0.0,
            "exact": 0.0,
            "maccs": 0.0,
            "rdk": 0.0,
            "morgan": 0.0,
            "morgan_r2": 0.0,
        }


def has_exact_smiles_leak(caption: str, true_smi: str) -> bool:
    """Zero-length-threshold check for verbatim input/canonical SMILES leakage.

    - For len >= 6: case-sensitive exact substring match.
    - For 2 <= len < 6: token-boundary match (catches [25Mg], C1CC1, CCO, O=C=O, etc.,
      without false-matching single letters inside normal words).
    """
    if not caption or not true_smi:
        return False
    text = str(caption)
    candidates = {str(true_smi).strip()}
    c_iso = _canonical_smiles(true_smi, isomeric=True)
    c_conn = _canonical_smiles(true_smi, isomeric=False)
    if c_iso:
        candidates.add(c_iso)
    if c_conn:
        candidates.add(c_conn)

    for smi in candidates:
        if not smi:
            continue
        if len(smi) >= 6:
            if smi in text:
                return True
        elif len(smi) >= 2:
            pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(smi) + r"(?![A-Za-z0-9])")
            if pat.search(text):
                return True
    return False


def is_smiles_leaked(caption: str, true_smi: str) -> Tuple[bool, str]:
    """Detect whether a generated caption leaks raw SMILES (any length >= 2) or is degenerate."""
    if not caption or not str(caption).strip():
        return True, "empty"
    text = str(caption).strip()
    if len(text) < 20:
        return True, "too_short"
    if len(text) > 1200:
        return True, "too_long"

    # 1. Exact input/canonical SMILES leakage (NO len>=8 blind spot!)
    if has_exact_smiles_leak(text, true_smi):
        return True, "exact_smiles_leak"

    # 2. Explicit SMILES syntax markers
    for pat in _SMILES_SYNTAX_PATTERNS:
        if pat.search(text):
            return True, "smiles_syntax"

    # 3. Partial SMILES copying (sliding window of length 10)
    candidates_smi = {str(true_smi).strip()}
    c_iso = _canonical_smiles(true_smi, isomeric=True)
    if c_iso:
        candidates_smi.add(c_iso)
    for smi in candidates_smi:
        if len(smi) >= 12:
            for start in range(0, len(smi) - 9, 3):
                chunk = smi[start : start + 10]
                if _SMILES_PUNCT_RE.search(chunk) and chunk in text:
                    return True, "partial_smiles_chunk"

    # 4. Any single token >= 6 chars with SMILES syntax that parses as a molecule >= 4 heavy atoms
    for tok in re.split(r"\s+", text):
        tok_clean = tok.strip(".,;:'\"`()")
        if len(tok_clean) >= 6 and _SMILES_PUNCT_RE.search(tok_clean):
            if re.search(r"[a-z]{3,}-[a-z]{3,}", tok_clean):
                continue
            mol = strict_mol_from_smiles(tok_clean)
            if mol is not None and mol.GetNumHeavyAtoms() >= 4:
                return True, "rdkit_parsable_token"

    # 5. Repetitive degeneration guard
    words = text.lower().split()
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(ngrams)) / len(ngrams) < 0.45:
            return True, "repetitive_text"

    return False, "clean"


def _post_control(url: str, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
    except Exception as exc:
        print(f"[rtmol_reward] control endpoint {url} warning: {exc}", flush=True)


def _compute_text_reward(pred_raw: str, true_smi: str) -> float:
    """Normalized [0, 1] character-level BLEU + METEOR reward for Table 4 'text. with RT'."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score

    pred_smi, _ = strict_extract_smiles(pred_raw)
    if not pred_smi or not true_smi:
        return 0.0
    ref = [list(true_smi.strip())]
    hyp = list(pred_smi.strip())
    smoothie = SmoothingFunction().method4
    bleu = sentence_bleu(ref, hyp, smoothing_function=smoothie)
    met = meteor_score(ref, hyp)
    return float(0.5 * (bleu + met))


def _compute_caption_text_reward(pred_caption: str, ref_caption: str) -> float:
    """Normalized [0, 1] captioning BLEU-4 + METEOR reward for Table 4 'without RT'."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from nltk.translate.meteor_score import meteor_score

    if not pred_caption or not pred_caption.strip() or not ref_caption:
        return 0.0
    ref = [ref_caption.strip().split()]
    hyp = pred_caption.strip().split()
    if not hyp:
        return 0.0
    smoothie = SmoothingFunction().method4
    bleu4 = sentence_bleu(ref, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
    met = meteor_score(ref, hyp)
    return float(0.5 * (bleu4 + met))


def _query_vllm_server_batch(
    captions: List[str],
    endpoints: List[str],
    model_name: str,
    prompt_mode: str = "human_assistant",
    max_tokens: int = 256,
    max_workers: int = 64,
    timeout: float = 120.0,
) -> List[str]:
    """Query persistent vLLM OpenAI-compatible HTTP server(s) concurrently with T=0.0."""
    if not captions:
        return []

    def _call_one(idx_and_cap: Tuple[int, str]) -> Tuple[int, str]:
        idx, cap = idx_and_cap
        base_url = endpoints[idx % len(endpoints)].rstrip("/")
        user_msg = T2M_INSTRUCTION.format(cap.strip())

        if prompt_mode == "chat":
            url = f"{base_url}/v1/chat/completions"
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": user_msg}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        else:
            url = f"{base_url}/v1/completions"
            if prompt_mode == "human_assistant":
                prompt_str = f"Human: {user_msg}\nAssistant:"
            elif prompt_mode == "qwen3_nothink":
                prompt_str = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            else:
                prompt_str = user_msg
            payload = {
                "model": model_name,
                "prompt": prompt_str,
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                if prompt_mode == "chat":
                    return idx, choice["message"]["content"]
                return idx, choice["text"]
        except Exception as exc:
            print(f"[rtmol_reward] vLLM HTTP error on item {idx}: {exc}", flush=True)
            return idx, ""

    outputs = [""] * len(captions)
    workers = min(max_workers, max(1, len(captions)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, text in ex.map(_call_one, enumerate(captions)):
            outputs[idx] = text
    empty_cnt = sum(1 for o in outputs if not o)
    if len(captions) >= 16 and empty_cnt / len(captions) > 0.5:
        raise RuntimeError(
            f"[rtmol_reward] Frozen Generator server returned empty/error on {empty_cnt}/{len(captions)} prompts; aborting instead of silently scoring 0."
        )
    return outputs


def compute_score(solution_str: str, ground_truth: str, **kwargs: Any) -> float:
    """Single-item reward interface for text-to-molecule (chebi) tasks."""
    return compute_generator_metrics(solution_str, ground_truth)["score"]


def compute_scores(
    data_sources: List[str],
    solution_strs: List[str],
    ground_truths: List[str],
    extra_infos: Optional[List[Any]] = None,
    **kwargs: Any,
) -> List[float]:
    """Batch reward interface for VERL BatchRewardManager supporting mixed chebi + molcap batches."""
    n = len(solution_strs)
    scores: List[float] = [0.0] * n

    chebi_indices: List[int] = []
    molcap_indices: List[int] = []
    for i, ds in enumerate(data_sources):
        ds_str = str(ds)
        if ds_str in ("chebi", "chebi_v2", "chebi_v3", "t2m"):
            chebi_indices.append(i)
        elif ds_str in ("molcap", "molcap_v2", "molcap_v3", "m2t"):
            molcap_indices.append(i)
        else:
            raise NotImplementedError(f"Unsupported data_source={ds_str!r} in rtmol_reward.compute_scores")

    reward_type = os.environ.get("RTMOL_REWARD_TYPE", "chem").lower()

    # 1. Generator (text -> mol) items
    if chebi_indices:
        c_valid = c_exact = c_maccs = c_rdk = c_morgan = 0.0
        for idx in chebi_indices:
            m = compute_generator_metrics(solution_strs[idx], ground_truths[idx])
            if reward_type == "text":
                scores[idx] = _compute_text_reward(solution_strs[idx], ground_truths[idx])
            else:
                scores[idx] = m["score"]
            c_valid += m["valid"]
            c_exact += m["exact"]
            c_maccs += m["maccs"]
            c_rdk += m["rdk"]
            c_morgan += m["morgan"]
        k = len(chebi_indices)
        print(
            f"[RTMol-Reward][chebi({reward_type}) n={k}] valid={c_valid/k:.3f} exact={c_exact/k:.3f} "
            f"maccs={c_maccs/k:.3f} rdk={c_rdk/k:.3f} morgan={c_morgan/k:.3f}",
            flush=True,
        )

    # 2. Captioner (mol -> text) items
    if molcap_indices and reward_type == "unidirectional":
        t_sum = 0.0
        leaked_total = 0
        for idx in molcap_indices:
            ei = extra_infos[idx] if extra_infos is not None and idx < len(extra_infos) else None
            ref_desc = ei.get("description", "") if isinstance(ei, dict) else ""
            leaked, reason = is_smiles_leaked(solution_strs[idx], ground_truths[idx])
            if leaked:
                scores[idx] = -0.5 if ("smiles" in reason or reason == "rdkit_parsable_token") else -0.2
                leaked_total += 1
            else:
                sc = _compute_caption_text_reward(solution_strs[idx], ref_desc)
                scores[idx] = sc
                t_sum += sc
        k = len(molcap_indices)
        print(
            f"[RTMol-Reward][molcap(unidirectional) n={k}] leaked={leaked_total}/{k} mean_text_reward={t_sum/k:.3f}",
            flush=True,
        )
    elif molcap_indices:
        endpoints_env = os.environ.get("RTMOL_GEN_ENDPOINTS", "http://127.0.0.1:8001")
        endpoints = [e.strip() for e in endpoints_env.split(",") if e.strip()]
        model_name = os.environ.get("RTMOL_GEN_MODEL", "generator")
        prompt_mode = os.environ.get("RTMOL_GEN_PROMPT_MODE", "human_assistant")
        max_tokens = int(os.environ.get("RTMOL_GEN_MAX_TOKENS", "256"))

        clean_indices: List[int] = []
        clean_captions: List[str] = []
        leak_reasons: Dict[str, int] = {}

        for idx in molcap_indices:
            leaked, reason = is_smiles_leaked(solution_strs[idx], ground_truths[idx])
            if leaked:
                scores[idx] = -0.5 if ("smiles" in reason or reason == "rdkit_parsable_token") else -0.2
                leak_reasons[reason] = leak_reasons.get(reason, 0) + 1
            else:
                clean_indices.append(idx)
                clean_captions.append(solution_strs[idx])

        sleep_mode = os.environ.get("RTMOL_GEN_SLEEP_MODE", "0") == "1"
        if sleep_mode and clean_captions:
            for ep in endpoints:
                _post_control(f"{ep.rstrip('/')}/wake_up")
        try:
            gen_outputs = _query_vllm_server_batch(
                clean_captions,
                endpoints=endpoints,
                model_name=model_name,
                prompt_mode=prompt_mode,
                max_tokens=max_tokens,
            )
        finally:
            if sleep_mode and clean_captions:
                for ep in endpoints:
                    _post_control(f"{ep.rstrip('/')}/sleep?level=1")

        m_valid = m_exact = m_maccs = m_rdk = m_morgan = 0.0
        for idx, gen_smi in zip(clean_indices, gen_outputs):
            m = compute_generator_metrics(gen_smi, ground_truths[idx])
            if reward_type == "text":
                scores[idx] = _compute_text_reward(gen_smi, ground_truths[idx])
            else:
                scores[idx] = m["score"]
            m_valid += m["valid"]
            m_exact += m["exact"]
            m_maccs += m["maccs"]
            m_rdk += m["rdk"]
            m_morgan += m["morgan"]

        k = len(molcap_indices)
        leaked_total = k - len(clean_indices)
        print(
            f"[RTMol-Reward][molcap({reward_type}) n={k}] leaked={leaked_total}/{k} ({leak_reasons}) "
            f"valid={m_valid/k:.3f} exact={m_exact/k:.3f} "
            f"maccs={m_maccs/k:.3f} rdk={m_rdk/k:.3f} morgan={m_morgan/k:.3f}",
            flush=True,
        )
        if clean_indices:
            ex_i = clean_indices[0]
            print(
                f"[RTMol-Reward][sample] caption={solution_strs[ex_i][:160]!r} | "
                f"gen_smi={gen_outputs[0].strip()[:80]!r} | gt={ground_truths[ex_i][:80]!r} | score={scores[ex_i]:.3f}",
                flush=True,
            )

    return scores
