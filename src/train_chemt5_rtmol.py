"""Round-Trip GRPO Training & Evaluation for Encoder-Decoder ChemT5-0.2B.

Implements the exact RTMol Algorithm 1 (corrected) for T5-architecture models
(e.g., GT4SD/multitask-text-and-chemistry-t5-base-augm), which are not natively
supported by decoder-only VERL/vLLM pipelines.

Official ChemT5 task prefixes:
  - Captioner (mol -> text): "Caption the following SMILES: {smiles}"
  - Generator (text -> mol): "Write in SMILES the described molecule: {description}"
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import Levenshtein
import nltk
import pandas as pd
import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

RDLogger.DisableLog("rdApp.*")

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from reward.rtmol_reward import compute_generator_metrics, is_smiles_leaked

M2T_PREFIX = "Caption the following SMILES: "
T2M_PREFIX = "Write in SMILES the described molecule: "


def canon_smi(s: str) -> str:
    try:
        m = Chem.MolFromSmiles(str(s).strip())
        return Chem.MolToSmiles(m, canonical=True) if m is not None else ""
    except Exception:
        return ""


def load_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", on_bad_lines="skip").dropna(subset=["SMILES", "description"]).copy()
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    df["canon"] = df["SMILES"].map(canon_smi)
    return df[df["canon"] != ""].reset_index(drop=True)


@torch.no_grad()
def batch_generate(
    model,
    tokenizer,
    prompts: List[str],
    device: torch.device,
    batch_size: int = 64,
    max_new_tokens: int = 256,
    do_sample: bool = False,
    num_return_sequences: int = 1,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> Tuple[List[str], List[torch.Tensor]]:
    """Generate decoded strings (and token id tensors) in batches."""
    model.eval()
    all_texts: List[str] = []
    all_seqs: List[torch.Tensor] = []

    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            num_return_sequences=num_return_sequences,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        out_ids = model.generate(**enc, **gen_kwargs)
        texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        all_texts.extend([t.strip() for t in texts])
        # Store per-sequence generated ids (strip leading decoder_start_token_id)
        for row in out_ids:
            all_seqs.append(row[1:].detach().cpu())
    return all_texts, all_seqs


def compute_seq_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probs of labels under seq2seq model.

    Returns:
      token_logps: [B, L]
      mask: [B, L] float mask (1 for non-pad tokens)
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    logits = outputs.logits  # [B, L, V]
    log_probs = F.log_softmax(logits, dim=-1)
    mask = (labels != -100).float()
    safe_labels = labels.clamp(min=0)
    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return token_logps * mask, mask


def evaluate_chemt5(
    model,
    tokenizer,
    gt_smiles: List[str],
    gt_descs: List[str],
    device: torch.device,
    tag: str,
    out_dir: str,
) -> Dict:
    """Evaluate ChemT5 on Table 1 (Round-Trip), Table 2 (Ref-T2M), and Mol2Text."""
    m2t_prompts = [M2T_PREFIX + s for s in gt_smiles]
    gen_descs, _ = batch_generate(model, tokenizer, m2t_prompts, device, batch_size=64, max_new_tokens=256, do_sample=False)

    rt_prompts = [T2M_PREFIX + d for d in gen_descs]
    rt_smiles, _ = batch_generate(model, tokenizer, rt_prompts, device, batch_size=64, max_new_tokens=256, do_sample=False)

    t2m_prompts = [T2M_PREFIX + d for d in gt_descs]
    t2m_smiles, _ = batch_generate(model, tokenizer, t2m_prompts, device, batch_size=64, max_new_tokens=256, do_sample=False)

    smoothie = SmoothingFunction().method4
    r_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def _eval_t2m(labels, preds):
        rows = []
        for l, p in zip(labels, preds):
            l_s, p_s = l.strip(), p.strip().splitlines()[0].strip() if p.strip() else ""
            ref, hyp = [list(l_s)], list(p_s)
            bleu = sentence_bleu(ref, hyp, smoothing_function=smoothie) if hyp else 0.0
            met = meteor_score(ref, hyp) if hyp else 0.0
            sl, sp = canon_smi(l_s), canon_smi(p_s)
            valid = int(sp != "")
            if not valid:
                rows.append({"exact_match": 0, "valid": 0, "MACCS": 0.0, "RDK": 0.0, "Morgan": 0.0, "Morgan_r2": 0.0, "BLEU": bleu, "METEOR": 0.0, "METEOR_raw": met})
            else:
                m1, m2 = Chem.MolFromSmiles(l_s), Chem.MolFromSmiles(p_s)
                maccs = DataStructs.TanimotoSimilarity(AllChem.GetMACCSKeysFingerprint(m1), AllChem.GetMACCSKeysFingerprint(m2))
                rdk = DataStructs.TanimotoSimilarity(AllChem.RDKFingerprint(m1), AllChem.RDKFingerprint(m2))
                m3 = DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m1, 3, nBits=2048), AllChem.GetMorganFingerprintAsBitVect(m2, 3, nBits=2048))
                m2_fp = DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048), AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048))
                rows.append({"exact_match": int(sl == sp), "valid": 1, "MACCS": maccs, "RDK": rdk, "Morgan": m3, "Morgan_r2": m2_fp, "BLEU": bleu, "METEOR": met, "METEOR_raw": met})
        return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]}

    def _eval_m2t(labels, preds):
        rows = []
        for l, p in zip(labels, preds):
            ref, hyp = [l.split()], p.split()
            b2 = sentence_bleu(ref, hyp, weights=(0.5, 0.5), smoothing_function=smoothie) if hyp else 0.0
            b4 = sentence_bleu(ref, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie) if hyp else 0.0
            rs = r_scorer.score(l, p)
            met = meteor_score(ref, hyp) if hyp else 0.0
            rows.append({"BLEU-2": b2, "BLEU-4": b4, "ROUGE-1": rs["rouge1"].fmeasure, "ROUGE-2": rs["rouge2"].fmeasure, "ROUGE-L": rs["rougeL"].fmeasure, "METEOR": met})
        return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]}

    exact_leak = sum(1 for s, d in zip(gt_smiles, gen_descs) if len(s) >= 8 and s in d)
    guard_leak = sum(1 for s, d in zip(gt_smiles, gen_descs) if is_smiles_leaked(d, s)[0] and ("smiles" in is_smiles_leaked(d, s)[1] or is_smiles_leaked(d, s)[1] == "rdkit_parsable_token"))

    summary = {
        "tag": tag,
        "n_samples": len(gt_smiles),
        "round_trip": _eval_t2m(gt_smiles, rt_smiles),
        "ref_t2m": _eval_t2m(gt_smiles, t2m_smiles),
        "mol2text": _eval_m2t(gt_descs, gen_descs),
        "smiles_leakage": {"exact_substring": exact_leak, "guard_flagged": guard_leak, "total": len(gt_smiles)},
    }
    print(f"\n=== [{tag}] EVALUATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def grpo_step(
    model,
    ref_model,
    optimizer,
    tokenizer,
    prompts: List[str],
    seqs: List[torch.Tensor],
    rewards: List[float],
    group_size: int,
    device: torch.device,
    kl_coef: float = 0.01,
    clip_eps: float = 0.2,
    micro_bs: int = 32,
) -> Dict[str, float]:
    """Perform one GRPO policy gradient update over a batch of B*G rollouts."""
    n_total = len(prompts)
    n_prompts = n_total // group_size

    # Compute group-relative advantages
    advs = torch.zeros(n_total, dtype=torch.float32)
    for p_idx in range(n_prompts):
        s, e = p_idx * group_size, (p_idx + 1) * group_size
        r_grp = torch.tensor(rewards[s:e], dtype=torch.float32)
        std = r_grp.std(unbiased=False)
        if std > 1e-6:
            advs[s:e] = (r_grp - r_grp.mean()) / (std + 1e-6)
        else:
            advs[s:e] = 0.0

    # Pad generated target sequences to uniform length
    max_len = max(max(len(x) for x in seqs), 1)
    pad_id = tokenizer.pad_token_id
    labels_all = torch.full((n_total, max_len), -100, dtype=torch.long)
    for i, seq in enumerate(seqs):
        valid = seq[seq != pad_id]
        if len(valid) == 0:
            valid = torch.tensor([tokenizer.eos_token_id], dtype=torch.long)
        labels_all[i, : len(valid)] = valid

    # Precompute old_logps & ref_logps (no grad)
    model.eval()
    ref_model.eval()
    old_logps_list, ref_logps_list = [], []
    with torch.no_grad():
        for i in range(0, n_total, micro_bs):
            enc = tokenizer(prompts[i : i + micro_bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            lbl = labels_all[i : i + micro_bs].to(device)
            olp, _ = compute_seq_logprobs(model, enc["input_ids"], enc["attention_mask"], lbl)
            rlp, _ = compute_seq_logprobs(ref_model, enc["input_ids"], enc["attention_mask"], lbl)
            old_logps_list.append(olp.cpu())
            ref_logps_list.append(rlp.cpu())
    old_logps_all = torch.cat(old_logps_list, dim=0)
    ref_logps_all = torch.cat(ref_logps_list, dim=0)

    # Policy optimization (2 PPO mini-epochs for better sample efficiency)
    model.train()
    total_pg_loss = 0.0
    total_kl_loss = 0.0
    n_micro = 0
    for _ in range(2):
        optimizer.zero_grad()
        order = list(range(n_total))
        random.shuffle(order)
        accum_steps = max(1, (n_total + micro_bs - 1) // micro_bs)
        for start in range(0, n_total, micro_bs):
            idxs = order[start : start + micro_bs]
            enc = tokenizer([prompts[k] for k in idxs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            lbl = labels_all[idxs].to(device)
            old_lp = old_logps_all[idxs].to(device)
            ref_lp = ref_logps_all[idxs].to(device)
            adv = advs[idxs].to(device).unsqueeze(-1)  # [m, 1]

            new_lp, mask = compute_seq_logprobs(model, enc["input_ids"], enc["attention_mask"], lbl)
            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            tok_counts = mask.sum(dim=-1).clamp(min=1.0)
            pg_loss = -((torch.minimum(surr1, surr2) * mask).sum(dim=-1) / tok_counts).mean()

            # Low-variance Schulman KL estimator: exp(ref - new) - (ref - new) - 1
            log_r = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl = ((torch.exp(log_r) - log_r - 1.0) * mask).sum(dim=-1) / tok_counts
            kl_loss = kl.mean()

            loss = (pg_loss + kl_coef * kl_loss) / accum_steps
            loss.backward()
            total_pg_loss += float(pg_loss.item())
            total_kl_loss += float(kl_loss.item())
            n_micro += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    return {
        "pg_loss": total_pg_loss / max(1, n_micro),
        "kl_loss": total_kl_loss / max(1, n_micro),
        "reward_mean": sum(rewards) / len(rewards),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ChemT5-0.2B RTMol Round-Trip GRPO Trainer")
    parser.add_argument("--model_path", required=True, help="Local path or HF id of ChemT5-0.2B")
    parser.add_argument("--train_tsv", required=True)
    parser.add_argument("--test_tsv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--nltk_data", default=os.environ.get("NLTK_DATA", ""))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--p1_steps", type=int, default=50)
    parser.add_argument("--p2_steps", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16, help="Prompts per GRPO step")
    parser.add_argument("--group_size", type=int, default=8, help="Rollouts per prompt")
    parser.add_argument("--replay_ratio", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl_coef", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.nltk_data:
        nltk.data.path.insert(0, args.nltk_data)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = load_tsv(args.train_tsv)
    test_df = load_tsv(args.test_tsv)
    test_canons = set(test_df["canon"].tolist())
    test_descs = set(test_df["description"].tolist())
    train_df = train_df[(~train_df["canon"].isin(test_canons)) & (~train_df["description"].isin(test_descs))].reset_index(drop=True)
    train_records = train_df.sample(frac=1.0, random_state=args.seed).to_dict("records")
    gt_smiles = test_df["SMILES"].tolist()
    gt_descs = test_df["description"].tolist()
    print(f"[ChemT5-RTMol] Clean train={len(train_records)}, test={len(gt_smiles)}, device={device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to(device)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    res_dir = os.path.join(args.out_dir, "results")
    ckpt_dir = os.path.join(args.out_dir, "checkpoint_final")
    os.makedirs(res_dir, exist_ok=True)

    # Round 0 Base Evaluation
    evaluate_chemt5(model, tokenizer, gt_smiles, gt_descs, device, "chemt5_round0_base", res_dir)

    cursor = 0
    n_train = len(train_records)

    for r in range(1, args.rounds + 1):
        print(f"\n================ ChemT5-RTMol ROUND {r}/{args.rounds} ================", flush=True)

        # --- Phase 1: Generator GRPO (text -> mol) ---
        print(f">>> [R{r} | Phase 1] Generator GRPO ({args.p1_steps} steps)...", flush=True)
        for step in range(1, args.p1_steps + 1):
            batch = [train_records[(cursor + k) % n_train] for k in range(args.batch_size)]
            cursor = (cursor + args.batch_size) % n_train
            prompts = [T2M_PREFIX + b["description"] for b in batch]
            texts, seqs = batch_generate(
                model, tokenizer, prompts, device,
                batch_size=args.batch_size, max_new_tokens=200,
                do_sample=True, num_return_sequences=args.group_size, temperature=0.9, top_p=0.95,
            )
            exp_prompts, rewards = [], []
            c_val = c_ex = c_morg = 0.0
            for idx, b in enumerate(batch):
                for g in range(args.group_size):
                    k = idx * args.group_size + g
                    exp_prompts.append(prompts[idx])
                    m = compute_generator_metrics(texts[k], b["SMILES"])
                    rewards.append(m["score"])
                    c_val += m["valid"]
                    c_ex += m["exact"]
                    c_morg += m["morgan"]
            stats = grpo_step(model, ref_model, optimizer, tokenizer, exp_prompts, seqs, rewards, args.group_size, device, kl_coef=args.kl_coef)
            if step % 10 == 0 or step == 1:
                tot = len(rewards)
                print(
                    f"[R{r}-P1 step {step}/{args.p1_steps}] reward={stats['reward_mean']:.3f} "
                    f"valid={c_val/tot:.3f} exact={c_ex/tot:.3f} morgan={c_morg/tot:.3f} kl={stats['kl_loss']:.4f}",
                    flush=True,
                )

        evaluate_chemt5(model, tokenizer, gt_smiles, gt_descs, device, f"chemt5_r{r}_phase1", res_dir)

        # --- Phase 2: Joint Round-Trip Captioner + 25% Generator Replay GRPO ---
        frozen_gen = copy.deepcopy(model).eval()
        for p in frozen_gen.parameters():
            p.requires_grad_(False)

        n_replay = max(1, int(round(args.batch_size * args.replay_ratio)))
        n_molcap = args.batch_size - n_replay
        print(f">>> [R{r} | Phase 2] Joint Round-Trip Captioner ({n_molcap}) + Replay ({n_replay}) ({args.p2_steps} steps)...", flush=True)

        for step in range(1, args.p2_steps + 1):
            batch_m = [train_records[(cursor + k) % n_train] for k in range(n_molcap)]
            cursor = (cursor + n_molcap) % n_train
            batch_r = [train_records[(cursor + k) % n_train] for k in range(n_replay)]
            cursor = (cursor + n_replay) % n_train

            m_prompts = [M2T_PREFIX + b["SMILES"] for b in batch_m]
            r_prompts = [T2M_PREFIX + b["description"] for b in batch_r]

            m_texts, m_seqs = batch_generate(
                model, tokenizer, m_prompts, device,
                batch_size=n_molcap, max_new_tokens=200,
                do_sample=True, num_return_sequences=args.group_size, temperature=0.9, top_p=0.95,
            )
            r_texts, r_seqs = batch_generate(
                model, tokenizer, r_prompts, device,
                batch_size=n_replay, max_new_tokens=200,
                do_sample=True, num_return_sequences=args.group_size, temperature=0.9, top_p=0.95,
            )

            # Filter SMILES leakage on captions, then reconstruct via frozen_gen
            clean_idx, clean_caps = [], []
            m_rewards = [0.0] * len(m_texts)
            leaked_cnt = 0
            for idx, b in enumerate(batch_m):
                for g in range(args.group_size):
                    k = idx * args.group_size + g
                    leaked, reason = is_smiles_leaked(m_texts[k], b["SMILES"])
                    if leaked:
                        m_rewards[k] = -2.0 if "smiles" in reason or reason == "rdkit_parsable_token" else -0.5
                        leaked_cnt += 1
                    else:
                        clean_idx.append((k, b["SMILES"]))
                        clean_caps.append(T2M_PREFIX + m_texts[k])

            m_val = m_ex = m_morg = 0.0
            if clean_caps:
                recon_smis, _ = batch_generate(
                    frozen_gen, tokenizer, clean_caps, device,
                    batch_size=128, max_new_tokens=200, do_sample=False,
                )
                for (k, gt_smi), pred_smi in zip(clean_idx, recon_smis):
                    met = compute_generator_metrics(pred_smi, gt_smi)
                    m_rewards[k] = met["score"]
                    m_val += met["valid"]
                    m_ex += met["exact"]
                    m_morg += met["morgan"]

            r_rewards = []
            for idx, b in enumerate(batch_r):
                for g in range(args.group_size):
                    k = idx * args.group_size + g
                    r_rewards.append(compute_generator_metrics(r_texts[k], b["SMILES"])["score"])

            exp_prompts = [p for p in m_prompts for _ in range(args.group_size)] + [p for p in r_prompts for _ in range(args.group_size)]
            all_seqs = m_seqs + r_seqs
            all_rewards = m_rewards + r_rewards

            stats = grpo_step(model, ref_model, optimizer, tokenizer, exp_prompts, all_seqs, all_rewards, args.group_size, device, kl_coef=args.kl_coef)
            if step % 10 == 0 or step == 1:
                nt = max(1, len(m_texts))
                print(
                    f"[R{r}-P2 step {step}/{args.p2_steps}] reward={stats['reward_mean']:.3f} "
                    f"molcap_valid={m_val/nt:.3f} molcap_exact={m_ex/nt:.3f} molcap_morgan={m_morg/nt:.3f} "
                    f"leaked={leaked_cnt}/{nt} kl={stats['kl_loss']:.4f}",
                    flush=True,
                )

        del frozen_gen
        torch.cuda.empty_cache()
        evaluate_chemt5(model, tokenizer, gt_smiles, gt_descs, device, f"chemt5_r{r}_phase2", res_dir)

    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"✅ ChemT5-RTMol training complete! Saved checkpoint to {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
