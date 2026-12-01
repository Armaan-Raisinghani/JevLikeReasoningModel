#!/usr/bin/env python3
"""Gate comparison experiment for the Jev selective-reasoning system.

Evaluates five gate strategies against a shared, frozen data split and a
pre-trained LoRA adapter.  All gates are calibrated on the validation set
only; the test set is never touched until final reporting.

Data-split contract (enforced by --force-rebuild / cache):
  - Train : 500 examples × 4 tasks (sentiment, inference, science, general
            knowledge).  Word math is always held-out from training.
  - Val   : 80 % of a per-task pool (from the HF validation/dev split).
  - Test  : 20 % of the same pool  (strict 80/20, deterministic from seed).
            All 5 tasks have a test split including word math.

Gates evaluated
---------------
  max_prob  – escalate when max(P) < τ          (Shreya's current gate)
  margin    – escalate when top1 − top2 < τ
  entropy   – escalate when H(P) > τ
  combo     – escalate when max_prob OR entropy signal triggers (2-D grid)
  learned   – logistic regression on [max_prob, margin, entropy, hidden]

Usage
-----
  # Using an already-trained adapter (most common):
  python gate_comparison.py \\
      --root /scratch/$USER/jev_escalation \\
      --adapter checkpoints/lora_adapter \\
      --base-model Qwen/Qwen3-1.7B

  # Rebuild data splits from scratch (if splits.json does not exist):
  python gate_comparison.py \\
      --root /scratch/$USER/jev_escalation \\
      --adapter checkpoints/lora_adapter \\
      --rebuild-splits

  # Limit examples per task for a quick smoke test:
  python gate_comparison.py \\
      --root /scratch/$USER/jev_escalation \\
      --adapter checkpoints/lora_adapter \\
      --limit-per-task 20

Outputs
-------
  ROOT/metrics/gate_comparison.json   – full per-gate metrics
  ROOT/metrics/gate_comparison.csv    – human-readable summary table
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# ---------------------------------------------------------------------------
# Task / dataset constants  (mirror run_jev_hpc_pipeline.py exactly)
# ---------------------------------------------------------------------------

TASKS = ["sentiment", "inference", "science questions", "general knowledge", "word math"]
TRAIN_TASKS = TASKS[:-1]  # word math never in training

DESCRIPTIONS = {
    "sentiment":        "Classify the sentiment of the review as positive or negative.",
    "inference":        "Determine whether the hypothesis is entailed, contradicted, or neutral given the premise.",
    "science questions":"Answer the grade school science question.",
    "general knowledge":"Answer the multiple-choice exam question.",
    "word math":        "Solve the math word problem.",
}
LETTERS = list("ABCDE")

HF_DATASETS = {
    "sentiment":        ("stanfordnlp/sst2",        None),
    "inference":        ("facebook/anli",            None),
    "science questions":("allenai/ai2_arc",          "ARC-Challenge"),
    "general knowledge":("cais/mmlu",                "all"),
    "word math":        ("deepmind/aqua_rat",        "raw"),
}
HF_SOURCE_SPLITS = {
    "sentiment":        ("train",          "validation", "validation"),
    "inference":        ("train_r1",       "dev_r1",     "test_r1"),
    "science questions":("train",          "validation", "test"),
    "general knowledge":("auxiliary_train","dev",        "test"),
    "word math":        ("train",          "validation", "test"),
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root",           type=Path, required=True)
    p.add_argument("--adapter",        type=Path, default=None,
                   help="LoRA adapter dir (absolute or relative to --root).")
    p.add_argument("--base-model",     default="Qwen/Qwen3-1.7B")
    p.add_argument("--seed",           type=int, default=2026)
    p.add_argument("--train-per-task", type=int, default=500,
                   help="Training examples per task (4 tasks, no word math).")
    p.add_argument("--test-fraction",  type=float, default=0.20,
                   help="Fraction of the val/test pool to hold out as test (default 0.20).")
    p.add_argument("--max-reason-tokens", type=int, default=256)
    p.add_argument("--target-accuracy-gap", type=float, default=0.03,
                   help="Max allowed accuracy drop from reasoning-only when selecting gate threshold.")
    p.add_argument("--warmup",         type=int, default=3,
                   help="Warm-up examples excluded from latency averages.")
    p.add_argument("--limit-per-task", type=int, default=0,
                   help="Debug cap on val+test examples per task (0 = no limit).")
    p.add_argument("--rebuild-splits", action="store_true",
                   help="Re-download and rebuild splits.json from Hugging Face.")
    p.add_argument("--output",         type=Path, default=None,
                   help="Override output directory for results (default ROOT/metrics).")
    p.add_argument("--gates",          nargs="+",
                   default=["max_prob", "margin", "entropy", "combo", "learned"],
                   choices=["max_prob", "margin", "entropy", "combo", "learned"],
                   help="Which gates to evaluate.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def norm_text(v: Any) -> str:
    return str(v).strip()


def letters_to_label(answer: Any, letters: List[str]) -> Optional[int]:
    a = str(answer).strip().upper().replace("(", "").replace(")", "").replace(".", "")
    if a in letters:
        return letters.index(a)
    try:
        return int(a)
    except ValueError:
        return None


def map_hf_row(task: str, row: Dict[str, Any]) -> Tuple[str, List[str], Optional[int]]:
    if task == "sentiment":
        return "Review: " + norm_text(row["sentence"]), ["negative", "positive"], int(row["label"])
    if task == "inference":
        return (
            "Premise: " + norm_text(row["premise"]) + "\nHypothesis: " + norm_text(row["hypothesis"]),
            ["entailment", "neutral", "contradiction"],
            int(row["label"]),
        )
    if task == "science questions":
        ch = row["choices"]
        opts = [norm_text(x) for x in ch["text"]]
        labs = [str(x) for x in ch["label"]]
        return norm_text(row["question"]), opts, labs.index(str(row["answerKey"]))
    if task == "general knowledge":
        return norm_text(row["question"]), [norm_text(x) for x in row["choices"]], int(row["answer"])
    if task == "word math":
        opts = [norm_text(x) for x in row["options"]]
        labs = [x.split(")", 1)[0].strip(" (") for x in opts]
        vals = [x.split(")", 1)[1].strip() if ")" in x else x for x in opts]
        return norm_text(row["question"]), vals, letters_to_label(row["correct"], labs)
    raise KeyError(f"Unknown task: {task}")


def make_record(task: str, row: Dict[str, Any], seed: int) -> Optional[dict]:
    q, opts, label = map_hf_row(task, row)
    if not opts or label is None or label < 0 or label >= len(opts):
        return None
    shuf_seed = int(hashlib.sha256((str(seed) + task + q).encode()).hexdigest()[:8], 16)
    order = list(range(len(opts)))
    random.Random(shuf_seed).shuffle(order)
    new_label = order.index(label)
    opts = [opts[i] for i in order]
    rec_id = hashlib.sha256(
        (task + "\n" + q + "\n" + "\n".join(opts) + "\n" + str(new_label)).encode()
    ).hexdigest()
    return {"id": rec_id, "task": task, "question": q, "options": opts, "label": new_label}


def prompt_for(ex: dict, reasoning: bool = False) -> str:
    body = f"Task: {DESCRIPTIONS[ex['task']]}\nQuestion: {ex['question']}\nOptions:\n"
    body += "".join(f"{LETTERS[i]}. {opt}\n" for i, opt in enumerate(ex["options"]))
    body += "Answer:"
    if reasoning:
        body += "\nReasoning:"
    return body


# ---------------------------------------------------------------------------
# Data split  (80/20 val/test, 500 train, deterministic)
# ---------------------------------------------------------------------------

def build_splits(args: argparse.Namespace) -> Dict[str, Dict[str, List[dict]]]:
    """
    Materialize or load the canonical split file.

    Layout per task
    ---------------
      train : args.train_per_task examples (TRAIN_TASKS only; word math = 0)
      val   : 80 % of the HF val/dev pool
      test  : 20 % of the HF val/dev pool  (strict 80/20, same pool as val)

    The val/test pool for every task comes from the HF validation/dev split
    so that word math also has a test set even though it has no training data.
    """
    split_path = args.root / "data" / "splits_gate.json"
    if split_path.exists() and not args.rebuild_splits:
        print(f"[Data] Loading existing gate splits from {split_path}", flush=True)
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        # Optionally cap for debugging
        if args.limit_per_task > 0:
            out: Dict[str, Dict[str, List[dict]]] = {}
            for task in TASKS:
                rng = random.Random(args.seed + hash(task))
                for split in ("val", "test"):
                    rows = list(raw[task][split])
                    rng.shuffle(rows)
                    raw[task][split] = rows[: args.limit_per_task]
                out[task] = raw[task]
            return out
        return raw

    from datasets import load_dataset  # deferred import

    print("[Data] Building gate splits from Hugging Face datasets...", flush=True)
    ds_cache = str(args.root / "cache" / "datasets")
    raw_ds = {}
    for task, (ds_id, cfg) in HF_DATASETS.items():
        print(f"  Downloading: {task} ({ds_id})...", flush=True)
        raw_ds[task] = load_dataset(ds_id, cfg, cache_dir=ds_cache) if cfg else load_dataset(ds_id, cache_dir=ds_cache)

    data: Dict[str, Dict[str, List[dict]]] = {}

    def take(ds, n: int, local_seed: int) -> list:
        idx = list(range(len(ds)))
        random.Random(local_seed).shuffle(idx)
        return [ds[i] for i in idx[:n]]

    def map_all(task: str, rows: list) -> List[dict]:
        return [r for r in (make_record(task, x, args.seed) for x in rows) if r is not None]

    for task, ds in raw_ds.items():
        tr_split, va_split, te_split = HF_SOURCE_SPLITS[task]

        # ---- Training split (TRAIN_TASKS only) ----
        if task in TRAIN_TASKS:
            train_rows = map_all(task, take(ds[tr_split], args.train_per_task, args.seed))
        else:
            train_rows = []

        # ---- Val/Test pool: always from the HF validation/dev source ----
        # For sentiment the val and test HF splits are both "validation",
        # so we sample a larger pool and partition it.
        if task == "sentiment":
            pool = ds["validation"]
        else:
            pool = ds[va_split]

        # We want enough for a reasonable val+test.  Cap at 2000 to be safe.
        pool_size = min(len(pool), 2000)
        all_indices = list(range(len(pool)))
        random.Random(args.seed + 1).shuffle(all_indices)
        pool_indices = all_indices[:pool_size]

        # Optionally cap further for debugging
        if args.limit_per_task > 0:
            pool_indices = pool_indices[: args.limit_per_task]

        pool_records = map_all(task, [pool[i] for i in pool_indices])

        # 80 / 20 split
        n_test = max(1, int(len(pool_records) * args.test_fraction))
        n_val  = len(pool_records) - n_test

        # Deterministic shuffle before splitting
        random.Random(args.seed + 2 + hash(task)).shuffle(pool_records)
        val_rows  = pool_records[:n_val]
        test_rows = pool_records[n_val:]

        data[task] = {
            "train": train_rows,
            "val":   val_rows,
            "test":  test_rows,
        }
        print(
            f"  {task}: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}",
            flush=True,
        )

    # Leakage guard
    train_ids = {x["id"] for t in TRAIN_TASKS for x in data[t]["train"]}
    val_ids   = {x["id"] for t in TASKS for x in data[t]["val"]}
    test_ids  = {x["id"] for t in TASKS for x in data[t]["test"]}
    assert not (train_ids & val_ids),  "LEAKAGE: train ∩ val is non-empty!"
    assert not (train_ids & test_ids), "LEAKAGE: train ∩ test is non-empty!"
    assert not any(x["task"] == "word math" for t in TRAIN_TASKS for x in data[t]["train"]), \
        "Word math must not appear in training data!"

    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[Data] Splits saved to {split_path}", flush=True)
    return data


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(args: argparse.Namespace):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
             torch.float16  if device == "cuda" else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Model] Loading {args.base_model} on {device} (dtype={dtype})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )

    if args.adapter is not None:
        adapter = args.adapter if args.adapter.is_absolute() else args.root / args.adapter
        if (adapter / "adapter_config.json").exists():
            print(f"[Model] Attaching LoRA adapter from {adapter}...", flush=True)
            model = PeftModel.from_pretrained(model, str(adapter))
        else:
            print(f"[Model] WARNING: adapter_config.json not found at {adapter}. "
                  "Running base model only.", flush=True)

    model.eval()
    if device == "cpu":
        model.to(device)

    # Map answer letters to single token IDs
    letter_ids: Dict[str, int] = {}
    for letter in LETTERS:
        ids = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(ids) != 1:
            ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Answer letter {letter!r} does not map to a single token: {ids}")
        letter_ids[letter] = ids[0]

    return model, tokenizer, letter_ids, device


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def model_device(model) -> torch.device:
    return next(model.parameters()).device


def restricted_probs(logits: torch.Tensor, n_options: int,
                     letter_ids: Dict[str, int]) -> np.ndarray:
    ids = torch.tensor([letter_ids[x] for x in LETTERS[:n_options]], device=logits.device)
    return torch.softmax(logits[ids].float(), dim=-1).detach().cpu().numpy()


class _ForwardCounter:
    def __init__(self): self.n = 0

def _hook(model, counter):
    orig = model.forward
    def counted(*a, **kw):
        counter.n += 1
        return orig(*a, **kw)
    model.forward = counted
    return orig


def run_fast(model, tokenizer, letter_ids, device: str, ex: dict) -> dict:
    """Single forward pass; returns probs, hidden state, timing."""
    counter = _ForwardCounter()
    orig = _hook(model, counter)
    try:
        sync_cuda()
        t0 = time.perf_counter()
        prompt = prompt_for(ex, reasoning=False)
        inp = tokenizer(prompt, return_tensors="pt").to(model_device(model))
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True, use_cache=True)
        probs = restricted_probs(out.logits[0, -1], len(ex["options"]), letter_ids)
        hidden = out.hidden_states[-1][0, -1].float().cpu().numpy()
        sync_cuda()
        return {
            "probs":          probs.tolist(),
            "hidden":         hidden,          # numpy array – not serialized directly
            "generated_tokens": 0,
            "forward_calls":  counter.n,
            "seconds":        time.perf_counter() - t0,
            "escalated":      False,
        }
    finally:
        model.forward = orig


def run_reasoning_tail(model, tokenizer, letter_ids, device: str, ex: dict,
                       max_reason_tokens: int) -> dict:
    """Reasoning continuation after a fast pass has already run."""
    counter = _ForwardCounter()
    orig = _hook(model, counter)
    try:
        sync_cuda()
        t0 = time.perf_counter()
        r_prompt = prompt_for(ex, reasoning=True)
        r_inp = tokenizer(r_prompt, return_tensors="pt").to(model_device(model))
        with torch.no_grad():
            gen = model.generate(
                **r_inp,
                max_new_tokens=max_reason_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        n_gen = int(gen.shape[1] - r_inp["input_ids"].shape[1])
        scratch = tokenizer.decode(gen[0, r_inp["input_ids"].shape[1]:], skip_special_tokens=True)
        final_inp = tokenizer(
            r_prompt + scratch + "\nFinal answer:", return_tensors="pt"
        ).to(model_device(model))
        with torch.no_grad():
            final_out = model(**final_inp, output_hidden_states=False)
        probs = restricted_probs(final_out.logits[0, -1], len(ex["options"]), letter_ids)
        sync_cuda()
        return {
            "probs":          probs.tolist(),
            "generated_tokens": n_gen,
            "forward_calls":  counter.n,
            "seconds":        time.perf_counter() - t0,
            "escalated":      True,
        }
    finally:
        model.forward = orig


# ---------------------------------------------------------------------------
# Gate signal functions
# (all computed from fast_probs; no extra model calls)
# ---------------------------------------------------------------------------

def gate_max_prob(probs: np.ndarray) -> float:
    """Confidence signal: higher = more confident (escalate when below τ)."""
    return float(np.max(probs))


def gate_margin(probs: np.ndarray) -> float:
    """Top-1 minus top-2 probability (escalate when below τ)."""
    s = np.sort(probs)[::-1]
    return float(s[0] - s[1]) if len(s) >= 2 else float(s[0])


def gate_entropy(probs: np.ndarray) -> float:
    """Shannon entropy in nats (escalate when above τ)."""
    p = np.maximum(probs, 1e-12)
    return float(-np.sum(p * np.log(p)))


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def accuracy(row: dict) -> float:
    return float(int(np.argmax(row["probs"]) == row["label"]))


def summarize(rows: List[dict]) -> Dict[str, float]:
    accs  = [accuracy(r) for r in rows]
    nlls  = [-math.log(max(r["probs"][r["label"]], 1e-12)) for r in rows]
    brier_vals = []
    for r in rows:
        tgt = np.zeros(len(r["probs"])); tgt[r["label"]] = 1.0
        brier_vals.append(float(np.sum((np.asarray(r["probs"]) - tgt) ** 2)))
    conf = np.array([max(r["probs"]) for r in rows])
    ok   = np.array([int(np.argmax(r["probs"]) == r["label"]) for r in rows])
    ece  = 0.0
    for lo in np.linspace(0.0, 1.0, 11)[:-1]:
        hi = lo + 0.1
        mask = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(ok[mask].mean()) - float(conf[mask].mean()))
    secs  = [r["seconds"] for r in rows]
    toks  = [r["generated_tokens"] for r in rows]
    fwds  = [r["forward_calls"] for r in rows]
    escs  = [r.get("escalated", False) for r in rows]
    return {
        "n":                    len(rows),
        "accuracy":             float(np.mean(accs)),
        "ece":                  ece,
        "nll":                  float(np.mean(nlls)),
        "brier":                float(np.mean(brier_vals)),
        "avg_tokens":           float(np.mean(toks)),
        "avg_seconds":          float(np.mean(secs)),
        "p50_seconds":          float(np.percentile(secs, 50)),
        "p95_seconds":          float(np.percentile(secs, 95)),
        "avg_forward_calls":    float(np.mean(fwds)),
        "escalation_rate":      float(np.mean(escs)),
        "reasoning_call_reduction": 1.0 - float(np.mean(escs)),
    }


# ---------------------------------------------------------------------------
# Gate calibration helpers
# ---------------------------------------------------------------------------

def _apply_scalar_gate(val_fast, val_reason, signal_fn, low_escalates: bool,
                       gap: float, n_thresholds: int = 101):
    """
    Sweep a single scalar gate over val data and return the best threshold.

    low_escalates=True  → escalate when signal < τ  (max_prob, margin)
    low_escalates=False → escalate when signal > τ  (entropy)
    """
    reason_acc = float(np.mean([accuracy(r) for r in val_reason]))
    best = None
    for τ in np.linspace(0.0, 1.0, n_thresholds):
        gated, n_esc = [], 0
        for f, r in zip(val_fast, val_reason):
            sig = signal_fn(np.array(f["probs"]))
            escalate = (sig < τ) if low_escalates else (sig > τ)
            gated.append(r if escalate else f)
            n_esc += int(escalate)
        acc  = float(np.mean([accuracy(x) for x in gated]))
        rate = n_esc / len(gated)
        if acc >= reason_acc - gap:
            if best is None or rate < best["val_escalation_rate"] or \
               (rate == best["val_escalation_rate"] and acc > best["val_gated_acc"]):
                best = {"threshold": float(τ), "val_reasoning_acc": reason_acc,
                        "val_gated_acc": acc, "val_escalation_rate": rate}
    if best is None:
        # relax accuracy constraint and pick minimum escalation
        best = {"threshold": 0.5, "val_reasoning_acc": reason_acc,
                "val_gated_acc": 0.0, "val_escalation_rate": 1.0}
    return best


def _apply_combo_gate(val_fast, val_reason, gap: float, n_grid: int = 21):
    """
    2-D grid search over (τ_max_prob, τ_entropy):
      escalate if max_prob < τ_mp  OR  entropy > τ_H
    """
    reason_acc = float(np.mean([accuracy(r) for r in val_reason]))
    best = None
    for τ_mp in np.linspace(0.0, 1.0, n_grid):
        for τ_H in np.linspace(0.0, math.log(5) + 0.1, n_grid):  # log(5) ≈ max entropy for 5 opts
            gated, n_esc = [], 0
            for f, r in zip(val_fast, val_reason):
                p = np.array(f["probs"])
                escalate = (gate_max_prob(p) < τ_mp) or (gate_entropy(p) > τ_H)
                gated.append(r if escalate else f)
                n_esc += int(escalate)
            acc  = float(np.mean([accuracy(x) for x in gated]))
            rate = n_esc / len(gated)
            if acc >= reason_acc - gap:
                if best is None or rate < best["val_escalation_rate"] or \
                   (rate == best["val_escalation_rate"] and acc > best["val_gated_acc"]):
                    best = {
                        "tau_max_prob":   float(τ_mp),
                        "tau_entropy":    float(τ_H),
                        "val_reasoning_acc":  reason_acc,
                        "val_gated_acc":  acc,
                        "val_escalation_rate": rate,
                    }
    if best is None:
        best = {"tau_max_prob": 0.5, "tau_entropy": 1.0, "val_reasoning_acc": reason_acc,
                "val_gated_acc": 0.0, "val_escalation_rate": 1.0}
    return best


def _train_learned_gate(val_fast: List[dict], val_reason: List[dict]) -> Any:
    """
    Fit a logistic regression to predict 'rescue' events on validation data.

    A rescue is: fast was wrong  AND  reasoning was correct.
    Features: [max_prob, margin, entropy, hidden_norm, top2_ratio]
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        raise ImportError("scikit-learn is required for the learned gate. "
                          "Install it with: pip install scikit-learn")

    X, y = [], []
    for f, r in zip(val_fast, val_reason):
        p = np.array(f["probs"])
        s = np.sort(p)[::-1]
        hidden = np.array(f.get("hidden", np.zeros(1)))
        feats = [
            gate_max_prob(p),
            gate_margin(p),
            gate_entropy(p),
            float(np.linalg.norm(hidden)),
            float(s[0] / (s[1] + 1e-12)) if len(s) >= 2 else 1.0,
        ]
        fast_correct   = int(np.argmax(f["probs"]) == f["label"])
        reason_correct = int(np.argmax(r["probs"]) == r["label"])
        rescue = int((not fast_correct) and reason_correct)
        X.append(feats)
        y.append(rescue)

    X = np.array(X)
    y = np.array(y)

    # Guard: if only one class, the gate is uninformative
    if len(np.unique(y)) < 2:
        print("  [LearnedGate] Only one class in rescue labels — gate will be trivial.", flush=True)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")),
    ])
    clf.fit(X, y)

    pos = list(clf.named_steps["lr"].classes_).index(1) if 1 in clf.named_steps["lr"].classes_ else 0

    def gate_fn(fast_row: dict) -> float:
        """Return probability of rescue (higher → escalate)."""
        p = np.array(fast_row["probs"])
        s = np.sort(p)[::-1]
        hidden = np.array(fast_row.get("hidden", np.zeros(1)))
        feats = [
            gate_max_prob(p),
            gate_margin(p),
            gate_entropy(p),
            float(np.linalg.norm(hidden)),
            float(s[0] / (s[1] + 1e-12)) if len(s) >= 2 else 1.0,
        ]
        proba = clf.predict_proba([feats])[0]
        return float(proba[pos])

    return gate_fn, clf


def _calibrate_learned_gate_threshold(val_fast, val_reason, gate_fn, gap: float,
                                       n_thresholds: int = 101):
    """Sweep over the learned gate's rescue-probability output."""
    reason_acc = float(np.mean([accuracy(r) for r in val_reason]))
    best = None
    for τ in np.linspace(0.0, 1.0, n_thresholds):
        gated, n_esc = [], 0
        for f, r in zip(val_fast, val_reason):
            escalate = gate_fn(f) >= τ
            gated.append(r if escalate else f)
            n_esc += int(escalate)
        acc  = float(np.mean([accuracy(x) for x in gated]))
        rate = n_esc / len(gated)
        if acc >= reason_acc - gap:
            if best is None or rate < best["val_escalation_rate"] or \
               (rate == best["val_escalation_rate"] and acc > best["val_gated_acc"]):
                best = {"threshold": float(τ), "val_reasoning_acc": reason_acc,
                        "val_gated_acc": acc, "val_escalation_rate": rate}
    if best is None:
        best = {"threshold": 0.5, "val_reasoning_acc": reason_acc,
                "val_gated_acc": 0.0, "val_escalation_rate": 1.0}
    return best


# ---------------------------------------------------------------------------
# Apply gate to test set (online: fast → escalate if gate fires)
# ---------------------------------------------------------------------------

def apply_gate_to_test(
    test_fast: List[dict],
    test_reason_tail_fn,   # callable(ex) -> dict
    gate_decide_fn,        # callable(fast_row) -> bool (True = escalate)
    warmup: int,
) -> List[dict]:
    """
    Stream test examples through the gate.  reasoning_tail_fn is called only
    for escalated examples so timing is realistic.
    """
    rows = []
    for i, f in enumerate(test_fast):
        if gate_decide_fn(f):
            tail = test_reason_tail_fn(i)
            result = {
                "id":               f["id"],
                "task":             f["task"],
                "label":            f["label"],
                "probs":            tail["probs"],
                "generated_tokens": tail["generated_tokens"],
                "forward_calls":    f["forward_calls"] + tail["forward_calls"],
                "seconds":          f["seconds"] + tail["seconds"],
                "escalated":        True,
            }
        else:
            result = {**f, "escalated": False}
        if i >= warmup:
            rows.append(result)
    return rows


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(args: argparse.Namespace) -> None:
    # ── 1. Data ───────────────────────────────────────────────────────────
    data = build_splits(args)
    val_examples  = [ex for t in TASKS for ex in data[t]["val"]]
    test_examples = [ex for t in TASKS for ex in data[t]["test"]]
    print(f"[Eval] val={len(val_examples)}, test={len(test_examples)}", flush=True)

    # ── 2. Model ──────────────────────────────────────────────────────────
    model, tokenizer, letter_ids, device = load_model(args)

    # ── 3. Fast + reasoning passes (cached) ───────────────────────────────
    cache_dir = args.root / "cache" / "gate_eval"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load(name: str, examples: List[dict], run_fn) -> List[dict]:
        path = cache_dir / f"{name}.json"
        if path.exists():
            print(f"[Cache] Loaded {name} from {path}", flush=True)
            rows = json.loads(path.read_text(encoding="utf-8"))
            # Restore hidden states as numpy arrays where present
            for r in rows:
                if "hidden" in r and isinstance(r["hidden"], list):
                    r["hidden"] = np.array(r["hidden"], dtype=np.float32)
            return rows
        print(f"[Eval] Running {name} ({len(examples)} examples)...", flush=True)
        rows = []
        for i, ex in enumerate(examples):
            row = run_fn(ex)
            row = {"id": ex["id"], "task": ex["task"], "label": ex["label"], **row}
            rows.append(row)
            if (i + 1) % 25 == 0 or i + 1 == len(examples):
                print(f"  {name}: {i + 1}/{len(examples)}", flush=True)
        # Serialize: convert numpy arrays to lists for JSON
        serial = []
        for r in rows:
            sr = dict(r)
            if "hidden" in sr and isinstance(sr["hidden"], np.ndarray):
                sr["hidden"] = sr["hidden"].tolist()
            serial.append(sr)
        path.write_text(json.dumps(serial, indent=2), encoding="utf-8")
        # Restore numpy for in-memory use
        for r in rows:
            if "hidden" in r and isinstance(r["hidden"], list):
                r["hidden"] = np.array(r["hidden"], dtype=np.float32)
        return rows

    val_fast   = _run_or_load("val_fast",   val_examples,
                              lambda ex: run_fast(model, tokenizer, letter_ids, device, ex))
    val_reason = _run_or_load("val_reason", val_examples,
                              lambda ex: _run_reasoning_full(model, tokenizer, letter_ids, device, ex, args.max_reason_tokens))
    test_fast  = _run_or_load("test_fast",  test_examples,
                              lambda ex: run_fast(model, tokenizer, letter_ids, device, ex))

    # Pre-cache the test reasoning tails (only run when escalated, but we
    # cache them all to allow deterministic replay of different gates without
    # re-running the model for every gate).
    test_reason_tails = _run_or_load(
        "test_reason_tails", test_examples,
        lambda ex: run_reasoning_tail(model, tokenizer, letter_ids, device, ex, args.max_reason_tokens),
    )

    # Reference: always-reason baseline (from tails + fast timing overhead)
    test_reason_rows = []
    for f, t in zip(test_fast, test_reason_tails):
        test_reason_rows.append({
            "id": f["id"], "task": f["task"], "label": f["label"],
            "probs": t["probs"],
            "generated_tokens": t["generated_tokens"],
            # Reasoning mode in the pipeline is fast_pass + reasoning_tail
            "forward_calls": f["forward_calls"] + t["forward_calls"],
            "seconds": f["seconds"] + t["seconds"],
            "escalated": True,
        })

    # ── 4. Calibrate gates on val, evaluate on test ────────────────────────
    print("\n[Gates] Calibrating and evaluating gates...", flush=True)
    all_results: Dict[str, Any] = {}

    def test_tail_fn(i: int) -> dict:
        return test_reason_tails[i]

    # 4a. max_prob gate
    if "max_prob" in args.gates:
        print("\n── Gate: max_prob ──", flush=True)
        cal = _apply_scalar_gate(
            val_fast, val_reason, gate_max_prob, low_escalates=True, gap=args.target_accuracy_gap
        )
        τ = cal["threshold"]
        print(f"   τ = {τ:.3f}  val_esc={cal['val_escalation_rate']:.2%}", flush=True)
        gated = apply_gate_to_test(
            test_fast, test_tail_fn,
            gate_decide_fn=lambda f: gate_max_prob(np.array(f["probs"])) < τ,
            warmup=args.warmup,
        )
        all_results["max_prob"] = {
            "calibration": cal,
            "test": summarize(gated),
            "per_task": _per_task(gated),
        }

    # 4b. margin gate
    if "margin" in args.gates:
        print("\n── Gate: margin ──", flush=True)
        cal = _apply_scalar_gate(
            val_fast, val_reason, gate_margin, low_escalates=True, gap=args.target_accuracy_gap
        )
        τ = cal["threshold"]
        print(f"   τ = {τ:.3f}  val_esc={cal['val_escalation_rate']:.2%}", flush=True)
        gated = apply_gate_to_test(
            test_fast, test_tail_fn,
            gate_decide_fn=lambda f: gate_margin(np.array(f["probs"])) < τ,
            warmup=args.warmup,
        )
        all_results["margin"] = {
            "calibration": cal,
            "test": summarize(gated),
            "per_task": _per_task(gated),
        }

    # 4c. entropy gate
    if "entropy" in args.gates:
        print("\n── Gate: entropy ──", flush=True)
        cal = _apply_scalar_gate(
            val_fast, val_reason, gate_entropy, low_escalates=False, gap=args.target_accuracy_gap
        )
        τ = cal["threshold"]
        print(f"   τ = {τ:.3f}  val_esc={cal['val_escalation_rate']:.2%}", flush=True)
        gated = apply_gate_to_test(
            test_fast, test_tail_fn,
            gate_decide_fn=lambda f: gate_entropy(np.array(f["probs"])) > τ,
            warmup=args.warmup,
        )
        all_results["entropy"] = {
            "calibration": cal,
            "test": summarize(gated),
            "per_task": _per_task(gated),
        }

    # 4d. combo gate  (max_prob OR entropy)
    if "combo" in args.gates:
        print("\n── Gate: combo (max_prob ∨ entropy) ──", flush=True)
        cal = _apply_combo_gate(val_fast, val_reason, gap=args.target_accuracy_gap)
        τ_mp = cal["tau_max_prob"]
        τ_H  = cal["tau_entropy"]
        print(f"   τ_mp={τ_mp:.3f}, τ_H={τ_H:.3f}  val_esc={cal['val_escalation_rate']:.2%}", flush=True)
        gated = apply_gate_to_test(
            test_fast, test_tail_fn,
            gate_decide_fn=lambda f: (
                gate_max_prob(np.array(f["probs"])) < τ_mp or
                gate_entropy(np.array(f["probs"]))  > τ_H
            ),
            warmup=args.warmup,
        )
        all_results["combo"] = {
            "calibration": cal,
            "test": summarize(gated),
            "per_task": _per_task(gated),
        }

    # 4e. learned gate
    if "learned" in args.gates:
        print("\n── Gate: learned (logistic regression) ──", flush=True)
        gate_fn, _clf = _train_learned_gate(val_fast, val_reason)
        cal = _calibrate_learned_gate_threshold(
            val_fast, val_reason, gate_fn, gap=args.target_accuracy_gap
        )
        τ = cal["threshold"]
        print(f"   τ = {τ:.3f}  val_esc={cal['val_escalation_rate']:.2%}", flush=True)
        gated = apply_gate_to_test(
            test_fast, test_tail_fn,
            gate_decide_fn=lambda f: gate_fn(f) >= τ,
            warmup=args.warmup,
        )
        all_results["learned"] = {
            "calibration": cal,
            "test": summarize(gated),
            "per_task": _per_task(gated),
        }

    # ── 5. Baselines ──────────────────────────────────────────────────────
    all_results["_baselines"] = {
        "fast_only":    summarize(test_fast[args.warmup:]),
        "always_reason": summarize(test_reason_rows[args.warmup:]),
    }

    # ── 6. Output ──────────────────────────────────────────────────────────
    out_dir = args.output or args.root / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "gate_comparison.json"
    json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[Results] JSON saved to {json_path}", flush=True)

    # Pretty CSV summary
    _print_and_save_summary(all_results, out_dir)


# ---------------------------------------------------------------------------
# Helpers used inside run_evaluation
# ---------------------------------------------------------------------------

def _run_reasoning_full(model, tokenizer, letter_ids, device: str, ex: dict,
                         max_reason_tokens: int) -> dict:
    """Fast pass + reasoning tail — used for val_reason cache."""
    fast = run_fast(model, tokenizer, letter_ids, device, ex)
    tail = run_reasoning_tail(model, tokenizer, letter_ids, device, ex, max_reason_tokens)
    return {
        "probs":          tail["probs"],
        "hidden":         fast["hidden"],   # keep fast hidden for gate features
        "generated_tokens": tail["generated_tokens"],
        "forward_calls":  fast["forward_calls"] + tail["forward_calls"],
        "seconds":        fast["seconds"] + tail["seconds"],
        "escalated":      True,
    }


def _per_task(rows: List[dict]) -> List[dict]:
    out = []
    for task in TASKS + ["overall"]:
        sub = [r for r in rows if task == "overall" or r["task"] == task]
        if not sub:
            continue
        m = summarize(sub)
        out.append({"task": task, **m})
    return out


def _print_and_save_summary(results: Dict[str, Any], out_dir: Path) -> None:
    import csv

    baselines = results.get("_baselines", {})
    fast_acc  = baselines.get("fast_only", {}).get("accuracy", float("nan"))
    fast_lat  = baselines.get("fast_only", {}).get("avg_seconds", float("nan"))
    rea_acc   = baselines.get("always_reason", {}).get("accuracy", float("nan"))
    rea_lat   = baselines.get("always_reason", {}).get("avg_seconds", float("nan"))

    header = ["gate", "accuracy", "accuracy_vs_fast", "accuracy_vs_reason",
              "avg_latency_s", "speedup_vs_reason",
              "escalation_rate", "avg_tokens",
              "val_esc_rate", "ece", "nll", "brier"]

    rows = []
    for gate_name, gate_data in results.items():
        if gate_name.startswith("_"):
            continue
        t = gate_data["test"]
        cal = gate_data["calibration"]
        rows.append({
            "gate":                  gate_name,
            "accuracy":              f"{t['accuracy']:.4f}",
            "accuracy_vs_fast":      f"{t['accuracy'] - fast_acc:+.4f}",
            "accuracy_vs_reason":    f"{t['accuracy'] - rea_acc:+.4f}",
            "avg_latency_s":         f"{t['avg_seconds']:.4f}",
            "speedup_vs_reason":     f"{rea_lat / t['avg_seconds']:.2f}x" if t["avg_seconds"] > 0 else "—",
            "escalation_rate":       f"{t['escalation_rate']:.4f}",
            "avg_tokens":            f"{t['avg_tokens']:.1f}",
            "val_esc_rate":          f"{cal.get('val_escalation_rate', float('nan')):.4f}",
            "ece":                   f"{t['ece']:.4f}",
            "nll":                   f"{t['nll']:.4f}",
            "brier":                 f"{t['brier']:.4f}",
        })

    # Print
    print("\n" + "=" * 100)
    print("GATE COMPARISON SUMMARY")
    print(f"  Baselines — fast_only: acc={fast_acc:.4f}, lat={fast_lat:.3f}s  |  "
          f"always_reason: acc={rea_acc:.4f}, lat={rea_lat:.3f}s")
    print("=" * 100)
    col_w = [max(len(h), max(len(r[h]) for r in rows)) for h in header]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_w)
    print(fmt.format(*header))
    print("  ".join("-" * w for w in col_w))
    for r in rows:
        print(fmt.format(*[r[h] for h in header]))
    print("=" * 100)

    csv_path = out_dir / "gate_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Results] CSV saved to {csv_path}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 80)
    print("JEV GATE COMPARISON EXPERIMENT")
    print(f"  Root:         {args.root}")
    print(f"  Base model:   {args.base_model}")
    print(f"  Adapter:      {args.adapter}")
    print(f"  Gates:        {args.gates}")
    print(f"  Train/task:   {args.train_per_task}  (4 tasks, no word math)")
    print(f"  Test fraction:{args.test_fraction:.0%} of val/test pool")
    print(f"  Accuracy gap: {args.target_accuracy_gap:.2%}")
    device_str = (f"CUDA ({torch.cuda.get_device_name(0)})"
                  if torch.cuda.is_available() else "CPU")
    print(f"  Device:       {device_str}")
    print("=" * 80 + "\n", flush=True)

    run_evaluation(args)
    print("\n[Done]", flush=True)


if __name__ == "__main__":
    main()
