#!/usr/bin/env python3
"""
Value-shaped decoding with vLLM (token-wise, no baseline/advantage).
- Disables torch.compile to avoid TorchDynamo graph-breaks.
- Registers an inline logits processor that adds λ * V(prefix+token) to actor logits for top-k.
- Optional debug prints: export VAS_DEBUG=1
"""

from __future__ import annotations
import argparse, json, os, sys
from dataclasses import dataclass
from typing import List, Tuple, Any, Optional

# ---------------------------------------------------------------------
# Disable compile/tracing BEFORE importing torch/vllm
# ---------------------------------------------------------------------
os.environ.setdefault("VLLM_TORCH_COMPILE", "0")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

# (optional) show worker-side prints
os.environ.setdefault("VLLM_WORKER_ENABLE_DEBUG_LOGGING", "1")
os.environ.setdefault("VLLM_WORKER_LOG_LEVEL", "INFO")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")

import torch._dynamo
torch._dynamo.config.suppress_errors = True

# ---------------------------------------------------------------------
# Normal imports after disabling compile
# ---------------------------------------------------------------------
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification
from vllm import LLM, SamplingParams


# ---------------------------------------------------------------------
# Shared plugin cfg (filled in main before LLM init)
# ---------------------------------------------------------------------
PLUGIN_CFG = {
    "critic_path": None,
    "pad_token_id": None,
    "dtype": torch.bfloat16,
    "device": "cuda",
    "top_k": 64,
    "lam": 0.8,
    "cand_chunk": 2048,
}


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
@dataclass
class RunCfg:
    actor_path: str
    critic_path: str
    max_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 64
    lambda_val: float = 0.8
    dtype: str = "bfloat16"
    critic_dtype: str = "bfloat16"
    critic_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 32
    cand_chunk: int = 2048
    out_json: str = "gsm8k_results_vllm.json"
    add_generation_prompt: bool = True

def parse_args() -> RunCfg:
    p = argparse.ArgumentParser()
    p.add_argument("--actor_path", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--critic_path", type=str, default="samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12")
    p.add_argument("--max_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_k", type=int, default=64)
    p.add_argument("--lambda_val", type=float, default=0.8)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--critic_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--critic_device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--cand_chunk", type=int, default=2048)
    p.add_argument("--out_json", type=str, default="gsm8k_results_vllm.json")
    p.add_argument("--no_add_generation_prompt", action="store_true")
    a = p.parse_args()
    return RunCfg(
        actor_path=a.actor_path,
        critic_path=a.critic_path,
        max_tokens=a.max_tokens,
        temperature=a.temperature,
        top_k=a.top_k,
        lambda_val=a.lambda_val,
        dtype=a.dtype,
        critic_dtype=a.critic_dtype,
        critic_device=a.critic_device,
        batch_size=a.batch_size,
        cand_chunk=a.cand_chunk,
        out_json=a.out_json,
        add_generation_prompt=not a.no_add_generation_prompt,
    )


# ---------------------------------------------------------------------
# Value scorer (prefix → value; prefix+[token] → value)
# ---------------------------------------------------------------------
class ValueScorer:
    def __init__(self, critic_path: str, pad_token_id: int, dtype: torch.dtype,
                 device: str, cand_chunk: int = 2048):
        self.device = torch.device(device)
        self.cand_chunk = cand_chunk
        cfg = AutoConfig.from_pretrained(critic_path)
        cfg.num_labels = 1
        cfg.problem_type = "regression"
        cfg.pad_token_id = pad_token_id
        self.model = AutoModelForSequenceClassification.from_pretrained(
            critic_path, config=cfg, torch_dtype=dtype, low_cpu_mem_usage=True
        ).eval().to(self.device)

    @torch.inference_mode()
    def score_prefixes_and_candidates(
        self, prefixes: List[List[int]], cand_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return values for each prefix + [candidate] (B,K)."""
        if cand_ids.numel() == 0:
            return torch.empty_like(cand_ids, dtype=self.model.dtype, device=self.device)

        B, K = cand_ids.shape
        seqs: List[List[int]] = []
        for b in range(B):
            pref = prefixes[b]
            seqs += [pref + [int(cand_ids[b, k].item())] for k in range(K)]
        vals_flat = self._forward_sequences(seqs)
        return vals_flat.view(B, K)

    def _forward_sequences(self, seqs: List[List[int]]) -> torch.Tensor:
        pad = self.model.config.pad_token_id
        N = len(seqs)
        out_vals = torch.empty(N, dtype=self.model.dtype, device=self.device)
        bs = self.cand_chunk
        for s in range(0, N, bs):
            e = min(s + bs, N)
            chunk = seqs[s:e]
            L = max(len(x) for x in chunk)
            input_ids = torch.full((len(chunk), L), pad, dtype=torch.long, device=self.device)
            attn = torch.zeros_like(input_ids)
            for i, x in enumerate(chunk):
                Lx = len(x)
                input_ids[i, :Lx] = torch.tensor(x, dtype=torch.long, device=self.device)
                attn[i, :Lx] = 1
            out = self.model(input_ids=input_ids, attention_mask=attn, return_dict=True)
            vals = out.logits.squeeze(-1)
            out_vals[s:e] = vals
        return out_vals


# ---------------------------------------------------------------------
# Logits processor: value-only shaping (logits += λ * V(prefix+token) on top-k)
# ---------------------------------------------------------------------
class ValueLogitsProcessor:
    def __init__(self, scorer: ValueScorer, top_k: int, lam: float):
        self.scorer = scorer
        self.top_k = top_k
        self.lam = lam
        print(f"[ValueLogitsProcessor] init: top_k={top_k}, lambda={lam}")

    def __call__(self, logits: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        print("[ValueLogitsProcessor] __call__ fired")
        B, V = logits.shape
        if B == 0:
            return logits

        prefixes = self._extract_prefixes(B, **kwargs)
        if prefixes is None:
            print("[ValueLogitsProcessor] WARNING: request_states missing; returning logits unchanged")
            return logits

        actor_before = logits.clone()
        k = min(self.top_k, V)
        _, topk_ids = torch.topk(actor_before, k=k, dim=-1)

        cand_vals = self.scorer.score_prefixes_and_candidates(prefixes, topk_ids)
        logits.scatter_add_(1, topk_ids, self.lam * cand_vals)

        if os.environ.get("VAS_DEBUG", "0") == "1":
            b = 0
            print("\n========== VAS DEBUG (value-only) ==========")
            print("prefix token ids:", prefixes[b])
            print("top-k ids:", topk_ids[b].tolist())

            print("\nactor logits BEFORE (top-k):")
            for i, tid in enumerate(topk_ids[b].tolist()):
                print(f"  {i:02d} | id={tid} | logit={actor_before[b, tid].item():.4f}")

            print("\ncritic values V(prefix+token):")
            for i, tid in enumerate(topk_ids[b].tolist()):
                print(f"  {i:02d} | id={tid} | V={cand_vals[b, i].item():.4f}")

            print("\nλ * V contributions:")
            for i, tid in enumerate(topk_ids[b].tolist()):
                contrib = self.lam * cand_vals[b, i].item()
                print(f"  {i:02d} | id={tid} | lam*V={contrib:.4f}")

            print("\nfinal logits AFTER (top-k):")
            for i, tid in enumerate(topk_ids[b].tolist()):
                print(f"  {i:02d} | id={tid} | logit={logits[b, tid].item():.4f}")

            chosen = torch.argmax(logits[b]).item()
            print(f"\nchosen next id: {chosen}")
            print("============================================\n")

        return logits

    @staticmethod
    def _extract_prefixes(B: int, **kwargs: Any) -> Optional[List[List[int]]]:
        rs = kwargs.get("request_states", None)
        if rs and len(rs) == B:
            out = []
            for s in rs:
                p = list(getattr(s, "prompt_token_ids", []) or [])
                g = list(getattr(s, "output_token_ids", []) or [])
                out.append(p + g)
            return out
        return None


# ---------------------------------------------------------------------
# vLLM plugin entrypoint
# ---------------------------------------------------------------------
def build_logits_processor() -> ValueLogitsProcessor:
    print("build_logits_processor called by vLLM.")
    print(f"   critic={PLUGIN_CFG['critic_path']} device={PLUGIN_CFG['device']} dtype={PLUGIN_CFG['dtype']}")
    scorer = ValueScorer(
        critic_path=PLUGIN_CFG["critic_path"],
        pad_token_id=PLUGIN_CFG["pad_token_id"],
        dtype=PLUGIN_CFG["dtype"],
        device=PLUGIN_CFG["device"],
        cand_chunk=PLUGIN_CFG["cand_chunk"],
    )
    print("ValueScorer constructed.")
    return ValueLogitsProcessor(scorer, top_k=PLUGIN_CFG["top_k"], lam=PLUGIN_CFG["lam"])


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    cfg = parse_args()

    print("Loading GSM8K test split…")
    ds = load_dataset("gsm8k", "main", split="test")
    questions = [ex["question"] for ex in ds]
    answers = [ex["answer"] for ex in ds]

    tok = AutoTokenizer.from_pretrained(cfg.actor_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    PLUGIN_CFG.update({
        "critic_path": cfg.critic_path,
        "pad_token_id": pad_id,
        "dtype": {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg.critic_dtype],
        "device": cfg.critic_device,
        "top_k": cfg.top_k,
        "lam": cfg.lambda_val,
        "cand_chunk": cfg.cand_chunk,
    })

    # Expose inline module for vLLM to import
    SYN_NAME = "inferencing._value_plugin_inline"
    sys.modules[SYN_NAME] = sys.modules[__name__]
    os.environ["VLLM_LOGITS_PROCESSOR"] = f"{SYN_NAME}:build_logits_processor"
    print(f"[main] Registered plugin as {os.environ['VLLM_LOGITS_PROCESSOR']}")
    print(f"[main] PLUGIN_CFG: {PLUGIN_CFG}")

    print("Initializing vLLM (compile disabled)…")
    llm = LLM(model=cfg.actor_path, dtype=cfg.dtype, trust_remote_code=False, worker_use_ray=False)

    sampling = SamplingParams(
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )

    def to_prompt(q: str) -> str:
        if not cfg.add_generation_prompt:
            return q
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return q

    print("Generating…")
    results = []
    N = len(questions)
    for start in range(0, N, cfg.batch_size):
        end = min(start + cfg.batch_size, N)
        prompts = [to_prompt(q) for q in questions[start:end]]
        outputs = llm.generate(prompts, sampling)
        for i, out in enumerate(outputs):
            gen = out.outputs[0].text if out.outputs else ""
            results.append({
                "question": questions[start + i],
                "ground_truth_answer": answers[start + i],
                "generated_answer": gen,
            })
        with open(cfg.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Processed {end}/{N}")

    print(f"Done. Saved to {cfg.out_json}")


if __name__ == "__main__":
    main()
