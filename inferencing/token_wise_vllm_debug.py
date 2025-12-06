#!/usr/bin/env python3
import os
import sys
from dataclasses import dataclass
from typing import List
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# Force v0 engine + plugin registration
os.environ["VLLM_USE_V1"] = "0"
os.environ["VLLM_TORCH_COMPILE"] = "0"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["PYTORCH_JIT_DISABLE"] = "1"
os.environ["VLLM_LOGITS_PROCESSOR"] = "value_plugin:build_logits_processor"

# Logging
os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
os.environ["VLLM_WORKER_ENABLE_DEBUG_LOGGING"] = "1"

# Import plugin config
import value_plugin
from value_plugin import PLUGIN_CFG

@dataclass
class RunCfg:
    actor_path: str
    critic_path: str
    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 32
    lambda_val: float = 0.8
    dtype: str = "bfloat16"
    batch_size: int = 2

def main() -> None:
    cfg = RunCfg(
        actor_path="meta-llama/Llama-3.2-3B-Instruct",
        critic_path="samhitha2601/llama-3.2-3b-gsm8k-ppo-verl-step12",
    )

    print("Loading dataset…")
    ds = load_dataset("gsm8k", "main", split="test[:4]")

    tok = AutoTokenizer.from_pretrained(cfg.actor_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    PLUGIN_CFG.update({
        "critic_path": cfg.critic_path,
        "pad_token_id": tok.pad_token_id,
        "dtype": torch.bfloat16,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "top_k": cfg.top_k,
        "lam": cfg.lambda_val,
        "cand_chunk": 512,
    })

    print("[main] Using plugin path:", os.environ["VLLM_LOGITS_PROCESSOR"])

    llm = LLM(
        model=cfg.actor_path,
        dtype=cfg.dtype,
        trust_remote_code=False,
    )

    sampling = SamplingParams(
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": ex["question"]}],
            tokenize=False, add_generation_prompt=True
        )
        for ex in ds
    ]

    print("Generating…")
    outs = llm.generate(prompts, sampling)
    for out in outs:
        print("\n=== RESULT ===")
        print(out.outputs[0].text)

if __name__ == "__main__":
    main()
