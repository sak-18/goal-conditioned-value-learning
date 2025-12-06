#!/usr/bin/env python3
import torch
from transformers import AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead  # TRL handles value head weights

repo = "sak-18/qwen-ppo-test"
actor_subfolder = "actor/huggingface"
critic_subfolder = "critic/huggingface"
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------
# 1️⃣ Load actor (policy)
# ---------------------------------------------------------------------
print(f"Loading actor from {repo}/{actor_subfolder} ...")
tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=actor_subfolder, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

from transformers import AutoModelForCausalLM
actor = AutoModelForCausalLM.from_pretrained(
    repo,
    subfolder=actor_subfolder,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
).eval()

# ---------------------------------------------------------------------
# 2️⃣ Load critic (value model)
# ---------------------------------------------------------------------
print(f"Loading critic from {repo}/{critic_subfolder} ...")
critic = AutoModelForCausalLMWithValueHead.from_pretrained(
    repo,
    subfolder=critic_subfolder,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
).eval()

# ---------------------------------------------------------------------
# 3️⃣ Demo: generate from actor and get critic value
# ---------------------------------------------------------------------
prompt = "Solve: If a train travels 60 miles in 1.5 hours, what is its average speed?"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Generate a completion
with torch.no_grad():
    gen = actor.generate(**inputs, max_new_tokens=64)
text = tokenizer.decode(gen[0], skip_special_tokens=True)
print("\n--- Actor Output ---")
print(text)

# Evaluate critic value for the same text
with torch.no_grad():
    value_out = critic(**tokenizer(text, return_tensors="pt").to(device))
    # TRL's value head returns a tensor of shape (batch, seq_len)
    values = value_out.value
    print("\n--- Critic Value ---")
    print(f"Shape: {values.shape}, last-token value: {values[0, -1].item():.4f}")
