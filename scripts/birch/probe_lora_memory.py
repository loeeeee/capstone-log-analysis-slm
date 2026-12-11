#!/usr/bin/env python3
"""Does a base model's LoRA SFT (and batched eval generation) fit this GPU? Measured, not estimated.

Loads the model straight onto the GPU in bf16 (birch has 15 GB of RAM, less than a 7B model's
weights), applies the pipeline's LoRA config (configs/sft.yaml: all-linear, r=16, gradient
checkpointing), and runs a few optimizer steps on the *longest* training rows at each batch size,
then one batched greedy generation at the eval batch size. Reports peak allocated/reserved VRAM per
phase and the first failure (OOM) if any. No adapter is saved.

    python scripts/birch/probe_lora_memory.py --base-model Qwen/Qwen2.5-7B-Instruct \
        --data data/sft/compatibility_style-bal/train.jsonl --batch-sizes 1 2 4 --eval-batch 16 \
        --out outputs/probe/qwen2.5-7b-lora-memory.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def gib(x: int) -> float:
    return round(x / 2**30, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    total = torch.cuda.get_device_properties(0).total_memory
    res: dict = {"base_model": args.base_model, "device": torch.cuda.get_device_name(0), "vram_total_gib": gib(total),
                 "vram_free_at_start_gib": gib(torch.cuda.mem_get_info()[0]), "phases": []}

    def record(phase: str, ok: bool, **kw) -> None:
        res["phases"].append({"phase": phase, "ok": ok, "peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
                              "peak_reserved_gib": gib(torch.cuda.max_memory_reserved()), **kw})
        print(json.dumps(res["phases"][-1]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.pad_token = tok.pad_token or tok.eos_token
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cuda")
    except torch.OutOfMemoryError as e:
        record("load", False, error=str(e)[:300])
        return
    record("load", True, wall_s=round(time.time() - t0, 1))

    rows = [json.loads(ln) for ln in args.data.read_text().splitlines() if ln.strip()]
    texts = [tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False) for r in rows]
    lens = sorted(((len(tok(t).input_ids), t) for t in texts), reverse=True)
    res["train_tokens_max"], res["train_tokens_p50"] = lens[0][0], lens[len(lens) // 2][0]

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                                             task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    for bs in args.batch_sizes:
        torch.cuda.reset_peak_memory_stats()
        batch = [t for _, t in lens[:bs]]  # the longest rows: the worst case the epoch will hit
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        try:
            t0 = time.time()
            for _ in range(args.steps):
                loss = model(**enc, labels=enc["input_ids"]).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            record(f"train_bs{bs}", True, seq_len=int(enc["input_ids"].shape[1]),
                   s_per_step=round((time.time() - t0) / args.steps, 2))
        except torch.OutOfMemoryError as e:
            record(f"train_bs{bs}", False, seq_len=int(enc["input_ids"].shape[1]), error=str(e)[:300])
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break

    model.eval()
    del opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    prompts = sorted(prompts, key=len, reverse=True)[: args.eval_batch]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    try:
        t0 = time.time()
        with torch.inference_mode():
            model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        record(f"generate_bs{args.eval_batch}", True, prompt_len=int(enc["input_ids"].shape[1]),
               wall_s=round(time.time() - t0, 1))
    except torch.OutOfMemoryError as e:
        record(f"generate_bs{args.eval_batch}", False, prompt_len=int(enc["input_ids"].shape[1]), error=str(e)[:300])


if __name__ == "__main__":
    main()
