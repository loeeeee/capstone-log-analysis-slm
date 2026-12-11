"""DPO on failure-mined pairs, starting from the SFT adapter (W5).

The SFT LoRA adapter is merged into the base to form both the policy init and the
(implicit) reference: a fresh LoRA is trained on top with TRL's DPOTrainer and
`ref_model=None`, so the frozen merged weights serve as the reference without a
second model copy in memory.

Usage:
    python -m capstone.training.dpo --config configs/dpo.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from capstone.training.dpo_pairs import balance_pairs
from capstone.training.sft import _resolve, load_config

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "dpo.yaml"


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    seed = int(cfg.get("seed", 13))
    run_id = cfg.get("run_id") or time.strftime("dpo-%Y%m%d-%H%M%S")
    out_dir = _resolve(cfg.get("output_root", "checkpoints")) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    pairs = [json.loads(line) for line in open(_resolve(cfg["pairs"]))]
    n_mined = len(pairs)
    bal = cfg.get("balance") or {}
    if bal:
        pairs = balance_pairs(pairs, max_per_prompt=bal.get("max_per_prompt"),
                              anomaly_ratio=bal.get("anomaly_ratio"), seed=seed)
    pair_mix = dict(Counter(q.get("task") for q in pairs))
    ds = Dataset.from_list([{k: q[k] for k in ("prompt", "chosen", "rejected")} for q in pairs])
    if cfg.get("max_train_samples"):
        ds = ds.shuffle(seed=seed).select(range(min(int(cfg["max_train_samples"]), len(ds))))

    gpu = torch.cuda.is_available()
    dtype = torch.bfloat16 if gpu else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=dtype)
    if cfg.get("sft_adapter"):
        model = PeftModel.from_pretrained(model, str(_resolve(cfg["sft_adapter"]))).merge_and_unload()

    lora = cfg.get("lora") or {}
    peft_cfg = LoraConfig(
        r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=lora.get("target_modules", "all-linear"), task_type="CAUSAL_LM",
    )
    tr = cfg.get("train") or {}
    args = DPOConfig(
        output_dir=str(out_dir),
        seed=seed,
        beta=float(tr.get("beta", 0.1)),
        loss_type=tr.get("loss_type", "sigmoid"),
        loss_weights=tr.get("loss_weights"),  # e.g. [sigmoid, sft] keeps chosen likelihood up
        num_train_epochs=float(tr.get("epochs", 1)),
        max_steps=int(tr.get("max_steps", -1)),
        per_device_train_batch_size=int(tr.get("batch_size", 2)),
        gradient_accumulation_steps=int(tr.get("grad_accum", 8)),
        learning_rate=float(tr.get("lr", 5e-6)),
        lr_scheduler_type=tr.get("scheduler", "cosine"),
        warmup_steps=float(tr.get("warmup_ratio", 0.1)),
        max_length=int(tr.get("max_length", 2048)),
        logging_steps=int(tr.get("logging_steps", 5)),
        save_strategy={False: "no"}.get(tr.get("save_strategy", "epoch"), tr.get("save_strategy", "epoch")),
        save_total_limit=1,
        bf16=gpu,
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", gpu)),
        report_to="none",
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)
    t0 = time.time()
    result = trainer.train()
    trainer.save_model(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    summary = {
        "run_id": run_id,
        "base_model": cfg["base_model"],
        "sft_adapter": cfg.get("sft_adapter"),
        "device": "gpu" if gpu else "cpu",
        "n_pairs": len(ds),
        "n_pairs_mined": n_mined,
        "pair_mix": pair_mix,
        "wall_s": round(time.time() - t0, 1),
        "metrics": dict(result.metrics),
        "log_history": trainer.state.log_history,
        "adapter_dir": str(out_dir / "adapter"),
        "note": "adapter applies on top of base+merged SFT adapter",
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args(argv)
    s = train(load_config(args.config, args.overrides))
    print(json.dumps({k: v for k, v in s.items() if k != "log_history"}, indent=2, default=str))


if __name__ == "__main__":
    main()
