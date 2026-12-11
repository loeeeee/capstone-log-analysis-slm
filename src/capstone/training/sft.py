"""Multi-task LoRA SFT of the student SLM on filtered teacher data (W4).

TRL `SFTTrainer` + peft LoRA over a conversational prompt-completion set built by
`capstone.training.sft_data`, so the loss covers the assistant turn only. Runs on
CUDA/ROCm (bf16) or, for pilots, on CPU (fp32). QLoRA (4-bit) is opt-in via
`quantization: nf4` and needs bitsandbytes on a GPU.

Usage:
    python -m capstone.training.sft --config configs/sft.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "sft.yaml"


def _coerce(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def load_config(path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text()) or {}
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(val)
    return cfg


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    seed = int(cfg.get("seed", 13))
    run_id = cfg.get("run_id") or time.strftime("sft-%Y%m%d-%H%M%S")
    out_dir = _resolve(cfg.get("output_root", "checkpoints")) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    data_dir = _resolve(cfg["data_dir"])
    files = {"train": str(data_dir / "train.jsonl")}
    if (data_dir / "val.jsonl").exists() and (data_dir / "val.jsonl").stat().st_size > 0:
        files["validation"] = str(data_dir / "val.jsonl")
    ds = load_dataset("json", data_files=files)
    keep = ["prompt", "completion"]
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in keep])
    if cfg.get("max_train_samples"):
        n = min(int(cfg["max_train_samples"]), len(ds["train"]))
        ds["train"] = ds["train"].shuffle(seed=seed).select(range(n))

    gpu = torch.cuda.is_available()
    dtype = torch.bfloat16 if gpu else torch.float32
    model_kwargs: dict[str, Any] = {"dtype": dtype}
    if cfg.get("quantization") == "nf4":
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    base = cfg["base_model"]
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, **model_kwargs)

    lora = cfg.get("lora") or {}
    peft_cfg = LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=lora.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )
    tr = cfg.get("train") or {}
    has_val = "validation" in ds
    args = SFTConfig(
        output_dir=str(out_dir),
        seed=seed,
        num_train_epochs=float(tr.get("epochs", 2)),
        max_steps=int(tr.get("max_steps", -1)),
        per_device_train_batch_size=int(tr.get("batch_size", 4)),
        per_device_eval_batch_size=int(tr.get("batch_size", 4)),
        gradient_accumulation_steps=int(tr.get("grad_accum", 4)),
        learning_rate=float(tr.get("lr", 2e-4)),
        lr_scheduler_type=tr.get("scheduler", "cosine"),
        warmup_steps=float(tr.get("warmup_ratio", 0.03)),  # <1 is a ratio in transformers 5
        weight_decay=float(tr.get("weight_decay", 0.0)),
        max_length=int(tr.get("max_length", 2048)),
        logging_steps=int(tr.get("logging_steps", 5)),
        eval_strategy="epoch" if has_val else "no",
        save_strategy={False: "no", True: "epoch"}.get(tr.get("save_strategy", "epoch"), tr.get("save_strategy", "epoch")),
        save_total_limit=2,
        bf16=gpu,
        gradient_checkpointing=bool(tr.get("gradient_checkpointing", gpu)),
        completion_only_loss=True,
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"] if has_val else None,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    trainer.save_model(str(out_dir / "adapter"))
    tok.save_pretrained(str(out_dir / "adapter"))
    metrics = dict(result.metrics)
    if has_val:
        metrics.update({f"final_{k}": v for k, v in trainer.evaluate().items()})
    summary = {
        "run_id": run_id,
        "base_model": base,
        "device": "gpu" if gpu else "cpu",
        "n_train": len(ds["train"]),
        "n_val": len(ds["validation"]) if has_val else 0,
        "wall_s": round(elapsed, 1),
        "metrics": metrics,
        "log_history": trainer.state.log_history,
        "adapter_dir": str(out_dir / "adapter"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="dotted key=value override")
    args = ap.parse_args(argv)
    s = train(load_config(args.config, args.overrides))
    print(json.dumps({k: v for k, v in s.items() if k != "log_history"}, indent=2, default=str))


if __name__ == "__main__":
    main()
