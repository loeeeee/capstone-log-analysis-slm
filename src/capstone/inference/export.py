"""Merge LoRA adapters into the base model and save a standalone HF checkpoint,
the input to llama.cpp's GGUF conversion (scripts/export_gguf.sh).

    python -m capstone.inference.export --base-model Qwen/Qwen2.5-3B-Instruct \
        --adapter checkpoints/<sft>/adapter [--adapter checkpoints/<dpo>/adapter] --out checkpoints/merged/<name>
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json")


def compat_tokenizer_dir(src: str) -> str:
    """Return a tokenizer dir that transformers 4.x can load.

    Adapters saved by transformers 5 (training) write `extra_special_tokens` as a list; 4.x (the
    version llama.cpp's converter pins) expects a dict there and fails. The list holds the same
    tokens 4.x calls `additional_special_tokens`, so a copy with the key renamed loads in both.
    Anything else (a hub id, a 4.x config) is returned unchanged."""
    cfg_path = Path(src) / "tokenizer_config.json"
    if not cfg_path.is_file():
        return src
    cfg = json.loads(cfg_path.read_text())
    if not isinstance(cfg.get("extra_special_tokens"), list):
        return src
    cfg.setdefault("additional_special_tokens", cfg.pop("extra_special_tokens"))
    cfg.pop("extra_special_tokens", None)
    dst = Path(tempfile.mkdtemp(prefix="tokenizer-"))
    for name in TOKENIZER_FILES:
        if (Path(src) / name).is_file():
            shutil.copy(Path(src) / name, dst / name)
    (dst / "tokenizer_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return str(dst)


def merge(base_model: str, adapters: list[str], out: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    for a in adapters:  # same stacking order as evaluation: SFT first, then DPO/GRPO
        model = PeftModel.from_pretrained(model, a).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(compat_tokenizer_dir(adapters[0] if adapters else base_model)).save_pretrained(out)
    (out / "merge_info.json").write_text(json.dumps({"base_model": base_model, "adapters": adapters}, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    print(merge(args.base_model, args.adapter, args.out))


if __name__ == "__main__":
    main()
