"""Build the llama-imatrix calibration text for a student GGUF from its SFT training data.

Renders each training row (prompt + reference completion) through the model's chat template, so
the importance matrix sees the activations of the prompts the student actually serves. Drops any
row that shares a log line with an evaluation set: the frozen Loghub-2.0 held-out split, every
LogEval file, or the BGL_2k lines the end-to-end eval windows are cut from. The SFT pool already excludes the
first two at build time; the check is repeated here and its counts printed.

    python scripts/build_imatrix_calib.py --sft data/sft/compatibility_style-bal/train.jsonl \
        --tokenizer checkpoints/merged/3b-sft-dpo-s42 --out outputs/imatrix/calib-3b-sft-dpo-s42.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from capstone.eval.e2e import SOURCES, labeled_lines
from capstone.training.sources import (
    _SUFFIX_RE,
    _held_out_contents,
    _logeval_excluded_full,
    norm_content,
)


def _row_lines(row: dict) -> list[str]:
    text = "\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
    return [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Every suffix after a header delimiter, so a training line that is the content part of a raw
    # BGL line matches it. All of BGL_2k, not just the windows read, to stay on the safe side.
    e2e = set()
    for text, _ in labeled_lines("bgl"):
        e2e.update(norm_content(text[m.end():]) for m in _SUFFIX_RE.finditer(text))
        e2e.add(norm_content(text))
    excluded = {"held_out": _held_out_contents(), "logeval": _logeval_excluded_full(), "e2e_bgl": frozenset(e2e)}
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    rows = [json.loads(line) for line in args.sft.read_text().splitlines() if line.strip()]
    kept, dropped = [], {k: 0 for k in excluded}
    for row in rows:
        norm = {norm_content(ln) for ln in _row_lines(row)}
        hit = next((k for k, s in excluded.items() if norm & s), None)
        if hit:
            dropped[hit] += 1
            continue
        kept.append(tok.apply_chat_template(row["prompt"] + row["completion"], tokenize=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(kept))
    n_tok = sum(len(tok(t).input_ids) for t in kept)
    meta = {"sft": str(args.sft), "rows": len(rows), "kept": len(kept), "dropped": dropped, "tokens": n_tok,
            "e2e_source": str(SOURCES["bgl"])}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
