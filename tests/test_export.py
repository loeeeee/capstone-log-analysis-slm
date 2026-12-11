from __future__ import annotations

import json

from capstone.inference.export import compat_tokenizer_dir


def test_transformers5_special_token_list_is_renamed(tmp_path):
    cfg = {"tokenizer_class": "Qwen2Tokenizer", "extra_special_tokens": ["<|im_start|>", "<|im_end|>"]}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
    (tmp_path / "tokenizer.json").write_text("{}")
    out = compat_tokenizer_dir(str(tmp_path))
    assert out != str(tmp_path)
    fixed = json.loads(open(f"{out}/tokenizer_config.json").read())
    assert "extra_special_tokens" not in fixed
    assert fixed["additional_special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert open(f"{out}/tokenizer.json").read() == "{}"


def test_other_sources_are_unchanged(tmp_path):
    assert compat_tokenizer_dir("Qwen/Qwen2.5-3B-Instruct") == "Qwen/Qwen2.5-3B-Instruct"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"extra_special_tokens": {}}))
    assert compat_tokenizer_dir(str(tmp_path)) == str(tmp_path)
