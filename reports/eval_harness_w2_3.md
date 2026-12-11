# Evaluation harness + hosted-LLM zero-shot reference (W2–3)

**Status:** harness complete and self-tested; hosted zero-shot reference run is
blocked only by the teacher gateway being down (HTTP 503 all session) — the
runner, prompts, and budget are ready. **Date:** 2026-10-11 · **Workstream:**
toolchain / evaluation ([@ekkkasumi](https://github.com/ekkkasumi)), shared with post-training.

> **Update 2026-12-01: gateway moved.** The old llama.cpp endpoint
> (`llama.example.internal`) never recovered. The project now uses the team
> **LiteLLM gateway, `https://llm.example.internal`**, which routes to internal
> open-weight models and public models under one key. Teacher:
> `qwen3.8-flash-next` (internal, Strata) since 2026-12-02 (first used: `deepseek-v4-flash`). REFLEX judge:
> `deepseek-v4-flash`, a different model from the teacher, public allowed
> (`judge_model` / `CAPSTONE_JUDGE_MODEL`). Confirm the aliases with
> `./scripts/list_gateway_models.sh`, pin the judge in `configs/llm_gateway.yaml`, then
> run the commands below unchanged. Nothing else in the pipeline changes.

## 1. What was built

| Component | Path |
|---|---|
| Metric suite | `src/capstone/eval/metrics/` — parsing (PA/P/R/F1/GA/FGA/FTA), anomaly (P/R/F1/ACC/MCC), RCA (accuracy + candidate grounding), summary (ROUGE-L + REFLEX judge), calibration (ECE/Brier, 10-bin) |
| REFLEX-style judge | `src/capstone/eval/judge.py`, `configs/prompts/judge_reflex_v1.yaml` |
| Eval-set loaders | `src/capstone/eval/datasets.py` — LogEval EN zero/few-shot (4 tasks), Loghub-2.0 held-out parsing, nl2query held-out micro-bench (executable gold) |
| Predictors | `src/capstone/eval/predictors.py` — `chat` (any OpenAI-compatible endpoint: hosted teacher, vLLM, llama.cpp, Ollama), `oracle` (self-test), `constant` (sanity), `file` (replay, metric recompute without re-querying) |
| Runner + report | `src/capstone/eval/runner.py`, `report.py` → `outputs/eval/<run_id>/{<task>/predictions.jsonl,<task>/metrics.json,summary.md,manifest.json}` |
| Driver | `scripts/run_zeroshot_reference.sh`, defaults in `configs/eval.yaml` |
| Recorded literature baselines | `configs/baselines_published.yaml` (marked `literature`, never presented as ours) |

The parser metrics follow the Loghub-2.0 (ISSTA'24) definitions used in the W1
baseline reproduction, so Drain's published numbers and any model run through
this harness are directly comparable.

## 2. Harness self-tests (offline, deterministic)

**Oracle ceiling** (`outputs/eval/harness_selftest*`): predicting the gold
answer must score 1.0 everywhere — parsing PA/F1/GA/FGA/FTA = 1.0 (LogEval, n=200
and Loghub-2.0 held-out, n=300), anomaly F1/ACC = 1.0, diagnosis accuracy = 1.0,
summary ROUGE-L = 1.0, nl2query exec accuracy = 1.0 (n=56 real gold SQL). Any
future metric regression trips these tests (`tests/test_eval_runner.py`).

**Weak-baseline sanity** (`outputs/eval/baseline_always_normal/`): constant
"normal" on 500 LogEval EN anomaly items → accuracy 0.962 but F1 = 0.0,
MCC = 0.0 — the harness correctly refuses to be fooled by class imbalance, and
the calibration block (ECE = Brier = 0.038) shows the overconfidence of the
constant predictor.

## 3. Hosted-LLM zero-shot reference (W3 deliverable)

Protocol (pinned in `configs/eval.yaml`):

- LogEval **EN zero-shot** sets, dataset instructions verbatim (leaderboard
  protocol), temperature 0, 300-item seeded sample per task (sets are 4,000;
  summary is 200) → parsing, anomaly, diagnosis, summary.
- Plus held-out Loghub-2.0 parsing (300 lines, FGA/FTA/GA) and the nl2query
  held-out micro-bench (all items, executable gold).
- REFLEX judge on the first 50 summaries (gateway budget), judge model recorded
  in `metrics.json`.
- Every output tagged machine-generated in the manifest.

```bash
./scripts/run_zeroshot_reference.sh            # → outputs/eval/zero_shot_reference*/summary.md
```

**Blocker:** the team gateway (`llama.example.internal`, Qwen3.8-27B GGUF)
returned HTTP 503 to every request this session — `/v1/models` and
`/v1/chat/completions` both. The runner retries with backoff and fails loudly;
no partial run was recorded. As soon as the gateway is healthy the command
above completes the W3 baseline table (≈ 300 × 4 + 300 + 56 calls + 50 judge
calls).

## 4. What the SLM will be compared against (identical splits, identical harness)

| Reference | Kind | Where it comes from |
|---|---|---|
| Hosted teacher, zero-shot | measured on `deepseek-v4-flash` (2026-12-08; `qwen3.8-flash-next` had left the gateway) | `reports/toolchain_w5_7.md` §11 |
| Hosted teacher, few-shot | measured (later, same runner `--shot few_shot`) | LogEval few-shot sets |
| Always-normal / majority baselines | measured, offline | `--predictor constant` |
| Drain (parsing) | reproduced in-repo (W1) | `reports/baseline_reproduction_loghub20_drain.md` |
| Fine-tuned transformers, HDFS/BGL/… (F1 0.96–0.99); prompted LLMs (F1 0.82–0.91) | **literature**, not reproduced | `configs/baselines_published.yaml` |
| Base vs. SFT vs. DPO student | measured, W4+ | same runner, `--predictor chat` pointed at the local model server |

## 5. Known gaps (honest)

- Confidence for calibration is read from model-returned JSON only when the
  endpoint emits it; the LogEval protocol keeps instructions verbatim, so the
  hosted zero-shot run may have no calibration block. Calibration is fully
  exercised on runs where the prompt asks for confidence (the teacher-data
  prompts already do) and will be first-class for the student model in W4.
- RCA on OpenRCA proper awaits its ~80 GB telemetry download (manual step in
  `data/README.md`); the LogEval diagnosis set covers fault-type RCA today, and
  the BGL-window RCA teacher task exercises the same metric path.
- REFLEX here is a criteria-based judge implementation (groundedness /
  coverage / conciseness, 1–5), not the original authors' code; the judge model
  and prompt version are always recorded so runs stay comparable.
