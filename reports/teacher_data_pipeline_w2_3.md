# Teacher-data generation and filtering ablations (W2–3)

**Status:** pipeline complete and validated end-to-end on the offline mock teacher;
the hosted-gateway batch (and therefore the *real*-teacher ablation numbers) is
one command away — see §6. **Date:** 2026-10-11 · **Workstream:** post-training
([@loeeeee](https://github.com/loeeeee)) with shared harness pieces.

> **Update 2026-12-01: gateway moved.** The old llama.cpp endpoint
> (`llama.example.internal`) never recovered. The project now uses the team
> **LiteLLM gateway, `https://llm.example.internal`**, which routes to internal
> open-weight models and public models under one key. Teacher:
> `qwen3.8-flash-next` (internal, Strata) since 2026-12-02 (first used: `deepseek-v4-flash`). REFLEX judge:
> `deepseek-v4-flash`, a different model from the teacher, public allowed
> (`judge_model` / `CAPSTONE_JUDGE_MODEL`). Confirm the aliases with
> `./scripts/list_gateway_models.sh`, pin the judge in `configs/llm_gateway.yaml`, then
> run the commands below unchanged. Nothing else in the pipeline changes.
>
> **Real-teacher results:** the qwen batch, its ablation and the v2 expansion are in
> [`teacher_data_qwen.md`](teacher_data_qwen.md).

## 1. What was built

| Component | Path |
|---|---|
| Held-out split freezer | `src/capstone/splits.py` → `data/splits/held_out_test.jsonl` + manifest |
| Task registry + prompt pack v1 | `src/capstone/training/tasks.py`, `configs/prompts/teacher_v1.yaml` |
| Instance pools (all 5 tasks) | `src/capstone/training/sources.py`, `src/capstone/training/nl2query.py` |
| Teacher generation (resumable, provenance-tagged) | `src/capstone/training/generate.py` |
| Compatibility filters + style alignment + difficulty grading | `src/capstone/training/filters.py`, `style.py` |
| Filtering ablations (volume vs. compatibility) | `src/capstone/training/ablate.py`, `configs/filter_ablations.yaml` |
| Gateway client (OpenAI-compatible, retries, usage log) | `src/capstone/llm/client.py`, `configs/llm_gateway.yaml` |
| Driver scripts | `scripts/freeze_splits.sh`, `scripts/generate_teacher_data.sh`, `scripts/run_filter_ablations.sh` |

## 2. Leakage controls (enforced in code, not by convention)

1. **Held-out split frozen first.** 20% of every Loghub-2.0 2k stream (14 systems,
   5,600 lines), selected by seeded hash, written to `data/splits/` with a
   checksum manifest *before* any generation ran. Re-freezing with different
   parameters is refused without `--force` (`tests/test_splits.py`).
2. **LogEval is eval-only.** Every line content that appears in any LogEval set
   (zero-shot *and* few-shot, all four tasks, EN+ZH — 2,980 unique contents) is
   excluded from every teacher pool (`sources._logeval_excluded_full`), because
   the LogEval sets were built from the same Loghub 2k samples.
3. Provenance: every trace carries `meta.machine_generated = true`, model id,
   prompt pack version (`v1`), temperature, usage, and timestamp.

## 3. The five tasks and their verifiable filters

| Task | Instances from | Gold | Strongest filter |
|---|---|---|---|
| parsing | Loghub-2.0 2k (minus held-out/LogEval) | corrected GT template | `label_agreement` (exact GT template) + `parser_agreement` (Drain3 stream agreement) |
| anomaly | BGL full (reservoir-sampled by label) | line label (`-` = normal) | `label_agreement` |
| rca | BGL anomaly windows (±5 lines) | BGL fault type; 41 candidates | `label_valid` (candidate set) + `label_agreement` |
| summary | 20-line windows (Loghub-2.0 + BGL full) | *none* (reference-free) | `grounding` (content-word coverage ≥ 0.55) |
| nl2query | Loghub-2.0 → sqlite, grammar-generated questions | executable gold SQL | `executable_agreement` (teacher SQL must return the gold answer) |

Shared filters: `schema_valid` (JSON envelope → task normalizer), `dedup`
(exact hash + trigram-Jaccard near-dup ≥ 0.9), `style_alignment` (per-task
style divergence from human reference answers + prose-drift markers),
`length_budget` (student-context fit). Difficulty grading
(easy/medium/hard) annotates every trace for W4 curriculum sampling.

> **Later changes (2026-12-02, `reports/teacher_data_qwen.md` §9):** on the real
> teacher, the style reference became a per-answer 5–95% range (the pooled
> statistics drifted with pool size; `style_max` 0.6 → 0.2), summaries gained a
> REFLEX-judge filter (`summary_judge`), multi-row SQL answers are compared in
> JSON-canonical form (they were always rejected), and anomaly/rca near-duplicates
> are compared within one label. The mock-teacher numbers below were produced
> with the original filters.

The nl2query gold answers are also the **verifiable reward** planned for GRPO
(W5) — one mechanism, two uses.

## 4. Filtering ablations: volume vs. compatibility

Strategies (configs/filter_ablations.yaml) compose filters; a
**volume-matched random control** keeps *k* traces sampled at random from the
raw pool, where *k* is the count a compatibility strategy retained — this
isolates *what* was kept from *how much*.

Dry-run (mock teacher, 1,174 traces, seeded failure modes: 6% malformed JSON,
10% wrong labels, 12% verbose, 10% style drift), artifacts in
`outputs/filter_ablation/filter-ablation-v1-mock/`:

| strategy | kept | retention | schema | GT agree | exec agree | grounding | style div |
|---|---:|---:|---:|---:|---:|---:|---:|
| volume_all | 1174 | 1.00 | 0.93 | 0.838 | 0.831 | 0.966 | 0.306 |
| schema_only | 1090 | 0.93 | 1.00 | 0.902 | 0.831 | 0.966 | 0.306 |
| schema_dedup | 680 | 0.58 | 1.00 | 0.869 | 0.884 | 0.963 | 0.337 |
| **compatibility** | **594** | **0.51** | 1.00 | **1.000** | **1.000** | **1.000** | 0.341 |
| volume_matched_random (k=594) | 594 | 0.51 | 0.93 | 0.842 | 0.861 | 0.973 | 0.295 |
| **compatibility_style** | **546** | **0.47** | 1.00 | **1.000** | **1.000** | **1.000** | **0.312** |
| volume_matched_random_style (k=546) | 546 | 0.47 | 0.91 | 0.834 | 0.966 | 1.000 | 0.306 |

Reading (expected on the mock, and the pattern to check on the real teacher):
compatibility filtering buys **+16 pp GT agreement and +14 pp executable
agreement over volume-matched random at identical volume**, and the style stack
adds a further style-divergence reduction at small extra volume cost. The
Quality-Utility Paradox prediction — that raw volume (including high-drift
traces) is not the best training set — is testable here; the *definitive*
check is downstream student performance in W4 and is reported as such, never
as proven by proxies alone.

## 5. Tests

`tests/test_filters.py`, `tests/test_ablate.py`, `tests/test_generate.py`,
`tests/test_nl2query.py`, `tests/test_splits.py` cover: per-filter behavior with
hand-built traces, resumable generation + provenance, mock failure-mode
injection, executable gold on real Loghub-2.0 data, split determinism and
refusal-to-change, and the volume-matched control invariant
(k_compat == k_control, gt_agreement_compat > gt_agreement_control).

## 6. Running it

```bash
./scripts/freeze_splits.sh                       # idempotent; already frozen
./scripts/generate_teacher_data.sh               # real gateway batch (teacher-v1)
./scripts/run_filter_ablations.sh                # ablation on the batch above

./scripts/generate_teacher_data.sh --mock        # offline dry-run (what produced the table)
./scripts/generate_teacher_data.sh --limit 20    # gateway smoke test
```

**Gateway status at report time:** `https://llama.example.internal` returned
HTTP 503 for every request this session (model server behind the proxy is down).
The real path was probed with 2 instances: it records the failure per-trace and
resumes cleanly (`error` counter in `generation_summary.json`, error-tagged
shards). Re-run §6's first block once the gateway is healthy; the ablation
script needs no changes.

## 7. Honest limitations

- The table above is a **mock-teacher dry-run** — it validates the plumbing and
  the ablation methodology, not teacher quality. Teacher outputs are
  machine-generated and are never reported as verified results.
- Style references are built from human GT answers (dataset authors'); from W4
  the reference is refreshed to the student's own SFT distribution, which is the
  regime the Quality-Utility Paradox actually concerns.
- `parser_agreement` treats Drain3 disagreement as a *score*, not a hard drop,
  whenever the teacher matches the GT template (GT overrides Drain).
