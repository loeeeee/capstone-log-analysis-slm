# Teacher data on the real teacher: qwen3.8-flash-next (v1, v2 and v3)

**Status:** complete. v1 batch (1,174 traces), v2 expansion (1,315 traces,
chosen to fill the thin tasks) and v3 (85 new SQL questions, 160 re-asks of
teacher mistakes) generated and filtered together (2,734 traces). §9 documents
the filter fixes and is the current recommendation; §6 is the v1+v2 result
*before* those fixes. **Date:** 2026-12-02 · **Workstream:** post-training.

This picks up from `reports/teacher_data_pipeline_w2_3.md`. That report built and
checked the pipeline with an offline mock teacher. This one runs the same
pipeline with the real teacher. Prompts and leakage controls are unchanged.
§§1–6 use the W2–3 filters and thresholds; §9 changes several of them, with
reasons.

## 1. Setup

| | |
|---|---|
| Teacher | `qwen3.8-flash-next` (internal, Strata) via the LiteLLM gateway `llm.example.internal` |
| Judge (REFLEX, summaries) | `deepseek-v4-flash`: deliberately not the teacher |
| Prompt pack | `v1` (`configs/prompts/teacher_v1.yaml`), JSON mode |
| Decoding | temperature 0.7, `max_tokens` 4096 (reasoning headroom) |
| Provenance | every trace: `meta.model` as served, prompt version, temperature, usage, latency, `machine_generated: true` |
| Configs | `configs/teacher_generation.yaml` (v1), `configs/teacher_generation_v2.yaml` (v2), `configs/teacher_generation_v3_nl2query.yaml` + `configs/teacher_resample_v3.yaml` (v3), `configs/filter_ablations.yaml` |

The backend serves one request at a time. Four parallel requests took 42 s of
wall time, against 5 s for one, so generation runs sequentially.

**v1 cost:** 1,174 calls, mean latency 18.8 s (median 9.5 s), 6.1 h of
generation; 0.40 M prompt tokens and 0.49 M completion tokens (mean 418 per
call). No gateway errors, and 100% of replies parsed into the task schema.

**v2 cost:** 1,315 calls, mean latency 23.7 s (median 16.3 s), 8.7 h of
generation (interrupted once by a host reboot and resumed with no lost or
duplicated traces); 0.76 M prompt tokens and 0.64 M completion tokens. Again no
gateway errors and 100% schema-valid.

## 2. Raw teacher quality (v1, before any filtering)

Agreement with public ground truth on the labeled tasks:

| task | n | agreement with GT |
|---|---:|---:|
| parsing (exact template) | 400 | 0.600 |
| rca (fault type, 41 candidates) | 250 | 0.576 |
| anomaly (normal/abnormal) | 400 | 0.533 |
| nl2query (SQL returns gold answer) | 80 | 0.813 |
| summary | 44 | no GT; grounding 0.46 |

**Anomaly over-flagging.** The confusion matrix for anomaly (rows = ground
truth):

| | pred abnormal | pred normal |
|---|---:|---:|
| GT abnormal (198) | 198 | 0 |
| GT normal (202) | 187 | 15 |

Qwen called 93% of normal BGL lines abnormal. Part of this is BGL itself: many
lines labeled normal are `RAS KERNEL INFO` messages about cores, interrupts and
parity, which look alarming out of context. Even so, a student trained on these
labels unfiltered would inherit a strong false-positive bias. Removing that bias
is the job of `label_agreement`.

## 3. Filtering ablation on v1 (volume vs. compatibility)

Output: `outputs/filter_ablation/filter-ablation-v1-qwen3.8-flash-next/`.

| strategy | kept | retention | GT agree | exec agree | grounding | style div ↓ |
|---|---:|---:|---:|---:|---:|---:|
| volume_all | 1174 | 1.00 | 0.569 | 0.813 | 0.462 | 0.311 |
| schema_dedup | 701 | 0.60 | 0.433 | 0.825 | 0.462 | 0.343 |
| **compatibility** | **307** | **0.26** | **1.000** | **1.000** | **0.615** | 0.383 |
| volume_matched_random (k=307) | 307 | 0.26 | 0.570 | 0.828 | 0.463 | 0.299 |
| **compatibility_style** | **271** | **0.23** | **1.000** | **1.000** | **0.615** | 0.344 |
| volume_matched_random_style (k=271) | 271 | 0.23 | 0.605 | 0.833 | 0.458 | 0.302 |

Against the same number of traces chosen at random, the compatibility filters
raise GT agreement from about 0.57–0.61 to 1.00 (+40 pp), SQL correctness from
0.83 to 1.00 (+17 pp) and summary grounding from 0.46 to 0.62 (+15 pp). That is
the same direction as the mock run, but the gaps are about 2.5× larger, because
the real teacher is noisier than the mock's seeded 10% error rate.

Two results differ from the mock and matter for W4:

1. **Style divergence goes up, not down, after compatibility filtering**
   (0.383 vs. 0.299 for random). Filtering to correct answers shifts the task
   mix toward parsing and RCA, whose outputs differ most from the human
   reference style. The style filter recovers part of the gap (0.344). The
   proxy mixes tasks together, so this calls for per-task style reporting
   before anyone concludes the style stack is ineffective.
2. **Dedup cuts GT agreement** (0.569 → 0.433). Most exact duplicates are
   repeated BGL alert lines that the teacher labels correctly (they are
   abnormal and it says abnormal), so removing them leaves a pool richer in
   the normal lines it gets wrong.

### Why the v1 training set is thin

Kept by `compatibility_style`, per task:

| task | raw | after schema+dedup | after compatibility | after +style |
|---|---:|---:|---:|---:|
| parsing | 400 | 301 | 160 | 124 |
| rca | 250 | 163 | 86 | 86 |
| nl2query | 80 | 40 | 33 | 33 |
| anomaly | 400 | 153 | 21 | 21 |
| summary | 44 | 44 | 7 | 7 |

Reasons traces were dropped (`compatibility_style`): exact duplicates 406,
near-duplicates 67, label disagreement 209, template disagreement 141,
grounding < 0.55 37, style divergence 36, SQL answer mismatch 7.

Root causes, measured on the v1 pools:

- **Anomaly pool lacks variety.** The uniform reservoir over the first 1.5 M
  BGL lines yields 3,000 abnormal lines but only **7 distinct abnormal shapes**
  (numbers masked) and 124 shapes overall. The full BGL log has 100 abnormal
  shapes and 25,599 normal ones. Most v1 anomaly calls were spent on
  duplicates.
- **The summary pool is only 44 windows.** Loghub-2.0 2k windows almost all
  collide with LogEval or held-out lines, so v1 drew on 30 BGL windows and 14
  others. Then the grounding filter (threshold 0.55, tuned on the mock)
  rejected 37 of 44: qwen writes abstractive summaries that reuse fewer source
  words than the mock did.
- **The nl2query pool is used up** (80 of 84 grammar-generated questions).

## 4. v2 expansion design

`configs/teacher_generation_v2.yaml` uses the same teacher, prompts and
decoding, with new pools, and is a separate run (`teacher-v2-qwen3.8-flash-next`)
so v1 provenance stays intact.

| change | code | effect |
|---|---|---|
| Template-stratified anomaly pool over the **full** BGL log: up to 3 lines per abnormal shape, 250 normal shapes with 1 line each | `sources.anomaly_pool_stratified` | all 100 abnormal shapes represented |
| Raw-log summary windows (headers kept) from 7 full Loghub logs (Apache, HDFS, HealthApp, Linux, Mac, Proxifier, Zookeeper), plus more full-BGL windows | `sources.summary_pool_raw`, `summary_pool(bgl_windows=…, raw_per_log=…)` | 300 new windows across 8 systems |
| Cross-run exclusion: v1 instance ids skipped; no input shape used more than twice across v1+v2 | `generate._prior_runs`, `_sample_pool(max_per_input_key=…)` | no wasted duplicate calls |
| nl2query `per_dataset` 6 → 20 | `pool.nl2query` | the question grammar caps out at about 98, so only 15 new |
| Ablation pools several raw runs | `ablate.run_ablation(raw_dir=[…])`, `raw_dirs:` in config | v1+v2 filtered as one set |

The new code keeps the leakage controls. Raw-log windows are dropped if
**any** line, after any header delimiter, matches a held-out Loghub-2.0 line
or a LogEval line. This check is needed because the 2k samples, and therefore
the held-out split, were drawn from these same full logs
(`sources._held_out_contents`, `_raw_line_excluded`). With no `pool:` options
the pools and sampler behave exactly as in v1 (default sampler path unit-tested).

What v2 selected (1,315 instances; 0 overlap with v1):

| task | n | detail |
|---|---:|---|
| parsing | 400 | new templates (≤ 2 per shape across runs) |
| anomaly | 400 | 180 abnormal (stratified over 100 shapes) / 220 normal |
| summary | 300 | Apache 48, Proxifier 48, HDFS 46, Zookeeper 45, Linux 42, Mac 36, HealthApp 20, BGL 15 |
| rca | 200 | unseen evidence windows |
| nl2query | 15 | rest of the question pool |

At v1 speed this is about 7–10 h of generation.

## 5. Reproducing

```bash
# v1 (done)
./scripts/generate_teacher_data.sh
# v2 expansion (needs the v1 run dir present for cross-run exclusion)
.venv/bin/python -m capstone.training.generate --config configs/teacher_generation_v2.yaml
# ablation over v1+v2 (raw_dirs in configs/filter_ablations.yaml)
./scripts/run_filter_ablations.sh
```

Both runs are resumable. Already-written instance ids are skipped on restart.

## 6. v2 results and pooled ablation

> Measured with the W2–3 filters. §9 fixes three filter bugs found here (style
> reference, SQL answer comparison, near-duplicates across labels) and
> supersedes the tables in §6.2–6.3.

### 6.1 Raw teacher quality, v2 vs. v1

| task | v2 n | v2 agreement | v1 agreement |
|---|---:|---:|---:|
| parsing (exact template) | 400 | 0.468 | 0.600 |
| rca (fault type) | 200 | 0.510 | 0.576 |
| anomaly (normal/abnormal) | 400 | **0.733** | 0.533 |
| nl2query (SQL returns gold answer) | 15 | 1.000 | 0.813 |
| summary (grounding) | 300 | 0.474 | 0.46 |

Anomaly confusion on v2 (rows = ground truth):

| | pred abnormal | pred normal |
|---|---:|---:|
| GT abnormal (180) | 180 | 0 |
| GT normal (220) | 107 | 113 |

The teacher still never misses an abnormal line, but it now gets 51% of
normal lines right, up from 7% in v1. The prompt and decoding did not change,
so this comes from the pool. The stratified sampler draws 220 distinct normal
shapes, where v1 drew a handful of alarming-looking `RAS KERNEL INFO` shapes
over and over.

Parsing and RCA are lower than in v1. The likely reason is that cross-run
exclusion and the two-per-shape cap push v2 toward rarer, less regular
templates and evidence windows. Those are harder, but they are also the
examples a student most needs to see.

Summary grounding by system: Mac 0.60, Apache 0.51, Proxifier 0.50, BGL 0.50,
Zookeeper 0.46, HealthApp 0.46, Linux 0.43, HDFS 0.36. HDFS block-ID logs are
the hardest to summarise using the source's own words.

### 6.2 Pooled ablation (v1 + v2, 2,489 traces)

Output: `outputs/filter_ablation/filter-ablation-v2-qwen3.8-flash-next/`.

| strategy | kept | retention | GT agree | exec agree | grounding | style div ↓ |
|---|---:|---:|---:|---:|---:|---:|
| volume_all | 2489 | 1.00 | 0.575 | 0.842 | 0.472 | 0.370 |
| schema_dedup | 1832 | 0.74 | 0.498 | 0.873 | 0.472 | 0.395 |
| **compatibility** | **838** | **0.34** | **1.000** | **1.000** | **0.631** | 0.392 |
| volume_matched_random (k=838) | 838 | 0.34 | 0.569 | 0.821 | 0.474 | 0.371 |
| **compatibility_style** | **605** | **0.24** | **1.000** | **1.000** | **0.631** | **0.247** |
| volume_matched_random_style (k=605) | 605 | 0.24 | 0.545 | 0.917 | 0.465 | 0.386 |

The v1 conclusions hold at 2× the data. Against random traces of the same
count, compatibility filtering raises GT agreement by +43 pp, SQL correctness
by +18 pp and summary grounding by +16 pp. The style filter now lowers style
divergence well below random (0.247 vs. 0.386), but see §6.3 for what that
costs.

Kept per task (v1 + v2 pooled):

| task | raw | after schema+dedup | after compatibility | after +style |
|---|---:|---:|---:|---:|
| parsing | 800 | 641 | 314 | 81 |
| rca | 450 | 317 | 163 | 163 |
| nl2query | 95 | 55 | 48 | 48 |
| anomaly | 800 | 475 | 236 | 236 |
| summary | 344 | 344 | 77 | 77 |
| **total** | **2489** | **1832** | **838** | **605** |

The thin tasks were fixed. Compared with v1 alone, the `compatibility` set
grows from 307 to 838 traces (2.7×), anomaly grows from 21 to 236 and
summary from 7 to 77 (both about 11×). Of the 236 kept anomaly traces, 215
come from v2. Of the 77 kept summaries, 70 do, and they cover 8 systems
instead of BGL only.

Reasons traces were dropped (`compatibility_style`): exact duplicates 507,
near-duplicates 150, label disagreement 393, template disagreement 327,
grounding < 0.55 267, style divergence 232, prose drift 1, SQL answer
mismatch 7.

### 6.3 Caveat: the style reference drifts with pool size

`compatibility_style` keeps only 81 of 314 compatible parsing traces. On v1
alone it kept 124 of 160. The traces did not get worse. The style reference
is a set of corpus-level statistics (mean/max length, type-token ratio, …)
over all human ground-truth answers in the pool, and some of these depend on
how big the pool is. Pooling v1 and v2 moved the parsing reference's
`max_tokens` from 29 to 44 and its type-token ratio from 0.152 to 0.123.
Scoring the same 314 traces against the v1-only reference keeps 246 of them;
the pooled reference keeps 81.

Until the reference uses size-invariant statistics, **`compatibility` (838
traces) is the recommended W4 SFT set**, and `compatibility_style` is not a
fair test of the style hypothesis on parsing.

## 7. Open issues and decisions for W4

- **Summary grounding threshold.** Resolved in §9.2: summaries are now
  filtered by the REFLEX judge (`compatibility_judge`). The lexical 0.55
  filter is kept as the `compatibility` strategy for comparison with the mock run.
- **Style reference is pool-size dependent** (§6.3). Resolved in §9.1.
- **Anomaly bias.** v2 roughly halves the false-positive rate at the source
  (93% → 49% of normal lines flagged, §6.1). The kept set is 241 anomaly
  traces (132 normal, 109 abnormal), and `sft_data --anomaly-ratio` caps the
  normal share. Re-asking the teacher does not fix its errors (§9.4).
- **nl2query volume** is capped by the grammar. §9.5 adds 12 question types;
  dataset-independent questions still collapse to one shape each.
- **nl2query keyword questions are not reproducible** (open, not fixed). The
  v1 grammar samples keywords from `SELECT ... ORDER BY RANDOM()`, and
  sqlite's `RANDOM()` is unseeded, so the keyword questions, including the
  held-out evaluation set (`eval.datasets.loghub20_heldout_nl2query`), differ
  between runs. Fixing it changes the evaluation questions, so it should land
  with a note in the W4–5 evaluation report rather than silently.
- **Training** now runs on ACCRE; base vs. SFT vs. DPO results are in
  `reports/post_training_w4_5.md`.

## 8. Limitations

All teacher outputs are machine-generated and are training data, never results.
The proxies here (GT agreement, SQL correctness, grounding, style divergence)
screen the data before training. Whether compatibility filtering beats volume
is settled only by the student's downstream scores in W4, and will be reported
that way.

## 9. Filter fixes and expansions (v3)

The v1+v2 run exposed three filter bugs and two weak spots. This section
fixes them, adds two small teacher runs, and reruns the pooled ablation.
Code: `81f8cbf`; tests: `tests/test_data_fixes.py`.

**v3 cost:** 245 calls, no errors. 85 SQL questions (mean latency 44 s,
1.0 h, 0.04 M tokens) and 160 re-asks (mean latency 43 s, 1.9 h, 0.20 M
tokens). Latency roughly doubled from v1/v2 because the backend was shared
with other work during the run.

### 9.1 Style reference: per-answer range instead of pooled statistics

Each trace is scored as `style_stats([one_answer])`, but the reference was
`style_stats(all_ground_truth_answers)`. Two of its features (longest
answer, type-token ratio) describe the pool, not an answer, and move as the
pool grows (§6.3).

The reference is now, per task and per feature, the 5th–95th percentile
range of the same statistic computed on each human answer separately
(`style.answer_style_range`). A trace scores 0 on a feature inside the range,
and otherwise its normalized distance to the nearest edge. The reference is
unchanged when the pool is repeated or grown with answers of the same kind
(unit-tested), and a ground-truth answer is inside its own reference unless
it is an outlier among human answers.

On the 314 compatible parsing traces: the v1-only and v1+v2 references now
keep 313 each (old reference: 246 vs. 81). An intermediate fix that averaged
per-answer statistics still dropped 71, because comparing one answer with
the average answer penalizes any template of unusual length, including the
human ones.

The divergence scale changed, so `style_max` moved from 0.6 (mock-tuned) to
**0.2**. At 0.2 the filter rejects 12 of 800 raw qwen parsing traces, and 10
of those 12 are templates that left variables unmasked (and so also disagree
with the ground truth). Qwen's outputs are already in the human style; on
this teacher the style filter is close to a no-op (it drops 2 traces after
the compatibility filters). The other session's `cf06d0b` fixed the same
drift by ignoring the two pool-level features; that rule is kept for legacy
flat references, and range references use all features.

### 9.2 Summaries: REFLEX judge instead of lexical overlap

`capstone.training.judge_summaries` scores every summary with
`deepseek-v4-flash` (groundedness, coverage, conciseness, 1–5; cached in
`data/teacher/judged/summary-judge-deepseek-v4-flash/summary_judgments.jsonl`).
The new `summary_judge` filter keeps a summary when groundedness ≥ 4,
coverage ≥ 3 and lexical grounding ≥ 0.3. The last condition guards against
a lenient judge; an unjudged summary is dropped.

| | count of 344 |
|---|---:|
| judge groundedness 5 / 4 / 3 / 2 | 262 / 61 / 15 / 6 |
| kept by lexical grounding ≥ 0.55 (old) | 77 |
| kept by `summary_judge` | **305** |
| dropped: judge groundedness < 4 | 21 |
| dropped: lexical grounding < 0.3 | 18 |

**Is the judge just lenient?** Calibration (`judge_summaries --calibrate 20`,
`calibration.json` in the cache dir): one fabricated but plausible claim (a
failed disk controller on a named host, a count of login failures, a restart
time) was appended to 20 summaries the judge had scored 5. All 20 dropped to
groundedness 1 or 2, so **0 of 20 would pass**. Spot checks of summaries
with low lexical grounding but judge score 5 found accurate paraphrases,
e.g. "the kernel on host combo repeatedly invoked the Out of Memory killer …
primarily httpd" over a window of `Out of Memory: Killed process … (httpd)`
lines, which the word-overlap metric scored 0.30.

Kept summaries now cover 11 systems: Apache 51, Zookeeper 44, BGL 42,
Linux 41, Proxifier 38, Mac 36, HDFS 32, HealthApp 17, and 5 from three
other systems.

### 9.3 Two scoring bugs

- **SQL answers with several rows were always rejected.** Gold answers are
  stored in JSONL, where `run_sql`'s row tuples come back as lists, and
  `(1998,) != [1998]`. All 7 "SQL answer mismatch" drops in §6 were correct
  queries of the "list the LineIds …" type. `nl2query.answers_equal`
  compares JSON-canonical forms and is used by the filter, the ablation proxy
  and the evaluation runner (`eval/runner.py`). On the eval set the gold
  answers are not round-tripped through JSON, so earlier evaluation scores
  were not affected. Raw teacher SQL correctness: 0.84 → **0.97**.
- **Near-duplicates across labels.** The trigram near-duplicate check hashes
  `input|answer`. For anomaly and RCA the one-word answer is lost in the
  input's trigrams, so a corrected answer for a line counted as a duplicate
  of the wrong one. Anomaly and RCA traces are now compared within one label
  only. Effect on v1+v2 alone: 838 → 845 kept.

### 9.4 Re-asking the teacher (self-consistency)

`capstone.training.resample` re-asks the teacher, with the same prompt and
decoding, on traces whose answer contradicts the public label. Each re-ask is
a separate trace (`<id>#r<j>`, `meta.source_meta.resample_of`), and the
ordinary filters decide what survives.

The first 25 anomaly re-asks agreed with the public label once, so the run
was capped at 40 disagreements per task × 2 re-asks (160 calls) instead of
all 408 × 2.

| | originals | 0 of 2 re-asks correct | 1 of 2 | 2 of 2 |
|---|---:|---:|---:|---:|
| anomaly (all GT normal, teacher said abnormal) | 40 | 35 | 5 | 0 |
| rca | 40 | 35 | 4 | 1 |

11 of 160 re-asks (7%) were correct. **The teacher's errors are systematic,
not sampling noise**: asked again, it repeats the wrong answer. 9 correct
re-asks survive filtering. Re-asking does not pay off here; using the
public answer (§9.6) recovers the same instances for free. The run and its
`resample_consistency.json` are kept as evidence.

### 9.5 nl2query grammar v2

`nl2query._extended_questions` adds 12 question types after the v1 ones:
most frequent template, top-3 templates with counts, templates seen exactly
once, counts per level, distinct templates per level, level ratio, counts in
the first 100 lines, NOT LIKE, first timestamp of a keyword, OR of two
keywords, last 3 LineIds of a template, template of a given line. Every draw
uses the seeded RNG. Appending after the v1 types keeps the v1/v2 instance
ids and the 4-per-dataset evaluation questions unchanged.

The pool grows from 98 to 266 questions, but the cross-run cap of two per
masked input left **85 new** ones: several new questions have identical
text and SQL in every dataset, and are the same training example. The
teacher answered 82 of 85 correctly. Kept nl2query traces: 48 → **127**.

### 9.6 Repairing wrong answers instead of dropping them

- **SFT relabel** (`sft_data --relabel-tasks anomaly,parsing,rca`): a
  teacher answer that contradicts the public answer is replaced by the
  public label, Loghub-2.0 template or BGL fault type. The teacher's
  confidence and reason are dropped, because they argued for the other
  answer. The default stays `anomaly`, as the W4–5 runs used. A re-asked
  trace that passed the filters counts as its original instance, so no
  instance appears twice.
- **Teacher-error DPO pairs** (`dpo_pairs --teacher-errors`): chosen = public
  answer, rejected = the teacher's own wrong reply. These are off-policy
  negatives, confidently stated errors from a stronger model, alongside the
  on-policy student failures from `mine`. In `run_post_training.sh`,
  `TEACHER_PAIRS=1` appends them to the mined pairs.
- **Balancing** (`sft_data --max-per-shape N`, `--task-caps task=N,…`): caps
  train examples per masked input shape and per task.

### 9.7 Pooled ablation (v1 + v2 + v3, 2,734 traces)

Output: `outputs/filter_ablation/filter-ablation-v3-qwen3.8-flash-next/`.

| strategy | kept | GT agree | exec agree | lexical grounding | judge grounded (1–5) |
|---|---:|---:|---:|---:|---:|
| volume_all | 2734 | 0.539 | 0.972 | 0.472 | 4.68 |
| schema_dedup | 1948 | 0.492 | 0.962 | 0.472 | 4.68 |
| compatibility | 928 | 1.000 | 1.000 | 0.631 | 4.71 |
| volume_matched_random (k=928) | 928 | 0.544 | 0.986 | 0.467 | 4.74 |
| **compatibility_judge** | **1156** | **1.000** | **1.000** | 0.487 | **4.81** |
| volume_matched_random_judge (k=1156) | 1156 | 0.526 | 0.973 | 0.479 | 4.69 |
| compatibility_judge_style | 1154 | 1.000 | 1.000 | 0.487 | 4.81 |

Style divergence is below 0.005 for every strategy with the new reference,
so it is not tabulated. The `*_style` strategies differ from their bases by
2 traces.

Kept per task:

| task | raw | schema+dedup | compatibility | compatibility_judge |
|---|---:|---:|---:|---:|
| parsing | 800 | 641 | 314 | 314 |
| rca | 530 | 349 | 169 | 169 |
| nl2query | 180 | 132 | 127 | 127 |
| anomaly | 880 | 482 | 241 | 241 |
| summary | 344 | 344 | 77 | **305** |
| **total** | **2734** | **1948** | **928** | **1156** |

Since the start of this report the filtered set has grown from 307 (v1) to
838 (v1+v2) to **1,156** traces. Summaries grew 7 → 77 → 305, nl2query
33 → 48 → 127, and anomaly 21 → 236 → 241.

Drop reasons (`compatibility_judge`): exact duplicates 645, near-duplicates
141, label disagreement 421, template disagreement 327, judge ungrounded 21,
lexical floor 18, SQL answer mismatch 4, invalid label 1.

### 9.8 SFT and DPO previews

Built from the v3 ablation output with `sft_data` (val 5%, anomaly ratio
1.5, relabel pool = `filtered/schema_dedup`) and `dpo_pairs --teacher-errors`.
These are previews of what the W4–5 pipeline would train on; nothing was
trained here.

| SFT set | train | val | relabeled from public answer | train per task (parsing / rca / anomaly / summary / nl2query) |
|---|---:|---:|---:|---|
| `compatibility`, relabel anomaly (current default) | 900 | 62 | 236 | 304 / 158 / 243 / 75 / 120 |
| `compatibility_judge`, relabel anomaly+parsing+rca | **1592** | 88 | 726 | 620 / 315 / 243 / 294 / 120 |
| same, `--max-per-shape 3` | 1479 | 88 | 726 | 579 / 295 / 205 / 280 / 120 |

Teacher-error DPO pairs from the same pool: **748** (anomaly 241, parsing
327, rca 180). RCA has more pairs than relabeled RCA examples because a
wrong re-ask is a second rejected answer for the same prompt.

**Recommendation for the next W4–5 round:**

```bash
ABLATION=outputs/filter_ablation/filter-ablation-v3-qwen3.8-flash-next \
STRATEGY=compatibility_judge RELABEL_TASKS=anomaly,parsing,rca \
MAX_PER_SHAPE=3 TEACHER_PAIRS=1 ./scripts/run_post_training.sh
```

One caution: relabelled examples make up almost half of this set (726 of
about 1,600). They are public labels, not teacher outputs, so the set is
partly plain supervised data. That is the honest way to describe a student
trained on it, and an SFT run with and without `RELABEL_TASKS` is the direct
test of whether the repaired examples help.

### 9.9 Reproducing v3

```bash
# teacher runs (resumable)
.venv/bin/python -m capstone.training.generate --config configs/teacher_generation_v3_nl2query.yaml
.venv/bin/python -m capstone.training.resample --config configs/teacher_resample_v3.yaml
# summary judgments + hallucination calibration (judge = CAPSTONE_JUDGE_MODEL)
.venv/bin/python -m capstone.training.judge_summaries \
    --raw-dir data/teacher/raw/teacher-v1-qwen3.8-flash-next \
    --raw-dir data/teacher/raw/teacher-v2-qwen3.8-flash-next \
    --out data/teacher/judged/summary-judge-deepseek-v4-flash/summary_judgments.jsonl --calibrate 20
# pooled ablation (raw_dirs, summary_judgments and thresholds in configs/filter_ablations.yaml)
./scripts/run_filter_ablations.sh
```
