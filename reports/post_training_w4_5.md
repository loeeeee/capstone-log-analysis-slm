# Post-training: LoRA SFT and failure-mined DPO (W4–5)

**Status:** results on Qwen2.5-1.5B/3B-Instruct, trained on the v1 teacher batch plus an
anomaly top-up (§3), then on v1+v2 with the style-score fix and header-wrap augmentation
(§4), then re-scored with corrected LogEval inputs (§5). **§5 supersedes the LogEval
numbers in §3–4.** Recommended student: 3B SFT, v1+v2, header-wrap (§5).
**Date:** 2026-12-02 · **Compute:** ACCRE, 1 × RTX A6000 per run · **Workstream:** post-training.

> **Superseded for selection (2026-12-08).** The W6 seed runs reused the §2/§3 recipe (v1 + anomaly
> top-up, `bal`), not the v1+v2 header-wrap set recommended in §5. Three seeds selected 3B SFT+DPO:
> see `reports/toolchain_w5_7.md` §11 and `reports/final/final_report.md`.

## 1. Takeaways

1. **SFT on filtered teacher data helps parsing and NL→SQL a lot.** Parsing accuracy roughly
   doubles at both sizes. That includes Loghub-2.0 held-out lines, never seen in training
   (0.25–0.30 → 0.54–0.64). SQL execution accuracy goes from 0.68–0.89 to 0.96–0.98.
2. **Anomaly detection depends on the label mix, but line-level F1 overstates it** (see §4). At 4:1 normal:abnormal, the 3B student
   learns to say "normal": it finds 27/143 abnormal lines. Capping at 1.5:1 raises anomaly
   F1 from 0.22 to **0.63** (MCC 0.64): it finds 126/143 with 130 false alarms in 3,857
   normal lines. The base model flags 2,281 normal lines to find them all.
3. **DPO adds nothing yet.**
   - At lr 5e-6 × 1 epoch it did not move (loss stayed at ln 2).
   - At 5e-5 × 3 epochs it collapsed: every anomaly line was called "normal", and parsing
     emitted generic templates.
   - With pair balancing and an SFT term on the chosen answer, it is stable but neutral
     (±0.04 on every metric).
   - We have 150–200 usable pairs. The pool is too small and too easy for the SFT model to
     give a preference signal.
4. **Diagnosis and summary aren't learned yet.**
   - Summary has 7 training examples, and ROUGE-L stays at ~0.11.
   - Diagnosis accuracy moves between 0.20 and 0.48 across near-identical 1.5B runs. This is
     not explained by the rca training data: the ablation without it scores 0.21.
   - Treat diagnosis differences under ~0.2 on this 300-item sample as noise.

## 2. Setup

| Piece | Choice |
|---|---|
| Teacher data | `teacher-v1-qwen3.8-flash-next` (1,174 traces) + `…-anomaly-distinct` top-up (288: all 88 distinct abnormal BGL message shapes + 200 normal) |
| Filter | `compatibility_style` (schema, label validity, dedup, label/parser/executable agreement, grounding, style, length): 501 of 1,462 kept |
| Anomaly labels | Where the teacher disagrees with the public BGL label, train on the public label with no confidence/reason (178 traces). Then cap normal at 1.5 × abnormal in train (`--anomaly-ratio 1.5`) |
| SFT set | 431 train / 36 val. Train mix: parsing 120, anomaly 195 (78 abnormal / 117 normal), rca 78, nl2query 32, summary 6 |
| SFT | LoRA r16/α32 all-linear, 3 epochs, lr 2e-4, bf16, completion-only loss (TRL 1.19) |
| DPO pairs | Sample the SFT model 6× (T 0.8) per verified prompt. Each sample that fails a filter check becomes *rejected*; the teacher answer (or public label) is *chosen*. Cap 2 pairs per prompt and anomaly chosen labels at 1.5:1 |
| DPO | LoRA on the merged SFT model, sigmoid + SFT loss, β 0.1, lr 1e-5, 2 epochs |
| Eval | LogEval EN zero-shot: parsing/diagnosis 300, summary 200, anomaly **all 4,000** (143 abnormal). Loghub-2.0 held-out parsing (300). nl2query executable bench (56). Greedy, batched |

The anomaly evaluation uses the full set because a 300-item sample holds about 10
abnormal lines, so one prediction moves F1 by ~0.1.

## 3. Results

Parsing accuracy (PA) is exact template match. Anomaly F1 and MCC are on the 4,000-line
LogEval set. TP / FP are abnormal lines found / normal lines flagged.

| Model | LogEval PA | Loghub-2.0 PA | Anom F1 | Anom MCC | TP / FP | Diag acc | ROUGE-L | SQL exec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B base | 0.22 | 0.30 | 0.11 | 0.10 | 83 / 1273 | 0.48 | 0.10 | 0.68 |
| 1.5B SFT, 4:1 anomaly mix | 0.55 | 0.58 | 0.36 | 0.34 | 47 / 70 | 0.20 | 0.11 | 0.96 |
| 1.5B SFT, 1.5:1 | 0.51 | 0.54 | 0.34 | 0.31 | 53 / 116 | 0.39 | 0.11 | 0.98 |
| 1.5B SFT 1.5:1 + DPO | 0.52 | 0.57 | 0.34 | 0.31 | 52 / 112 | 0.39 | 0.10 | 0.98 |
| 1.5B SFT 1.5:1, no rca data | 0.47 | 0.53 | 0.08 | 0.04 | 53 / 1099 | 0.21 | 0.11 | 0.98 |
| 3B base | 0.36 | 0.25 | 0.11 | 0.16 | 143 / 2281 | 0.25 | 0.12 | 0.89 |
| 3B SFT, 4:1 | 0.76 | 0.62 | 0.22 | 0.20 | 27 / 71 | 0.26 | 0.11 | 0.95 |
| **3B SFT, 1.5:1** | **0.79** | **0.64** | **0.63** | **0.64** | 126 / 130 | 0.28 | 0.11 | 0.96 |
| 3B SFT 1.5:1 + DPO | 0.79 | 0.64 | 0.59 | 0.59 | 111 / 120 | 0.28 | 0.11 | 0.93 |

DPO runs that failed:

| Run | Pairs | Result |
|---|---:|---|
| lr 5e-6, 1 epoch, 2 samples/prompt | 114 (1.5B) / 73 (3B) | Loss 0.691: no change from SFT |
| lr 5e-5, 3 epochs, 6 samples, unbalanced | 399 / 320 | 87–92% of anomaly pairs chose "normal". Both models answer "normal" to all 4,000 lines. LogEval PA falls to 0.08 (1.5B) / 0.22 (3B) |

The collapsed runs remain on disk as `dpo-v1-*-bal`; the stable runs are `dpo-v1-*-bal-r2`.

## 4. v1 + v2 rerun

Same recipe on v1 + v2 + the anomaly top-up, filtered with the style-score fix: 857 traces
kept, SFT set 710 train / 62 val (parsing 164, anomaly 273, rca 152, summary 75, nl2query
46). The header-wrap variant adds a copy of 30% of the train parsing examples (53) with the
line placed under a header on its own line (`log entry:`, `log:`, `input:` …), same target.

**Why header-wrap.** LogEval inputs arrive as `\nlog entry:\n<line>`. In task-prompt mode
the eval puts that whole string where our prompt says "raw log line … treat any prefix as
part of the line", so the model may copy `log entry:` into the template. The v1+v2 models,
trained on more prefixed lines, did so on 97–128 of 300 items; with the header removed they
scored 0.56–0.82. Header-wrap brings this to 0 of 300. (The training pools strip that
header; the eval does not. Stripping it in the eval adapter would affect every row,
including the base models, and has not been done.)

All rows (anomaly on all 4,000 lines; *msg types* scores each distinct message shape once,
averaging the prediction over its repeats):

| Model | LogEval PA | Loghub-2.0 PA | Anom F1 (lines) | Anom MCC | TP / FP | Anom F1 (msg types) | Diag acc | ROUGE-L | SQL exec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5B base | 0.22 | 0.30 | 0.11 | 0.10 | 83 / 1273 | 0.22 | 0.48 | 0.10 | 0.68 |
| 1.5B SFT v1 | 0.51 | 0.54 | 0.34 | 0.31 | 53 / 116 | 0.32 | 0.39 | 0.11 | 0.98 |
| 1.5B SFT v1 + DPO | 0.52 | 0.57 | 0.34 | 0.31 | 52 / 112 | 0.33 | 0.39 | 0.10 | 0.98 |
| 1.5B SFT v1+v2 | 0.33 | 0.62 | 0.33 | 0.31 | 53 / 121 | 0.36 | 0.34 | 0.11 | 0.96 |
| 1.5B SFT v1+v2 + DPO | 0.50 | 0.66 | 0.35 | 0.33 | 50 / 89 | 0.36 | 0.34 | 0.11 | 0.96 |
| 1.5B SFT v1+v2, header-wrap | 0.60 | 0.58 | 0.31 | 0.28 | 53 / 146 | 0.34 | 0.24 | 0.10 | 0.93 |
| 1.5B SFT v1+v2, header-wrap + DPO | 0.71 | 0.65 | 0.18 | 0.21 | 17 / 24 | 0.26 | 0.23 | 0.10 | 0.96 |
| 3B base | 0.36 | 0.25 | 0.11 | 0.16 | 143 / 2281 | 0.09 | 0.25 | 0.12 | 0.89 |
| 3B SFT v1 | 0.79 | 0.64 | 0.63 | 0.64 | 126 / 130 | 0.21 | 0.28 | 0.11 | 0.96 |
| 3B SFT v1 + DPO | 0.79 | 0.64 | 0.59 | 0.59 | 111 / 120 | 0.20 | 0.28 | 0.11 | 0.93 |
| 3B SFT v1+v2 | 0.48 | 0.61 | 0.54 | 0.54 | 104 / 138 | 0.22 | 0.28 | 0.12 | 0.98 |
| 3B SFT v1+v2 + DPO | 0.48 | 0.65 | 0.54 | 0.54 | 103 / 135 | 0.22 | 0.27 | 0.12 | 0.96 |
| 3B SFT v1+v2, header-wrap | 0.82 | 0.65 | 0.22 | 0.25 | 98 / 651 | 0.20 | 0.28 | 0.12 | 0.95 |
| 3B SFT v1+v2, header-wrap + DPO | 0.71 | 0.66 | 0.26 | 0.28 | 95 / 491 | 0.20 | 0.28 | 0.12 | 0.95 |

Findings:

1. **Header-wrap fixes parsing.** 3B SFT reaches **0.82** LogEval PA and 0.65 Loghub-2.0 PA,
   the best so far; 1.5B goes to 0.60 / 0.58 (0.71 / 0.65 after DPO).
2. **The anomaly set is dominated by a few messages.** Its 4,000 lines hold only 613 distinct
   message shapes (595 normal, 18 abnormal). Three normal shapes (`generating core.#`,
   NTP `synchronized to …`, and Thunderbird `data_thread() got not answer …`) cover about
   half the lines. The 3B header-wrap model's extra 521 false alarms are almost entirely
   one of them (513 lines). Scored per message shape, every 3B variant sits at 0.20–0.22
   and every 1.5B variant at 0.26–0.36. The 0.63 line-level F1 in §3 mostly reflects
   getting those few frequent shapes right, not better detection. Report both scores.
3. **DPO is mixed.** It raises 1.5B parsing (0.60 → 0.71) but lowers 3B (0.82 → 0.71), and
   it lowers 1.5B anomaly recall (53 → 17 abnormal lines found). Still a small-pair regime.
4. **Diagnosis and summary are unchanged.** Summary ROUGE-L stays at 0.10–0.12 even with
   75 training examples, which points to a style mismatch with LogEval's references, not
   a lack of data. 1.5B diagnosis falls from 0.34 to 0.24 with header-wrap; this is inside
   the noise band from §1, but worth a repeat run.

## 5. Corrected LogEval inputs and per-template scores

**The eval bug.** In task-prompt mode the eval filled our prompt with LogEval's input
verbatim: `\nlog entry:\n<line>` for parsing, anomaly and diagnosis, and for summary
`\nlog:\n['l1', 'l2', …]`, a Python list literal shown as one line (and counted as
"1 line"). Training never shows either wrapper. `eval.predictors.task_input` now drops the
header and turns the list into one line per entry, as the training pools do. The harness
mode (LogEval's own instruction) still gets the input verbatim. Every model was
re-evaluated on LogEval (runs suffixed `-hdrfix`); Loghub-2.0 and nl2query inputs are
unaffected, so those columns are unchanged.

**Small, repetitive samples.** The 300-line parsing sample holds 60 distinct templates, and
three of them (`data_thread() got not answer …`, `generating core.<*>`,
`synchronized to <*>, stratum <*>`) cover 164 lines. One model changing its answer on one
of those moves line-level PA by up to 0.2: the 3B header-wrap model's whole drop from 0.82
to 0.70 is the `synchronized to` template (37 lines). The anomaly set has the same
structure (§4). Per-template PA scores each distinct GT template once.

| Model | LogEval PA old → new | Anom F1 lines old → new | TP / FP new | Anom F1 msg types old → new | Diag old → new | ROUGE-L old → new | Loghub PA |
|---|---|---|---|---|---|---|---:|
| 1.5B base | 0.22 → **0.13** | 0.11 → 0.18 | 143 / 1306 | 0.22 → 0.22 | 0.48 → 0.50 | 0.10 → 0.10 | 0.30 |
| 1.5B SFT v1 | 0.51 → **0.55** | 0.34 → 0.29 | 53 / 175 | 0.32 → 0.29 | 0.39 → 0.41 | 0.11 → 0.10 | 0.54 |
| 1.5B SFT v1 + DPO | 0.52 → **0.58** | 0.34 → 0.32 | 53 / 133 | 0.33 → 0.31 | 0.39 → 0.41 | 0.10 → 0.10 | 0.57 |
| 1.5B SFT v1+v2 | 0.33 → **0.55** | 0.33 → 0.09 | 53 / 975 | 0.36 → 0.30 | 0.34 → 0.39 | 0.11 → 0.11 | 0.62 |
| 1.5B SFT v1+v2 + DPO | 0.50 → **0.62** | 0.35 → 0.21 | 53 / 309 | 0.36 → 0.33 | 0.34 → 0.36 | 0.11 → 0.11 | 0.66 |
| 1.5B SFT v1+v2, header-wrap | 0.60 → **0.61** | 0.31 → 0.09 | 53 / 1020 | 0.34 → 0.30 | 0.24 → 0.45 | 0.10 → 0.10 | 0.58 |
| 1.5B SFT v1+v2, header-wrap + DPO | 0.71 → **0.64** | 0.18 → 0.22 | 25 / 56 | 0.26 → 0.21 | 0.23 → 0.45 | 0.10 → 0.11 | 0.65 |
| 3B base | 0.36 → **0.30** | 0.11 → 0.10 | 143 / 2510 | 0.09 → 0.10 | 0.25 → 0.26 | 0.12 → 0.11 | 0.25 |
| 3B SFT v1 | 0.79 → **0.77** | 0.63 → 0.20 | 122 / 951 | 0.21 → 0.23 | 0.28 → 0.28 | 0.11 → 0.11 | 0.64 |
| 3B SFT v1 + DPO | 0.79 → **0.69** | 0.59 → 0.14 | 73 / 822 | 0.20 → 0.23 | 0.28 → 0.28 | 0.11 → 0.11 | 0.64 |
| 3B SFT v1+v2 | 0.48 → **0.80** | 0.54 → 0.17 | 49 / 381 | 0.22 → 0.25 | 0.28 → 0.28 | 0.12 → 0.12 | 0.61 |
| 3B SFT v1+v2 + DPO | 0.48 → **0.83** | 0.54 → 0.29 | 48 / 135 | 0.22 → 0.24 | 0.27 → 0.28 | 0.12 → 0.12 | 0.65 |
| 3B SFT v1+v2, header-wrap | 0.82 → **0.70** | 0.22 → 0.18 | 112 / 959 | 0.20 → 0.29 | 0.28 → 0.29 | 0.12 → 0.12 | 0.65 |
| 3B SFT v1+v2, header-wrap + DPO | 0.71 → **0.70** | 0.26 → 0.18 | 109 / 958 | 0.20 → 0.25 | 0.28 → 0.30 | 0.12 → 0.12 | 0.66 |

LogEval parsing sample: 300 lines, 60 distinct templates; top 3 = 164 lines: [('data_thread() got not answer from any [<', 68), ('generating core.<*>', 57), ('synchronized to <*>, stratum <*>', 39)]

| Model | PA lines old → new | PA per template old → new |
|---|---|---|
| 1.5B base | 0.22 → 0.13 | 0.22 → **0.20** |
| 1.5B SFT v1 | 0.51 → 0.55 | 0.42 → **0.50** |
| 1.5B SFT v1 + DPO | 0.52 → 0.58 | 0.42 → **0.52** |
| 1.5B SFT v1+v2 | 0.33 → 0.55 | 0.25 → **0.47** |
| 1.5B SFT v1+v2 + DPO | 0.50 → 0.62 | 0.27 → **0.53** |
| 1.5B SFT v1+v2, header-wrap | 0.60 → 0.61 | 0.50 → **0.55** |
| 1.5B SFT v1+v2, header-wrap + DPO | 0.71 → 0.64 | 0.59 → **0.54** |
| 3B base | 0.36 → 0.30 | 0.22 → **0.23** |
| 3B SFT v1 | 0.79 → 0.77 | 0.54 → **0.58** |
| 3B SFT v1 + DPO | 0.79 → 0.69 | 0.54 → **0.58** |
| 3B SFT v1+v2 | 0.48 → 0.80 | 0.39 → **0.57** |
| 3B SFT v1+v2 + DPO | 0.48 → 0.83 | 0.38 → **0.60** |
| 3B SFT v1+v2, header-wrap | 0.82 → 0.70 | 0.60 → **0.58** |
| 3B SFT v1+v2, header-wrap + DPO | 0.71 → 0.70 | 0.58 → **0.58** |

Findings:

1. **SFT is the only effect clearly above noise.** Per template, LogEval PA goes from about
   0.2 (base) to 0.47–0.55 (1.5B) and 0.57–0.60 (3B), consistent with Loghub-2.0 held-out
   PA (0.25–0.30 → 0.54–0.66).
2. **v1+v2, header-wrap and DPO cannot be told apart** on LogEval: the 3B variants span
   0.57–0.60 per template. The large swings in §3–4 came from the input bug and from a
   few repeated templates.
3. **Anomaly line-level F1 is not a usable comparison.** It swings 0.14–0.63 between
   runs that differ by one or two frequent messages. Per message type, every SFT model
   is at 0.21–0.33.
4. **Summary is a style mismatch, not an input problem.** ROUGE-L stays at 0.10–0.12 after
   the fix. LogEval's references are short phrases (e.g. "Error creating node map from
   file;"), while our teacher writes 2–3 sentence summaries.
5. **Recommendation.** 3B SFT on v1+v2 with header-wrap: no worse than the other 3B
   variants, the best Loghub-2.0 PA (0.65), and robust to wrapped input. Skip DPO until
   the pair pool is larger.

## 6. Caveats

- **Anomaly evaluation is in-distribution.** LogEval's anomaly set is BGL. The training
  pool excludes LogEval lines by exact content, but the top-up covers every abnormal BGL
  message shape. The anomaly score therefore measures recognising known BGL alert types,
  not unseen ones.
- **One seed per configuration.** The diagnosis spread above suggests a ±0.1–0.2 band on
  the smaller LogEval tasks. Differences inside it need repeat runs before they count.
- Batched and unbatched greedy decoding agreed on a 12-item check, but bf16 can break
  rare ties differently. All rows above were scored batched (base nl2query: 0.71
  unbatched vs 0.68 batched).

- **Style-filter fix (after these runs).** The per-trace style score compared one answer
  with pool-level statistics (longest GT template, type/token ratio). Those drift as runs
  are pooled: adding v2 rejected 78 of the 124 v1 parsing traces kept here, unchanged.
  The score now ignores both. On v1 alone it keeps 145 parsing traces instead of 124, so
  the rows above trained on about 20 fewer parsing examples than the fixed filter allows.

## 7. Next

1. Score LogEval per template / per message type by default (or deduplicate the sample),
   and use 3 seeds before comparing variants.
2. DPO: mine from a larger and harder pool. Candidates:
   - the `schema_dedup` pool, verified against ground truth;
   - the Loghub-2.0 train-side parsing lines.
   Only revisit the schedule once there are ≥1k pairs.
3. Anomaly: report shape-level F1 next to line-level F1, and add held-out abnormal shapes
   so the score measures detection rather than recall of known BGL alert types.
4. Diagnosis: 3 seeds per configuration before drawing conclusions. The rca pool's
   fault vocabulary (BGL categories) differs from LogEval's hardware-fault labels.

## 8. Reproduce

```bash
# local: filter, build the SFT set, stage to ACCRE (2FA master connection open; see docs/accre §12)
python -m capstone.training.ablate --raw-dir <raw run dir(s)> --out-dir outputs/filter_ablation/filter-ablation-v1
ABLATION=outputs/filter_ablation/filter-ablation-v2-plus-anomaly VARIANT=v2-wrap STAGES=sft_data ./scripts/run_post_training.sh
./scripts/accre/sync.sh push
# ACCRE: full pipeline per base model (about 40 min for 1.5B, 70 min for 3B)
sbatch --export=ALL,VARIANT=v2-wrap,ABLATION=outputs/filter_ablation/filter-ablation-v2-plus-anomaly,STAGES='sft eval_base eval_sft mine dpo eval_dpo' scripts/accre/post_training.slurm
sbatch --export=ALL,VARIANT=v2-wrap,ABLATION=outputs/filter_ablation/filter-ablation-v2-plus-anomaly,STAGES='sft eval_base eval_sft mine dpo eval_dpo',BASE=Qwen/Qwen2.5-3B-Instruct scripts/accre/post_training.slurm
./scripts/accre/sync.sh pull
```
