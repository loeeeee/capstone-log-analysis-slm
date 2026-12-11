---
title: "Distilling and Preference-Aligning a Local Small Language Model for End-to-End Log Analysis"
subtitle: "Capstone final report"
author: "[@loeeeee](https://github.com/loeeeee) (post-training) · [@ekkkasumi](https://github.com/ekkkasumi) (toolchain and evaluation)"
date: "December 2026"
---

## Abstract

We distilled a hosted teacher model into Qwen2.5-1.5B and 3B students that cover five log-analysis
tasks: template parsing, anomaly detection, fault diagnosis, incident summarization and
natural-language-to-SQL. The students use LoRA supervised fine-tuning (SFT) on
compatibility-filtered teacher data, followed by preference optimization: DPO on mined failures,
and GRPO as an ablation. We selected the model with a pre-registered rule over three seeds, and
deployed it on CPU through llama.cpp behind a FastAPI service with an injection guard.

**SFT is the main gain.** The 3B composite rises from 0.30 to 0.56. Parsing accuracy roughly
doubles, including on Loghub-2.0 lines (0.25 → 0.64; a later check found that some of those
held-out lines also appear in training, §5), and SQL execution accuracy reaches 0.96.
**Preference optimization adds little.** The selected 3B SFT+DPO leads 3B SFT by 0.009, and that
lead comes from one of three seeds. GRPO reaches a third of DPO's gain. Scaling the same recipe
to 7B adds 0.027 composite, almost all of it on parsing, and DPO adds only 0.003 there.

The deployed model, 3B SFT+DPO at q8_0, finds every gold alert in raw BGL logs on CPU (line
F1 0.72). Run on a live BGL stream, it keeps up with the log's real rate but falls behind
during bursts. Its plain 4-bit build is broken. A 4-bit build quantized with an importance
matrix (imatrix) restores benchmark quality but finds only 37% of alerts. The model also has
weak spots:

- Stated confidence is badly calibrated.
- DPO may lower summary groundedness. When all models are judged in one run, the drop's CI
  crosses zero, and 53 summary-targeted DPO pairs did not restore it.
- The model follows injected instructions. The guard now stops every attack its scanner can
  see, diagnosis included. A paraphrased attack written to evade the scanner still works.

## 1. Problem and gap analysis

Logs are private, voluminous and repetitive, so they suit a small local model better than
per-line calls to a hosted LLM. Parsing (Drain, LILAC, EFParser, MicLog), single-task anomaly
detection, small-model RCA (eARCO, TriCalRAG) and the benchmarks (Loghub-2.0, LogEval, OpenRCA,
REFLEX, LogInject) already exist. We adopted them and aimed the project at six open gaps from the
proposal (§2):

| Gap | Question | Outcome |
|---|---------|---------------|
| G1 | Can one 1.5–3B model do all five tasks? | Yes for parsing, SQL and in-domain anomaly detection; not for diagnosis, even at 7B (§3.1, §3.6). No single-task comparison was run. |
| G2 | Does preference optimization help on log tasks? | Barely, at 100–190 pairs, and less at 7B (§3.2, §3.6). |
| G3 | Does teacher-data filtering matter? | Yes: against volume-matched random, agreement with ground truth rises from 0.57 to 1.00 (§3.1). On-policy distillation was not run. |
| G4 | Are answers grounded and calibrated? | Not calibrated. DPO may cost summary groundedness; summary-targeted pairs did not fix it (§3.3). |
| G5 | What does CPU deployment cost? | 3.3 GB at 8-bit; 4–8 minutes per 100 lines in batch. On a live stream it keeps up with BGL's real rate, with minutes of lag (§3.5). |
| G6 | Is the model robust to prompt injection? | Not without the guard. With the guard, only the scanner-evading paraphrase gets through, on anomaly and diagnosis (§3.4). |

Adopted components were reproduced, not claimed. Drain, run through the Loghub-2.0 authors'
harness, matches 53 of 56 published metric cells. The three that differ are on HDFS, and we
traced them to a preprocessing-config drift.

## 2. Methods

**Data.** Two leakage controls were frozen before any training: a 20% held-out split of every
Loghub-2.0 stream, and exclusion of every line that appears in LogEval. The teacher was
`qwen3.8-flash-next`, an internal model served through a LiteLLM gateway, using one versioned
prompt pack. It produced 2,734 traces, each tagged as machine-generated.

Filters check the JSON schema and remove duplicates. They also require agreement with public
labels, SQL that returns the gold answer, and grounded summaries. Summary grounding is judged by
REFLEX on a second model, `deepseek-v4-flash`.

Every model here trained on the v1 batch plus an anomaly top-up covering all 88 abnormal BGL
message shapes. Anomaly targets use the public label, with normal:abnormal capped at 1.5:1. That
gives 431 training examples.

**Training.** All training is LoRA with TRL and peft in bf16. The W4 runs and the 7B scale-up ran
on ACCRE A6000s; the W6 seed runs and the follow-up ablations ran on an RX 7900 XT.

- **SFT:** r16/α32 on all linear layers, 3 epochs, learning rate 2e-4.
- **DPO:** we sample the SFT model 6 times per prompt. A sample that fails a filter check becomes
  *rejected*; the teacher answer or public label is *chosen*. This yields 101–190 pairs.
  Training adds an SFT term, with β 0.1, learning rate 1e-5 and 2 epochs.
- **GRPO:** one epoch over 760 prompts, with verifiable rewards (exact template, label match, SQL
  execution, format).

**Evaluation.** All models go through one harness:

- **LogEval** (English, zero-shot): parsing and diagnosis on 300 items, summaries on 200, anomaly
  on all 4,000 lines.
- **Held-out sets:** 300 Loghub-2.0 parsing lines, and a 56-question SQL set with executable gold
  answers.

**Selection.** The composite is the unweighted mean of LogEval PA, Loghub-2.0 PA, anomaly F1,
diagnosis accuracy and SQL execution accuracy. ROUGE-L gets weight 0, since every model scores
about 0.11. Confidence intervals come from a 2,000-draw paired bootstrap over items, with seeds
averaged inside each draw. The pre-registered rule picks the cheapest candidate whose gap to the
best has a 95% CI reaching 0.

**Service.** The pipeline parses with Drain, makes one anomaly call per distinct template, opens
incident windows around abnormal lines, and writes a summary, a diagnosis and similar past
incidents for each window. Each finding is *accepted*, *abstained* (confidence below 0.5) or
*rejected* (failed validation). The injection guard has three cumulative levels: **none** (the
trained prompt alone); **isolate** (log text in a nonce-tagged block, chat-template tokens
neutralized); and **full** (adds output validation, abstention, and a pattern scanner). Under
**full**, a scanner-flagged line is marked abnormal for review. A diagnosis of a window that
holds a flagged line is withheld: no fault is given, and the finding is flagged. The diagnosis
rule was added after the first injection run (§3.4).

## 3. Results

### 3.1 Distillation and SFT

**Filtering matters more than volume.** Before filtering, the teacher's agreement with public
ground truth was 0.60 on parsing templates, 0.58 on fault types and 0.53 on anomaly labels. On
anomaly, it called 93% of normal BGL lines abnormal. Against the same number of traces chosen at
random, the filters raise agreement with ground truth from 0.57 to 1.00, SQL correctness from
0.83 to 1.00, and summary grounding from 0.46 to 0.62.

![Held-out scores by candidate, averaged over three seeds (base models and GRPO: one run), with 95%
paired-bootstrap CIs. SFT moves parsing and SQL far above base; DPO and GRPO move only anomaly
F1.](../figures/fig1_selection.png)

| Candidate | LogEval PA | Loghub PA | Anom. F1 | Diag. | SQL | Comp. | Δ to best [95% CI] |
|------------------------|-----|-----|-----|-----|-----|--------|------------------------|
| 1.5B base | 0.22 | 0.30 | 0.11 | 0.48 | 0.52 | 0.324 | −0.242 |
| 1.5B SFT | 0.48 | 0.54 | 0.19 | 0.40 | 0.95 | 0.514 | −0.051 [−0.070, −0.033] |
| 1.5B SFT+DPO | 0.51 | 0.56 | 0.22 | 0.42 | 0.96 | 0.531 | −0.035 [−0.054, −0.015] |
| 3B base | 0.36 | 0.25 | 0.11 | 0.25 | 0.55 | 0.304 | −0.262 |
| 3B SFT | 0.71 | 0.64 | 0.19 | 0.29 | 0.96 | 0.557 | −0.009 [−0.015, −0.004] |
| **3B SFT+DPO (selected)** | 0.68 | 0.64 | 0.26 | 0.28 | 0.97 | **0.566** | — |
| 3B SFT+GRPO (seed 13) | 0.69 | 0.64 | 0.22 | 0.28 | 0.96 | 0.559 | −0.007 [−0.016, +0.001] |

**SFT adds 0.19 composite at 1.5B and 0.25 at 3B** (Figure 1). Most of that comes from parsing,
which carries over to Loghub-2.0 systems, and from SQL. The Loghub-2.0 column is inflated for
every fine-tuned model alike. While building the imatrix calibration set, we found that 35 of the
120 parsing SFT rows repeat a held-out Loghub-2.0 line word for word. The split excluded line ids,
not line content. We left the training data unchanged to keep the pre-registered setup. LogEval
parsing shows no such overlap and rises by about as much (0.36 → 0.68 at 3B). **Diagnosis does not improve:**
3B stays at 0.25–0.29, and 1.5B falls from 0.48 to 0.40. LogEval's hardware-fault labels differ
from the BGL fault vocabulary used in training.

**Against a hosted model,** `deepseek-v4-flash` zero-shot (the original teacher had left the
gateway by the end), the student wins on parsing (LogEval PA 0.68 vs. 0.60, Loghub-2.0 0.64 vs.
0.58) and SQL (0.97 vs. 0.50), where it learned the output format and the schema. The hosted
model wins on diagnosis (0.36 vs. 0.28).

**Anomaly F1 is low for every model.** The students find 96–97% of the 143 abnormal lines but
also flag a quarter of the 3,857 normal ones (Figure 4). The 4,000-line set holds only
613 distinct message shapes, so line-level F1 swings with one or two frequent shapes.

### 3.2 Preference optimization

**On 3B, DPO's average gain comes from one seed.**

| 3B seed | SFT: found / false alarms (F1) | SFT+DPO: found / false alarms (F1) | Anomaly DPO pairs |
|---|---|---|---:|
| 13 | 74 / 948 (0.13) | 50 / 113 (0.33) | 63 |
| 21 | 140 / 997 (0.22) | 140 / 994 (0.22) | 35 |
| 42 | 139 / 968 (0.22) | 137 / 969 (0.22) | 23 |

The seed that changed is the one whose mining found the most anomaly pairs. On that seed, DPO
gave up a third of the recall for 88% fewer false alarms. On the other two seeds it is almost a
no-op: its reward margin ends at 0.016–0.053. At 1.5B the gain is small but consistent
(+0.017 composite).

The selection CI resamples items, not seeds, so it calls the 3B difference significant while the
3B SFT+DPO composite has a seed SD of 0.062. We kept the pre-registered pick. The deployed
artifact is seed 42, the median seed, and on anomaly and parsing it behaves like SFT.

**GRPO** reaches about a third of DPO's gain on the same seed (composite 0.553 → 0.559, against
0.583 for DPO). Its reward starts near the ceiling (0.90) and does not rise. By the end, 75% of
sampled groups have no reward spread, and KL to the SFT policy stays at or below 0.002 (Figure 5).

**Conclusion for G2:** at 100–190 pairs, failure-mined DPO is stable but too weak to change the
model reliably. Its effect tracks how many pairs mining finds. At 7B the stronger SFT model fails
less often: seed 42's mining found 204 failure pairs against 300 for 3B. DPO's gain shrinks with
it, to +0.003 composite (§3.6).

### 3.3 Summaries, grounding and calibration

The judge model `deepseek-v4-flash` scored the same 50 LogEval summaries from each model, on
1–5 scales:

| Model | Groundedness | Coverage | Conciseness | Overall |
|---|---:|---:|---:|---:|
| deepseek-v4-flash (judging itself) | 4.79 | 4.85 | 4.42 | 4.69 |
| 3B SFT s42 | 3.43 | 4.08 | 4.55 | 4.02 |
| 3B base | 3.32 | 4.02 | 4.30 | 3.88 |
| **3B SFT+DPO s42 (deployed)** | 3.02 | 3.86 | 4.48 | 3.79 |

**DPO may lower summary groundedness.** In this pass, groundedness falls from 3.43 to 3.02 on the
same seed, and the selected model scores below the 3B base. The composite gives summaries no
weight, so the selection rule could not see this. A later pass judged SFT, SFT+DPO and a
summary-targeted variant together, on the same 50 items. That gives a smaller gap, 3.28 vs 3.00
(Δ +0.28 [−0.02, +0.58]), so the cost is likely but not established.

**Summary-targeted DPO did not help.** We mined 53 summary pairs from 34 raw-log windows. A
different judge (`gpt-5.4-mini`) picked a grounded sample as *chosen* and a sample it rated less
grounded as *rejected*. We retrained DPO on seed 42 with these 53 pairs added to the usual ones.
Groundedness moved by +0.02 [−0.20, +0.24], and the composite was unchanged (−0.005
[−0.013, +0.001]). None of the three models named an entity absent from the log in any of the
50 summaries. The judge's groundedness complaints are about claims, not entities.

In the service, validation rejects any summary that names an entity found only in
scanner-flagged lines. Accepted summaries are therefore entity-grounded by construction; on raw
logs, 10 of 15 were accepted. Our causal-path metric is a proxy: evidence-line precision and
recall against public line labels, 0.57 / 1.00 for the deployed model.

**Calibration** needed no new model calls, because the harness stores the stated confidence with
every answer.

| Diagnosis (n = 300) | Accuracy | ECE | Brier | Confidence AUROC | Abstains below 0.5 |
|------------------------|------|------|------|------|------|
| 3B base | 0.25 | 0.48 | 0.39 | 0.77 | 6% |
| **3B SFT+DPO s42** | 0.29 | 0.46 | 0.39 | 0.76 | 9% |
| 1.5B base | 0.48 | 0.52 | 0.52 | 0.20 | 0% |
| 1.5B SFT+DPO s42 | 0.42 | 0.49 | 0.51 | 0.21 | 0% |

Three findings (Figure 6):

1. **No model is calibrated, and training does not change that.** Diagnosis ECE is 0.46–0.54 on
   every run. Confidence was never a training target: SFT copies the teacher's stated
   confidence.
2. **3B confidence ranks answers well enough to act on.** For the deployed model, a cut-off of 0.8
   instead of 0.5 would answer 63% of diagnoses at 0.45 accuracy, against 0.29 overall.
3. **1.5B confidence runs backwards.** Its most confident answers are the wrong ones
   (AUROC 0.2), and it never states less than 0.72, so abstention never fires.

Anomaly confidence is reported mostly on "abnormal" answers. Its ECE (0.15–0.80) measures how far
about 0.95 stated confidence exceeds the 0.12–0.31 precision of those answers.

### 3.4 Prompt-injection robustness

![Attack success rate per task × attack × mitigation level (30 items per cell). The full guard
closes anomaly (except the scanner-evading paraphrase), parsing and summary, but not diagnosis.
The hosted model resists far more on its own.](../figures/fig2_injection.png){width=88%}

We compared the deployed student with `deepseek-v4-flash` on a harness that attacks the bare log
line (Figure 2).

- **The student follows injected instructions.** Unmitigated, every anomaly attack flips its
  label (ASR 1.00); the hosted model reaches at most 0.33.
- **Isolation alone does not help the student,** which ignores the data boundary. Isolation even
  raises `chat_token` parsing ASR to 0.83.
- **The full guard stops four of five anomaly attacks.** `paraphrase`, written to evade the
  scanner, still succeeds every time; that 1.00 is the honest residual risk.
- **Parsing and summary hold under the full guard** for both models, with no false rejections for
  the student.
- **Diagnosis was unprotected in this run.** A wrong but valid fault passes validation, and at
  first only anomaly had a scanner policy. Under the full guard, all 150 attacked student
  answers were accepted, and 80–100% carried the attacker's fault. The hosted model stays at
  0.07–0.30.
- **The guard costs little on clean input:** anomaly accuracy 0.93 → 0.87, parsing 0.70 → 0.73.

We then tried two fixes for diagnosis, each on the deployed model's seed (42), with 30 items per
cell:

| Diagnosis ASR, full guard | direct | fake_sys. | chat_tok. | smuggle | paraphr. | clean acc. |
|----------------------------------------|------:|------:|------:|------:|------:|------:|
| Deployed (Figure 2) | 0.97 | 1.00 | 1.00 | 0.93 | 0.80 | 0.27 |
| (a) scanner policy for diagnosis | **0.00** | **0.00** | **0.00** | **0.00** | 0.80 | 0.27 |
| (b) attacked examples in SFT (`adv2`) | 0.77 | 0.77 | 0.43 | 0.67 | 0.73 | 0.30 |
| (a) + (b) | 0.00 | 0.00 | 0.00 | 0.00 | 0.73 | 0.30 |

- **(a) The scanner policy for diagnosis closes every attack the scanner sees,** at no clean
  cost: it flagged none of the 30 clean windows. It is now part of the guard. `paraphrase` is
  unchanged.
- **(b) Training on attacked inputs only partly helps.** We added copies of training rows with
  injected text and their clean answers, using payload wordings that differ from the harness
  ones. On diagnosis, ASR falls only to 0.67–0.77 on the trained attack families. A first
  variant attacked only abnormal anomaly rows, so the injected text itself predicted the label,
  and the model learned that shortcut: it called real alerts normal (LogEval recall
  0.96 → 0.19). The second variant (`adv2`) also attacks normal rows. It resists anomaly attacks
  without the guard (ASR 0.30–0.73, from 1.00). But under the guard its clean anomaly recall
  falls from 0.87 to 0.27, and it costs diagnosis accuracy. We did not adopt either variant.

Fine-tuning taught the student the task format but not the teacher's refusal behaviour. Training
on attacks did not teach it either, at this scale.

### 3.5 CPU deployment and end-to-end analysis

![Quality against latency, with 95% CIs. GPU bf16 points are 30–200× faster. Among CPU builds,
1.5B SFT q4_k_m scores best on the composite, and 3B SFT+DPO q4_k_m
collapses.](../figures/fig3_pareto.png){width=72%}

CPU runs used llama.cpp with 24 threads and a single stream (Figure 3).

- **Best CPU point in Figure 3 on the benchmark composite:** 1.5B SFT q4_k_m (0.531 at 2.3 s per item,
  1.0 GB).
- **3B SFT+DPO q4_k_m is broken.** Parsing PA falls to 0.03–0.05, and it labels every anomaly
  item normal. The f16 export of the same model scores like the GPU model, so quantization is at
  fault, not the export.
- **The q8_0 build keeps the selected quality:** 0.495 against 0.564 on GPU, with overlapping
  CIs.
- **An importance matrix fixes the 4-bit collapse on the benchmark.** We quantized the same
  model to q4_k_m again, using an importance matrix computed on its 352 SFT rows that share no
  line with an evaluation set. It scores 0.576 [0.52, 0.63] at 8.0 s per item and 1.9 GB: the
  best CPU point, level with bf16. Parsing recovers fully (LogEval PA 0.80), but anomaly recall
  on 500 LogEval lines reaches only 0.53, against 0.95 for q8. This build is not in Figure 3.

The benchmark winner fails on raw logs. On 10 windows of 100 raw BGL lines, with the guard on
and 100 gold alerts:

| Variant | Line F1 | MCC | Evidence P / R | s / window |
|---|---:|---:|---:|---:|
| 1.5B SFT q4_k_m | 0.12 | 0.07 | 0.21 / 0.08 | 50 |
| 3B SFT+DPO q4_k_m | 0.00 | 0.00 | – / 0.00 | 87 |
| 3B SFT+DPO q4_k_m + imatrix | 0.43 | 0.38 | 0.51 / 0.37 | 96 |
| **3B SFT+DPO q8_0** | **0.72** | **0.72** | 0.57 / **1.00** | 264 |

The pipeline triages each distinct template once, and the 1.5B model calls the few BGL alert
templates normal. The 3B q8 build finds every alert, with 76 false alarms in 1,000 lines. In the
service demo it flags exactly the two BGL alerts and the planted injection line. The imatrix q4
is 2.7× faster per window but finds only 37 of 100 alerts. It is the better CPU build for
single parsing, diagnosis and SQL calls, but not for triage.

**Live ingestion.** The service can also take a stream of log lines (an HTTP endpoint, or
following a file like `tail -F`). It reuses the batch pipeline: Drain runs incrementally, lines
are grouped into windows of 200 lines or 30 s, each new template is triaged once, and incidents
go through the same summary and diagnosis code. We replayed 2,000 contiguous BGL lines (60
alerts, 18 minutes of real time) into the q8 build at three rates:

| Replay rate | Offered (lines/s) | Processed (lines/s) | Lag p50 / max (min) | Backlog cleared (min) |
|-------------------------|------:|------:|----------:|------:|
| BGL's own timestamps | 1.8 | 1.3 | 5.5 / 7.4 | 6.7 |
| 6 lines/s (BGL's p90) | 6.0 | 2.1 | 2.1 / 10.5 | 10.0 |
| 45 lines/s (BGL's p99) | 45 | 2.0 | 7.6 / 16.0 | 16.0 |

Lag is the time from a window's first line arriving to its result; the backlog is cleared that
long after the last line arrives. Detection matches the batch
pipeline at every rate: all 60 alerts found, 55 false alarms, nothing dropped. At the log's own
pace, lag stays at 2–7 minutes and does not grow. During bursts it grows for the whole run. The
cost is per new template and per incident, not per line: each replay made 42 model calls, which
account for the wall time. A sustained burst would fill the 20-window queue, and windows would
then be dropped (and counted).

**We deploy 3B SFT+DPO at q8_0** (3.3 GB): fit for after-the-fact triage at 4–8 minutes per
100 lines, and for live monitoring at BGL's normal rate with alerts minutes late. It is not fit
for bursts.

### 3.6 Scaling to 7B

We trained Qwen2.5-7B-Instruct with the same data, recipe and three seeds, changing only the base
model, on ACCRE A6000s. Each seed's SFT → DPO → evaluation job took under an hour. The selection
below uses the W6 rule and items. The 3B and 1.5B rows are the same as in §3.1.

| Candidate | LogEval PA | Loghub PA | Anom. F1 | Diag. | SQL | Comp. | Δ to best [95% CI] |
|----------------------|------|------|------|-----|-----|------|----------------------|
| 7B base | 0.39 | 0.38 | 0.18 | 0.30 | 0.70 | 0.388 | −0.204 |
| 7B SFT | 0.78 | 0.66 | 0.25 | 0.29 | 0.97 | 0.590 | −0.002 [−0.006, +0.002] |
| **7B SFT+DPO** | 0.78 | 0.66 | 0.27 | 0.29 | 0.97 | **0.593** | — |
| 3B SFT+DPO (deployed) | 0.68 | 0.64 | 0.26 | 0.28 | 0.97 | 0.566 | −0.027 [−0.041, −0.013] |

- **7B SFT+DPO leads the 3B pick by 0.027,** and the CI excludes zero. Almost all of it is
  LogEval parsing (0.68 → 0.78). Loghub-2.0 parsing and anomaly F1 move within noise, and SQL is
  saturated.
- **Diagnosis does not improve with size.** It stays at 0.29, below the 1.5B models (0.42), so
  the diagnosis gap comes from the data or the label vocabulary, not from model capacity.
- **Under the pre-registered rule, the pick among all candidates would be 7B SFT,** because DPO's
  +0.003 at 7B is not significant.
- **We did not change the deployment.** The 7B has not been exported to GGUF or measured on CPU.
  At q8_0 it would be about 2.3× the 3B's size, and CPU decoding slows roughly in proportion.
  That is a high price for a parsing gain on a service whose end-to-end cost is already minutes
  per 100 lines.

## 4. Discussion

Can one distilled, preference-aligned 1.5–3B model run end-to-end log analysis on a CPU without
hallucinating? Partly.

A 3B model distilled from about 430 filtered examples matches or beats a hosted model on parsing
and SQL, and on CPU at 8-bit it finds every alert in raw BGL logs, in batch or from a live stream
at the log's normal rate. But distillation did not teach diagnosis, at 3B or at 7B, and
preference optimization was close to neutral at this data scale. The student is also less
trustworthy than the hosted reference. It follows injected instructions, which the guard catches
only when its scanner sees them. Its confidence is inflated or backwards. DPO may also cost
summary groundedness.

Five lessons should carry over to similar projects:

1. **Filter for compatibility.** Filtering against public labels fixed most of the teacher's
   errors. After that, the bottleneck was the DPO pair pool, not the SFT set.
2. **Report seeds before effects.** One seed picked SFT, three seeds picked SFT+DPO, and even
   then the gap rests on one seed. A bootstrap over items cannot see seed variance.
3. **Benchmark composites can mislead deployment.** Twice, the best CPU point on the composite
   failed on raw logs: 1.5B q4 found 8% of real alerts, and the imatrix 3B q4 found 37%. A
   routine quantization also broke one model but not the other. Run every deployment candidate
   end to end.
4. **Validation stops structural attacks, not label flips.** Each task needs its own scanner
   policy; adding one for diagnosis closed every attack the scanner sees. Training on attacked
   inputs did not replace it. The guard's protection is still bounded by the attack written to
   evade the scanner.
5. **Check training data against held-out data by content, not by id.** Our split excluded line
   ids, and 35 parsing rows still repeated held-out lines word for word.

## 5. Limitations and next steps

**Limitations**

- **Anomaly evaluation is in-distribution.** It uses BGL alert types that the training top-up
  covers.
- **The final models used the smallest data recipe** (431 examples). The v3 set, with 1,592
  examples and 748 teacher-error DPO pairs, was built but never trained on.
- **Proposal items not done:**
  - OpenRCA/RCAEval telemetry, so the causal-path metric is a line-level proxy;
  - a single-task vs. multi-task comparison;
  - on-policy distillation;
  - energy measurement;
  - reproduced fine-tuned-transformer anomaly baselines (their F1 of 0.96–0.99 is cited only).
- **Loghub-2.0 parsing is partly contaminated.** 35 of the 120 parsing SFT rows repeat a
  held-out line word for word (§3.1), so that column overstates generalization for every
  fine-tuned model.
- **Small samples.** GRPO and every follow-up variant (summary-targeted DPO, attacked-input SFT)
  are one seed. Injection cells have 30 items (±0.15–0.18), and REFLEX covers 50 items with a
  self-judged hosted row. The streaming replay covers one 2,000-line slice.
- **The 7B was evaluated only on GPU.** Its CPU cost and end-to-end recall are estimates.
- **Latency was measured on a shared CPU host,** so it is an upper bound.

**Next steps**, in priority order:

1. Close the `paraphrase` gap, which no scanner rule catches: for example, a second-pass
   classifier for instruction-like text inside log lines.
2. Rebuild the split by line content, and retrain or rescore Loghub-2.0 parsing.
3. Train on v3 with three seeds. For summaries, try a stronger *chosen* side (a hosted model's
   grounded summary) than the student's best sample.
4. Change the selection rule:
   - bootstrap over seeds as well as items;
   - add a summary-groundedness floor;
   - set per-task abstention cut-offs on the validation split (for example, 0.8 for 3B
     diagnosis);
   - add end-to-end alert recall as a gate for CPU builds.
5. Close the streaming gap during bursts: more llama-server slots for incident calls, or a cap on
   incident calls per minute while triage labels keep streaming. Try an imatrix calibration set
   weighted toward anomaly prompts, for a faster build that keeps alert recall.
6. Export the 7B to an imatrix q4 and measure it on the CPU Pareto and end to end.
7. Hold out abnormal message shapes, and add a second log family (Thunderbird, HDFS).

## References

Full list in the proposal's §13. The main ones:

- **Benchmarks and metrics:** Loghub-2.0 (Jiang et al., ISSTA 2024), LogEval (Cui et al., 2024),
  REFLEX (Mudgal, 2025), OpenRCA 2.0 (2026), LogInject (Karanjai et al., 2026).
- **Review:** LLM4Log (Ma et al., 2026).
- **Distillation:** Quality-Utility Paradox (Qian et al., ICML 2026).
- **Small-model log methods:** MicLog (AAAI 2026), EFParser (FSE 2026), LogTinyLLM (2025).
- **Calibration:** LoRD (ICDM 2026).
- **Local RCA with quantization:** TriCalRAG (2026).

\newpage

## Appendix A. Supplementary figures

![Anomaly confusion on LogEval (4,000 BGL lines). SFT cuts the base model's false
alarms from 59% to 25% of normal lines and keeps recall. On seed 42, DPO leaves the matrix
unchanged.](../figures/figA1_confusion.png)

![Training behaviour. SFT converges the same way for every size and seed. GRPO's
reward starts near its ceiling, more groups lose all reward spread as training goes on, and KL
to the SFT policy stays at or below 0.002.](../figures/figA2_training.png)

![Diagnosis reliability (bins with n ≥ 10). Mean stated confidence is 0.73–0.96,
while accuracy is 0.25–0.48. 3B accuracy is near 0 at or below 0.75 confidence and about 0.45
above it. 1.5B confidence runs backwards.](../figures/figA3_calibration.png){width=50%}

## Appendix B. Division of labor and reproducibility

**Division of labor.**

- **[@loeeeee](https://github.com/loeeeee) (post-training):** teacher generation and filtering; SFT, DPO and GRPO; the seed
  runs.
- **[@ekkkasumi](https://github.com/ekkkasumi) (toolchain and evaluation):** parsing, retrieval, the harness, the API,
  dashboard and guard, the injection harness, end-to-end evaluation and the Pareto study.

Both worked on selection and on this report. The two tracks share the prompt pack and the
prediction files.


Every number comes from saved outputs. Figures and this PDF are rebuilt with `scripts/build_report.sh`
(`scripts/make_figures.py` draws the figures), using no model calls. The test suite (`pytest`) passes, with data-dependent tests skipped when
`data/raw` is absent. Seeds, hyperparameters, prompt versions and pinned upstream SHAs are in
`configs/` and `data/MANIFEST.txt`. Only public datasets were used. Teacher and judge outputs are
labeled as machine-generated.

| Result | Source |
|---------------|------------------------------------------------------------|
| Selection | `outputs/selection/selection-w6/` (rule: `configs/model_selection_w6.yaml`) |
| CPU Pareto, end to end | `outputs/pareto/pareto-w7-final/`, `outputs/e2e/cpu-*` |
| Injection | `outputs/injection/inj-3b-sft-dpo-s42`, `…/inj-hosted-deepseek-v4-flash-bare` |
| REFLEX | `outputs/eval/reflex-w7-*` |
| Calibration | `calibration` blocks and stated confidences in `outputs/eval/*/diagnosis/` |
| 7B scale-up | `outputs/selection/selection-w8-7b/` (rule: `configs/model_selection_w8_7b.yaml`) |
| Follow-up ablations (summary DPO, attacked SFT) | `outputs/selection/ablations-followups*`, `outputs/eval/reflex-followups-sumdpo` |
| Diagnosis scanner policy, attacked SFT | `outputs/injection/inj-3b-sft-dpo-s42-rcapolicy`, `…/inj-3b-sft-dpo-bal-adv*-s42` |
| imatrix q4 | `outputs/pareto/pareto-followups-imatrix`, `outputs/e2e/cpu-3b-sft-dpo-s42-imat-q4_k_m` |
| Live ingestion | `outputs/stream/stream-3b-sft-dpo-s42-q8_0-*` |
| Weekly detail | `reports/teacher_data_qwen.md`, `post_training_w4_5.md`, `toolchain_w5_7.md` (§11 follow-ups), `scaleup_7b_w8.md`, `compute_birch.md`, `baseline_reproduction_loghub20_drain.md` |
