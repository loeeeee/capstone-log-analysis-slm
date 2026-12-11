# Distilling a Local Small Language Model for Complex Log Analysis

**Team:** [@loeeeee](https://github.com/loeeeee) and [@ekkkasumi](https://github.com/ekkkasumi). [@loeeeee](https://github.com/loeeeee) has extensive PyTorch experience. Work is split into a post-training/model workstream (teacher data, SFT, DPO) and a toolchain workstream (baselines, retrieval, API, dashboard).

## Overview

We will build a local small language model (SLM) that analyzes complex system logs without off-loading work to external LLM APIs. The model will explain anomalies, classify root causes, summarize incidents, and translate natural-language questions into log queries. We will train it end to end: generate teacher data with a large hosted model, then apply supervised fine-tuning (SFT) and preference optimization (DPO) to a 1.5B–3B open model. A companion toolchain parses, retrieves, and serves the analysis through an API and dashboard.

## Motivation and background

- Logs are hard to analyze manually. Engineers often paste them into hosted LLMs, which is slow, costly, and leaks sensitive data.

- No good local tool exists for this. Log parsers (e.g., Drain) find patterns but cannot explain or summarize. Hosted LLMs can reason but must be off-loaded.

- Public datasets and metrics exist (LogHub, LogPai). This makes the project measurable and reproducible.

- A capable teacher model is available through our OpenAI-compatible gateway. It can produce expert-quality training data at scale.

- Post-training capability (SFT, DPO, eval harnesses) is valuable and rarely exercised in-house. This project builds it deliberately.

## Core goals

1) Conduct and document an AI-assisted literature review of log-analysis methods (log parsing, anomaly detection) and LLM post-training techniques (distillation, SFT, DPO) to inform tool and model choices.

2) Build a teacher-data pipeline: prompt a large hosted model to analyze log incidents, then filter and verify the outputs automatically.

3) Fine-tune a 1.5B–3B SLM with LoRA-based SFT on the curated dataset.

4) Apply DPO on preference pairs mined from SFT failures, and measure the gain over SFT alone.

5) Integrate the model into a working toolchain (parse → retrieve → analyze) with an API and a review dashboard.

## Skills development

By the end of the project, we will have:

- Run a full post-training pipeline: teacher-data generation, SFT, preference optimization, and evaluation.
- Fine-tuned open models (Qwen2.5 class) with LoRA using TRL/peft on ACCRE, building on existing PyTorch experience.
- Built an honest eval harness with task metrics (F1, accuracy) and system metrics (latency, cost per 1k lines).
- Applied log-parsing and retrieval techniques to real incident data.

## Datasets and scope

- LogHub: HDFS, BGL, and Thunderbird logs with anomaly labels for baselines.
- LogPai benchmark tasks for log-parsing F1 metrics.
- Teacher-generated incident analyses, filtered and verified, for summarization and root-cause tasks.
- Held-out test split for final evaluation. No proprietary internship data is used.

## Pipeline components

***1) Baselines and eval harness (shared)***

- Reproduce Drain3 parsing F1 on LogHub.
- Measure zero-shot hosted-LLM performance as the reference ceiling.
- Build the metric harness first, so every later step is comparable.

***2) Teacher-data generation (post-training track)***

- Prompt the hosted model through an OpenAI-compatible gateway to produce analyses.
- Filter with automated checks: parser consistency, deduplication, difficulty grading.

***3) Post-training (post-training track)***

- SFT with LoRA on the curated dataset (1.5B–3B model, QLoRA on Vanderbilt's ACCRE cluster).
- DPO on preference pairs mined from SFT failure cases.
- Compare base vs. SFT vs. DPO on the held-out set.

***4) Toolchain integration (toolchain track)***

- Drain3 parsing → chunking → retrieval over historical incidents → SLM analysis → structured findings.
- FastAPI service with a log-viewer dashboard showing model output.

## Deliverables

***Trained model and data pipeline (post-training track)***

- Teacher-generation scripts with filtering logic.
- SFT and DPO training scripts (TRL/peft), with seeds, checkpoints, and configs recorded.

***Eval harness and report (shared)***

- Metric suite covering parsing F1, root-cause accuracy, summary quality, latency, and cost.
- Base vs. SFT vs. DPO vs. teacher comparison.

***Usability (toolchain track)***

- FastAPI analysis service and a dashboard for reviewing logs and model findings.

***Figures and report (shared)***

- Short report (4–6 pages): literature review, methods, results, limitations, and next steps.
- Training curves, confusion matrices, and Pareto plots (quality vs. cost/latency).

## Resources

- Compute: Vanderbilt's ACCRE cluster for LoRA runs; our local CPU machine handles evaluation and inference.
- Teacher model: the hosted model behind our OpenAI-compatible gateway.

## Milestones (6–9 weeks)

- Week 1 (joint): Literature review split by topic; pull LogHub; reproduce Drain3 F1; define the metric harness.
- Week 2 — post-training track: teacher-data pipeline through the gateway. Toolchain track: chunking/retrieval prototype.
- Week 3 — post-training track: first filtered dataset batch. Toolchain track: eval harness complete; zero-shot hosted-LLM baseline recorded.
- Week 4 — post-training track: SFT LoRA run; base vs. SFT comparison. Toolchain track: parse → retrieve integration.
- Week 5 — post-training track: preference-pair mining; DPO run; SFT vs. DPO comparison. Toolchain track: FastAPI analysis service.
- Week 6 — post-training track: final model selection. Toolchain track: dashboard; end-to-end integration test.
- Week 7 (joint): Final held-out evaluation; report drafting.
- Week 8–9 (optional): Scale to a 7B model; CPU quantization (q4) deployment; live syslog ingestion.

## Success criteria

- Quality and thoroughness of the literature review and its influence on design choices.
- Rigor of the eval harness and fairness of the base/SFT/DPO comparison.
- Measurable improvement over zero-shot baselines on held-out tasks.
- Soundness of the teacher-data filtering (verified by automated checks).
- Code quality, documentation, reproducibility (seeds, configs, checkpoints), and usability of the toolchain.
- Clear division of labor across workstreams and a clean end-to-end integration.

## Notes on ethics, reproducibility, and disclosures

- Only public datasets are used. No internship or proprietary logs enter the project.
- Teacher-model outputs are machine-generated. Clearly separate them from validated, metric-checked results.
- Record model versions, seeds, hyperparameters, and data provenance for reproducibility.
- The hosted gateway's terms of use apply to teacher-data generation; attribute outputs accordingly.
