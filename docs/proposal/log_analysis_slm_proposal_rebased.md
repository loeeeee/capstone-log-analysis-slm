# Distilling and Preference-Aligning a Local Small Language Model for End-to-End Log Analysis

**Team:** [@loeeeee](https://github.com/loeeeee) and [@ekkkasumi](https://github.com/ekkkasumi). [@loeeeee](https://github.com/loeeeee) has extensive PyTorch experience. Work is split into a post-training/model workstream (teacher data, SFT, preference optimization) and a toolchain/evaluation workstream (parsing, retrieval, benchmarks, API, dashboard).

**Revision note (v2 — rebased onto the state of the art).** The original v1 proposal treated several already-solved problems as novel work: reproducing Drain3 parsing F1, building a teacher-data pipeline from scratch, and fine-tuning an SLM on a single task. This version keeps the project's core (local SLM, teacher distillation, SFT, preference optimization, toolchain) but repositions it around what is genuinely open in the 2024–2026 literature. The rule is: **reuse or adopt every component that SOTA already provides; spend the project's effort only on the gaps.** Concretely, v2 changes:

1. The literature review is reframed as a *gap analysis* on top of three existing systematic reviews rather than a from-scratch survey.
2. Log parsing is *adopted*, not re-derived: we use SOTA LLM parsers and the Drain/LogHub-2.0 baselines already published, and we do not claim parsing as a contribution.
3. The model contribution becomes **multi-task + preference-optimized**, because single-task log SLMs already exist.
4. Evaluation is rebased on existing benchmarks (LogHub-2.0, LogPub, LogEval, OpenRCA 2.0, RCAEval, ORCA-bench) and existing metrics (FGA/FTA/GA, REFLEX, calibration), instead of new ad-hoc metrics.
5. New emphases required by SOTA findings are added: teacher-data quality pitfalls, on-policy distillation, calibration/grounding, prompt-injection robustness, and CPU Pareto deployment.

---

## 1. Overview

We will build a **single local 1.5B–3B small language model (SLM) that performs the whole log-analysis stack** — parsing-aware structuring, anomaly detection, root-cause diagnosis, incident summarization, and natural-language-to-log-query translation — without off-loading work to hosted LLM APIs. The model is obtained by distilling a hosted teacher model into an open Qwen2.5-class base, then applying LoRA SFT and preference optimization (DPO and/or verifiable-reward GRPO) on curated data. A companion toolchain reuses existing parsers and retrieval components and exposes the model through a FastAPI service and a review dashboard.

The project's thesis, stated against the SOTA gap analysis below: **no open, reproducible, multi-task log-analysis SLM exists, and preference optimization has not been systematically studied for log tasks.** Those are the two things we build and measure.

---

## 2. State of the art and gap analysis

### 2.1 What is already solved (adopt or cite; do not rebuild)

**Log parsing is effectively solved and heavily benchmarked.** Traditional parsers (Drain, Drain3, Spell, AEL) remain fast baselines, but LLM-based parsers now dominate accuracy: LogParser-LLM (KDD 2024), LILAC (FSE 2024), DivLog (ICSE 2024), VarParser (WWW 2026), SchemaCoder, DeepParse, and the small-model parsers EFParser (FSE 2026) and MicLog (AAAI 2026, Qwen2.5-3B). Online serving/throughput is handled by InferLog (ICSE 2026); rare-template imbalance by TAILOR; label-free evaluation by PMSS (SANER 2026). Two systematic reviews already cover the space: *System Log Parsing with LLMs: A Review* and the comparative study (ESEM 2024). **Consequence:** our toolchain adopts an existing parser (Drain3 for a cheap baseline, optionally EFParser/MicLog) and our eval harness imports the published FGA/FTA/GA metrics. We do not claim parsing as a contribution.

**Single-task log anomaly detection with language models is well covered.** DeepLog/LogAnomaly/LogRobust/SwissLog (classical), LogBERT/NeuralLog (encoders), and LLM-era methods LogGPT, LogLLaMA, LogNEO (RL), RationAnomaly (CoT SFT + RL), LogTinyLLM (LoRA on tiny LLMs), LogADReft (LoRA/ReFT, PAKDD 2025), FAME (MoE, ISSRE 2026), and the training-free RAG method EnrichLog. Two recent studies already map performance, efficiency, and robustness (the 2026 empirical study; the 2026 HDFS/BGL/Thunderbird/Spirit benchmark). Calibration is addressed by LoRD (ICDM 2026). **Consequence:** we do not build a dedicated anomaly detector as the headline contribution; anomaly detection is one head/task of the multi-task model, compared against these baselines.

**Small/domain LLMs for RCA already exist.** eARCO (Microsoft) fine-tunes cost-effective SLMs for RCA recommendations on 180K incidents with prompt optimization; TriCalRAG benchmarks open-weight on-prem models with RAG and 4-bit quantization; LogRouter routes log QA between 14B/32B models with Drain3 + Druid + pgvector; Loom and EviRCA target the OpenRCA benchmark; OpsHarness and R2Act study agentic recovery. **Consequence:** our toolchain adopts this architecture (parse → retrieve → analyze) rather than inventing it, and our cost/latency evaluation is positioned as a *CPU-friendly 1.5–3B* extension of TriCalRAG/eARCO, not a new serving design.

**Teacher-data distillation and post-training are mature.** LoRA/QLoRA + TRL/peft, DPO/ORPO/SimPO/KTO, and reasoning distillation from large models into 1.5–3B students are standard. Recent SOTA also exposes pitfalls we must respect: the **Quality-Utility Paradox** (ICML 2026) shows higher-reward teacher traces can *hurt* small-model learning via distributional drift; on-policy distillation (OPDSearch+, SOD) and curriculum/stage-specific SFT-then-RL schedules outperform naive off-policy SFT; *Select to Think* (ICML 2026) shows the teacher's preferred token is usually in a 1.5B model's top-K; TQLite and MedThink show multi-teacher jury distillation and teacher-guided reasoning correction. **Consequence:** the teacher pipeline is a *filtering and compatibility* problem, not a volume problem, and our design must test teacher-trace style alignment.

**Reviews and benchmarks already exist.** LLM4Log (systematic review, 145 papers, 7 tasks, collection through Nov 2025) defines the taxonomy and lists open challenges: robustness under drift/long-tail, grounding/faithfulness, verifiable deployment. Benchmarks: LogHub/Loghub-2.0, LogPub, LogEval, OpenRCA / OpenRCA 2.0, RCAEval, PetShop, ORCA-bench, R2Act, AnomalyGen, DFIR-Metric. Summarization evaluation is addressed reference-free by REFLEX; prompt-injection against LLM log analysis by LogInject. **Consequence:** the literature review is an *analysis of LLM4Log-class reviews against our design choices*, and evaluation reuses these suites.

### 2.2 Genuinely open gaps (what this project targets)

| # | Gap | Evidence it is open | Planned contribution |
|---|-----|--------------------|----------------------|
| G1 | **No open multi-task log-analysis SLM.** Parsing, anomaly, RCA, summarization, and NL→query are each attacked by separate specialized systems. | A search for "multi-task" + "log analysis" returns zero works; LLM4Log treats tasks independently. | One 1.5–3B model with task-conditioned prompts/heads, evaluated per task. |
| G2 | **Preference optimization for log analysis is essentially unexplored.** SFT is standard; RL exists for anomaly detection (RationAnomaly, LogGPT/LogLLaMA, LogNEO), but DPO-style preference learning with failure-mined pairs is not reported for logs. | No log-specific DPO work found; preference-optimization papers touching "logs" are about user behavior, not system logs. | Mine preference pairs from SFT failures (wrong root cause, ungrounded explanation, bad query) and run DPO; compare SFT vs. DPO vs. GRPO with verifiable rewards. |
| G3 | **Domain distillation for logs is unstudied.** "Distillation + AIOps" returns nothing; the Quality-Utility Paradox and on-policy distillation are shown only on math/search. | No distillation-for-logs papers; teacher data for logs is generated by ad-hoc filtering. | A controlled study of teacher-trace filtering, style alignment, and on-policy vs. off-policy distillation for log tasks. |
| G4 | **Grounding, calibration, and faithfulness of log SLMs are open.** OpenRCA 2.0 shows "ungrounded diagnosis" (correct service, unverified causal path); LoRD shows overconfidence; REFLEX shows ROUGE is inadequate. | Named as primary open challenges in LLM4Log and OpenRCA 2.0. | Calibration/abstention head, causal-path grounding metric, and REFLEX-style judge for summaries. |
| G5 | **CPU-only, cost-aware local deployment with a Pareto characterization** for sub-3B log SLMs is thinly covered (TriCalRAG uses a workstation GPU; eARCO uses SLMs but not CPU 4-bit). | TriCalRAG focuses on GPU; the 1.5–3B + q4 CPU point is largely untested for multi-task logs. | Quality vs. latency/cost Pareto curves on CPU-only 4-bit inference. |
| G6 | **Security of local log analysis.** Logs are untrusted input; LogInject shows up to 88% attack success via prompt injection and 76% with cross-entry "context stitching." | Recent and under-mitigated. | Injection-robustness evaluation and mitigation (treat log text as data, structure isolation, output validation). |

The project is therefore built to answer: *Can a single distilled, preference-aligned 1.5–3B SLM run end-to-end log analysis on a CPU, and does preference optimization and grounded distillation close the gap to hosted teachers without hallucination?*

---

## 3. Motivation and background (quantitative)

- Hosted LLMs are costly, slow, and leak data; the privacy/cost/latency argument is now well documented (TriCalRAG; LLM4Log).
- The accuracy bar is high and public: fine-tuned transformers reach **F1 0.96–0.99** on HDFS/BGL/Thunderbird/Spirit anomaly detection, while **prompt-based LLMs reach F1 0.82–0.91 zero-shot** (2026 benchmark). Local SLMs must be judged against both, not against zero-shot prompting alone.
- Parsing accuracy is near saturation; **FGA/FTA/GA on Loghub-2.0 and LogPub** are the accepted metrics (LogParser-LLM: 90.6% GA / 81.1% PA on LogPub; EFParser/MicLog push small-model parsing further).
- RCA remains hard: frontier agents reach only **~25% medium / ~10% hard** accuracy on ORCA-bench, ~21% exact root-cause set on OpenRCA 2.0, and up to **~15%** on OpenRCA for prior baselines. This is where a grounded, low-cost local model can be differentiated — and where honesty about limits matters.
- Deployment reality: 8-bit/4-bit quantization is largely accuracy-preserving for detection and RCA (per the 2026 quantization studies and TriCalRAG), which makes a local CPU SLM credible.

---

## 4. Core goals (reframed)

1. **Conduct a focused, AI-assisted gap analysis** (not a from-scratch survey) that maps LLM4Log-class reviews and the parsing/anomaly/RCA literature onto explicit design choices, and documents what we deliberately reuse.
2. **Build a teacher-data pipeline with compatibility-aware filtering** (schema-validity, parser agreement, dedup, difficulty grading, and teacher-trace style alignment), testing the Quality-Utility Paradox in the log domain.
3. **Fine-tune a 1.5B–3B SLM with LoRA/QLoRA SFT as a multi-task model** (parse-aware structuring, anomaly classification, root-cause classification + explanation, incident summary, NL→query), building on MicLog/LogTinyLLM/eARCO rather than repeating them.
4. **Apply preference optimization on failure-mined pairs** (DPO and, as an ablation, GRPO with verifiable log rewards) and measure the gain over SFT alone — the project's primary methodological novelty.
5. **Integrate the model into a reusable toolchain** (existing parser → retrieval/RAG → SLM → structured findings) with a FastAPI service and review dashboard.
6. **Evaluate rigor and honesty**: per-task metrics on public benchmarks, calibration/abstention, grounding/causal-path checks, summarization via REFLEX, prompt-injection robustness, and a quality-vs-cost/latency Pareto on CPU.

---

## 5. Novelty and contributions

- **C1 (G1):** First open, reproducible **multi-task** log-analysis SLM, with per-task and cross-task generalization comparisons (single-task vs. multi-task).
- **C2 (G2):** First **systematic preference-optimization study for log analysis**: failure-mined DPO pairs (wrong label, ungrounded rationale, invalid query) vs. SFT, plus GRPO with verifiable rewards (exact-match parsing, anomaly/root-cause labels, SQL/query execution).
- **C3 (G3):** First **distillation study for the log domain**, including off-policy vs. on-policy distillation and style-aligned teacher traces, testing the Quality-Utility Paradox on logs.
- **C4 (G4):** A **grounding/calibration evaluation** for operator-facing log SLMs: causal-path verification following OpenRCA 2.0, abstention, and REFLEX-style summary judging.
- **C5 (G5):** A **CPU-only, 4-bit deployment Pareto** for 1.5–3B multi-task log analysis (latency, energy, cost per 1k log lines vs. quality).
- **C6 (G6):** **Prompt-injection robustness** of a local log SLM, with a structured-input isolation mitigation, following LogInject.

---

## 6. Datasets and benchmarks (reuse, do not recreate)

- **Parsing / structuring:** Loghub-2.0 and LogPub with FGA/FTA/GA metrics (ground truth already corrected; see PMSS).
- **Anomaly detection:** HDFS, BGL, Thunderbird, Spirit (the standard 2026 benchmark set); baselines Drain+ML, BERT/RoBERTa, LogBERT/LogLLaMA, zero/few-shot hosted LLM.
- **RCA / incidents:** OpenRCA and OpenRCA 2.0 (causal-path labels), RCAEval/PetShop, and, where licensing permits, the public ORCA-bench harness. No proprietary/internship data.
- **Summarization / QA:** LogEval tasks and LogHub-derived QA (following LogRouter); REFLEX for reference-free summary evaluation.
- **Synthetic augmentation:** AnomalyGen for rare/coverage-limited cases (optional).
- **Teacher data:** hosted models through the team LiteLLM gateway (`llm.example.internal`, OpenAI-compatible), which routes to both internal open-weight models and public commercial models under one key. The **initial teacher is `deepseek-v4-flash`**; the planned primary teacher is the internal `qwen-flash-3.8-next` (Strata, self-hosted; same Qwen family as the student) once it is routed through LiteLLM, run as a separate, comparable batch; a **public model is used as the REFLEX judge**, so that the model that wrote the training data never scores the summaries, and optionally as a second teacher for the multi-teacher/style-compatibility comparison (C3). The served model id is recorded per trace. All teacher data is filtered and verified, and explicitly reported as machine-generated.
- **Held-out test split:** fixed once, before any training, and never used for teacher-data generation or filtering.

---

## 7. Pipeline components (reuse SOTA components)

***1) Baselines, benchmarks, and eval harness (toolchain track)***

- Adopt Drain3 and at least one SOTA LLM parser (EFParser or MicLog) for the parse→structure stage; report published FGA/FTA/GA rather than re-deriving Drain.
- Import the standard anomaly and RCA baselines and the 2026 benchmark harness; record the fine-tuned-transformer ceiling and the hosted-LLM zero-shot reference.
- Build the harness first, with per-task metrics, calibration (ECE/Brier, LoRD-style reliability), REFLEX for summaries, and cost/latency/energy logging.

***2) Teacher-data generation and filtering (post-training track)***

- Prompt the internal teacher through the LiteLLM gateway for all five tasks; if budget allows, run the same prompt pack through one public model and compare the two teachers under identical filters (style alignment vs. raw quality, i.e. the Quality-Utility Paradox).
- Filter with: JSON/schema validity, parser-consistency agreement, dedup, difficulty grading, label agreement on public labels, and **style-alignment** checks to avoid distribution drift from the student (Quality-Utility Paradox).
- Ablate filtering strategies (volume vs. compatibility) and publish the filtering script.

***3) Post-training (post-training track)***

- QLoRA/LoRA SFT on the multi-task mixture with a Qwen2.5-1.5B/3B base (as MicLog/LogTinyLLM do for single tasks).
- Preference optimization: mine failures from the SFT model, construct chosen/rejected pairs, run DPO; ablate GRPO with verifiable rewards; compare base vs. SFT vs. DPO/GRPO on the held-out set.
- Optional: on-policy distillation and Select-to-Think-style candidate reranking for the 1.5B variant.

***4) Toolchain integration and security (toolchain track)***

- Drain3/EFParser → chunking → retrieval over historical incidents (RAG, as in EnrichLog/TriCalRAG) → SLM analysis → structured findings.
- Treat log content as untrusted data: structured isolation, no instruction-following from log text, output validation; evaluate against LogInject-style injection and report residual risk.
- FastAPI service + log-viewer dashboard; 4-bit CPU deployment for the Pareto study.

---

## 8. Deliverables

***Trained model and data pipeline (post-training track)***
- Teacher-generation and compatibility-filtering scripts; documented provenance.
- Multi-task SFT, DPO, and GRPO training scripts (TRL/peft) with seeds, checkpoints, and configs.
- Released base vs. SFT vs. DPO/GRPO model adapters and an inference config for 4-bit CPU.

***Eval harness, review, and report (shared)***
- Gap analysis / literature review (building on LLM4Log, the parsing reviews, and the anomaly/RCA benchmarks), explicitly listing reused vs. new work.
- Metric suite: parsing FGA/FTA/GA, anomaly F1/robustness, RCA accuracy + causal-path grounding, REFLEX summary quality, calibration, injection ASR.
- Base vs. SFT vs. DPO vs. teacher comparison and a quality-vs-cost/latency Pareto.

***Usability (toolchain track)***
- FastAPI analysis service and dashboard for reviewing logs, queries, and model findings, with abstention and evidence display.

***Figures and report (shared)***
- Short report (4–6 pages): gap analysis, methods, results, limitations, next steps.
- Training curves, confusion matrices, calibration/reliability diagrams, injection-robustness table, and Pareto plots.

---

## 9. Milestones (6–9 weeks)

- **Week 1 (joint):** Gap analysis from the existing reviews; pull Loghub-2.0/LogPub, HDFS/BGL/Thunderbird, LogEval, and OpenRCA 2.0; stand up the metric harness; reproduce a published parser baseline (not as a contribution).
- **Week 2 — post-training:** teacher-prompt design + first filtering pass. **Toolchain:** parse→chunk→retrieve prototype using existing parsers.
- **Week 3 — post-training:** filtered multi-task dataset batch 1 + style-alignment ablation. **Toolchain:** eval harness complete; hosted-LLM zero-shot and fine-tuned-transformer baselines recorded.
- **Week 4 — post-training:** multi-task QLoRA SFT; base vs. SFT comparison. **Toolchain:** parse→retrieve integration; calibration hooks.
- **Week 5 — post-training:** failure mining + DPO run; SFT vs. DPO comparison; begin GRPO ablation. **Toolchain:** FastAPI analysis service; injection-robustness harness.
- **Week 6 — post-training:** final model selection; on-policy/rerank ablation if time. **Toolchain:** dashboard; end-to-end integration test; injection mitigation.
- **Week 7 (joint):** Final held-out evaluation (all tasks), REFLEX summaries, causal-path grounding, Pareto study; report drafting.
- **Week 8–9 (optional):** Scale to 7B; broader CPU quantization (q4/q8); live syslog ingestion.

---

## 10. Success criteria

- **Gap analysis quality:** clearly separates reused SOTA from new contributions, and the design choices follow from it.
- **Rigor and fairness:** held-out evaluation with seeds and confidence intervals; base/SFT/DPO/GRPO and teacher compared on identical splits; known SOTA baselines included.
- **Measurable improvement:** SFT and preference optimization each improve over base and zero-shot baselines on held-out tasks; DPO/GRPO gain over SFT is isolated.
- **Grounding and honesty:** causal-path/grounding metric and calibration reported; abstention behavior documented; teacher outputs never presented as verified results.
- **Security:** injection attack-success-rate reported with and without mitigation.
- **Reproducibility and usability:** seeds, configs, checkpoints, data provenance, and a working end-to-end local service with a dashboard.
- **Clear division of labor** across the two workstreams and a clean integration.

---

## 11. Risks and mitigation

- **Small-model capacity:** 1.5–3B may not match 70B teachers; mitigate with Select-to-Think candidate reranking, task-specific adapters, and honest reporting of the Pareto frontier rather than headline-only numbers.
- **Teacher-data drift / Quality-Utility Paradox:** mitigations are first-class experiments (style alignment, on-policy distillation), not afterthoughts.
- **Evaluation splits differing from published ones:** document any deviation and report on both our splits and the public benchmark configurations where licensing allows.
- **Injection risk:** structured isolation and validation; if residual risk remains, report it and gate autonomous actions.
- **RCA difficulty:** expect low absolute accuracy (SOTA is ~25% on ORCA-bench medium); define success as relative improvement and grounding quality, not near-perfect accuracy.

---

## 12. Ethics, reproducibility, and disclosures

- Only public datasets are used. No internship or proprietary logs enter the project.
- Teacher-model outputs are machine-generated and clearly labeled; they are never presented as validated, metric-checked results.
- Record model versions, seeds, hyperparameters, dataset revisions, and prompt versions; release adapters and eval code where licenses permit.
- The gateway's terms of use, and those of each public model provider it routes to, apply; attribute outputs to the specific model that produced them. Only public benchmark logs are ever sent to the gateway, so routing to public providers exposes no private data.
- Log analysis consumes untrusted text; the service must not execute log-derived instructions, and human review remains in the loop for operational decisions.

---

## 13. Key references (SOTA used for rebasing)

**Reviews / benchmarks**
- Ma, Yang, Chen. *LLM4Log: A Systematic Review of LLM-based Log Analysis.* arXiv:2604.16359 (2026).
- Beck et al. *System Log Parsing with Large Language Models: A Review.* arXiv:2504.04877 (2025).
- Astekin, Hort, Moonen. *A Comparative Study on LLMs for Log Parsing.* ESEM 2024. arXiv:2409.02474.
- Cui et al. *LogEval: A Comprehensive Benchmark Suite for LLMs in Log Analysis.* arXiv:2407.01896.
- *OpenRCA 2.0: From Outcome Labels to Causal Process Supervision.* arXiv:2606.27154 (2026).
- *ORCA-bench: How Ready Are Language Model Agents for Oncall?* arXiv:2607.28545 (2026).
- Mudgal. *REFLEX: Reference-Free Evaluation of Log Summarization.* arXiv:2511.07458.
- Qin et al. *PMSS: A Label-Free Metric for Log Parser Evaluation.* SANER 2026. arXiv:2512.21811.

**Parsing SOTA**
- Zhong et al. *LogParser-LLM.* KDD 2024. arXiv:2408.13727.
- Wang, Huo. *EFParser: Small is Beautiful.* FSE 2026. arXiv:2601.22590.
- Yu et al. *MicLog (Qwen2.5-3B).* AAAI 2026. arXiv:2601.07005.
- Sun et al. *VarParser.* WWW 2026. arXiv:2601.22676.
- Shetaia, Kauffman. *DeepParse.* arXiv:2604.20553.
- Wang et al. *InferLog.* ICSE 2026. arXiv:2507.08523.
- Hodaeian et al. *TAILOR: Long-Tailed Log Parsing.* arXiv:2609.25261.

**Anomaly detection SOTA**
- Patel. *LLM-Enhanced Log Anomaly Detection: A Comprehensive Benchmark.* arXiv:2604.12218.
- Li et al. *Towards Understanding LLM-Based Log Anomaly Detection.* arXiv:2609.31371.
- Thompson Ocansey et al. *LogTinyLLM.* arXiv:2507.11071; *DP-FlogTinyLLM.* arXiv:2604.19118.
- Lim, Zhu, Pang. *Adapting LLMs for Parameter-Efficient Log Anomaly Detection (LogADReft).* PAKDD 2025. arXiv:2503.08045.
- Xu et al. *RationAnomaly (CoT SFT + RL).* arXiv:2509.14693.
- Yang, Harris. *LogLLaMA.* arXiv:2503.14849; Han et al. *LogGPT.* arXiv:2309.14482; Eje et al. *LogNEO.* arXiv:2606.08153.
- Wang et al. *FAME: Failure-Aware MoE.* ISSRE 2026. arXiv:2605.22779.
- Peng et al. *EnrichLog: Training-free RAG.* arXiv:2512.11997.
- Li et al. *LoRD: Model Calibration for Reliable Log Anomaly Detection.* ICDM 2026. arXiv:2608.17965.
- Liu et al. *LogPrompt.* ICPC 2024. arXiv:2308.07610.

**RCA / log agents**
- Goel et al. *eARCO.* arXiv:2504.11505.
- Patel et al. *TriCalRAG: On-Premise LLM RCA + RAG + 4-bit.* arXiv:2609.14762.
- Wang et al. *EviRCA.* arXiv:2609.19825; Begleiter et al. *Loom.* EMNLP 2026. arXiv:2609.02649.
- Huang et al. *OpsHarness.* arXiv:2608.25661; Qi et al. *R2Act.* arXiv:2607.04623.
- Kim et al. *Why Do AI Agents Systematically Fail at Cloud RCA?* arXiv:2602.09937.
- Coskuner et al. *LogRouter: Log Question Answering.* arXiv:2605.18015.

**Distillation / post-training**
- Qian et al. *The Quality-Utility Paradox.* ICML 2026. arXiv:2606.16152.
- Ye et al. *OPDSearch+ (on-policy distillation).* arXiv:2608.24310; Zhong et al. *SOD.* arXiv:2605.07725.
- Ye et al. *Select to Think (1.5B local sufficiency).* ICML 2026. arXiv:2604.26940.
- Cao et al. *Curriculum Learning-Guided Progressive Distillation.* arXiv:2605.11260.
- He et al. *Stage-Specific Data Sets for SFT-then-RL.* arXiv:2606.04466.
- Jawade, Wolfe. *TQLite: Multi-LLM Jury Distillation.* arXiv:2608.02975.
- Su et al. *MedThink: Teacher-Guided Reasoning Correction.* arXiv:2605.08094.
- Xu et al. *VibeThinker-3B.* arXiv:2606.16140.

**Security / efficiency**
- Karanjai et al. *LogInject: Context Contamination in LLM Log Analysis.* arXiv:2607.14493.
- de Campos et al. *Lossless Prompt Compression for Repetitive Data.* arXiv:2604.13066.
- *AnomalyGen.* arXiv:2504.12250.
</content>
</invoke>
