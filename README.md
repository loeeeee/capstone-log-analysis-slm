# Distilling and Preference-Aligning a Local Small Language Model for End-to-End Log Analysis

**One 3B model, running on a CPU, does the whole log-analysis stack.** It covers template parsing, anomaly
detection, fault diagnosis, incident summarization and natural-language-to-SQL, with no hosted
LLM at inference time. We distilled a hosted teacher into Qwen2.5 students using LoRA SFT on
compatibility-filtered data, then applied preference optimization (DPO, with GRPO as an
ablation). The deployed model is served through a FastAPI service and review dashboard, with a
prompt-injection guard.

**Team:** [@loeeeee](https://github.com/loeeeee) (post-training) · [@ekkkasumi](https://github.com/ekkkasumi) (toolchain and evaluation)

| | |
|---|---|
| 📄 **Final report** | [`reports/final/final_report.md`](reports/final/final_report.md) (the PDF is submitted separately; rebuild it with `scripts/build_report.sh`) |
| 🧭 **Proposal and gap analysis** | [`docs/proposal/log_analysis_slm_proposal_rebased.md`](docs/proposal/log_analysis_slm_proposal_rebased.md) (v2; [v1](docs/proposal/log_analysis_slm_proposal.md)) |
| 📊 **Figures** | [`reports/figures/`](reports/figures/) |
| 🧪 **Tests** | `pytest`: 109 passed; tests that need downloaded data skip when it is absent |

---

## Headline results

**Deployed model: 3B SFT+DPO (seed 42), GGUF `q8_0`, 3.3 GB, CPU only.**

| Candidate | LogEval parsing | Loghub-2.0 parsing | Anomaly F1 | Diagnosis | SQL exec. | **Composite** |
|---|---:|---:|---:|---:|---:|---:|
| 3B base | 0.36 | 0.25 | 0.11 | 0.25 | 0.55 | 0.304 |
| 3B SFT | 0.71 | 0.64 | 0.19 | 0.29 | 0.96 | 0.557 |
| **3B SFT+DPO (selected)** | 0.68 | 0.64 | 0.26 | 0.28 | 0.97 | **0.566** |
| 7B SFT+DPO (scale-up) | 0.78 | 0.66 | 0.27 | 0.29 | 0.97 | 0.593 |
| `deepseek-v4-flash` zero-shot (hosted) | 0.60 | 0.58 | – | 0.36 | 0.50 | – |

Scores are held-out means over three seeds. The model was selected by a rule fixed in advance,
with 95% paired-bootstrap confidence intervals ([report §3.1](reports/final/final_report.md)).

- **SFT is the main gain:** the 3B composite rises from 0.30 to 0.56. Parsing roughly doubles,
  and SQL execution accuracy reaches 0.96. The student beats the hosted model on parsing and SQL.
- **Preference optimization adds little:** DPO adds +0.009, and that lead comes from one of three
  seeds. GRPO reaches about a third of DPO's gain, and at 7B DPO adds only +0.003.
- **End to end on raw BGL logs (CPU, guard on):** the model finds every gold alert (line F1
  0.72). On a live stream it keeps up with BGL's real log rate, with alerts a few minutes late.
- **Honest weak spots:**
  - Diagnosis does not improve with training or with size.
  - Stated confidence is badly calibrated.
  - Plain 4-bit quantization breaks the 3B model.
  - The guard blocks every injection its scanner sees, but a paraphrased attack written to evade
    the scanner still gets through.

### What the project set out to answer

| Gap | Question | Answer |
|---|---|---|
| G1 | Can one 1.5–3B model do all five tasks? | Yes for parsing, SQL and in-domain anomaly detection; not for diagnosis |
| G2 | Does preference optimization help on log tasks? | Barely, at 100–190 failure-mined pairs |
| G3 | Does teacher-data filtering matter? | Yes: agreement with ground truth rises from 0.57 to 1.00 vs. volume-matched random |
| G4 | Are answers grounded and calibrated? | Not calibrated (diagnosis ECE ≈ 0.46); DPO may cost summary groundedness |
| G5 | What does CPU deployment cost? | 3.3 GB at 8-bit; 4–8 min per 100 lines in batch; keeps up with a live stream at BGL's rate |
| G6 | Is it robust to prompt injection? | Only with the guard; the scanner-evading paraphrase is the remaining risk |

---

## How it works

```mermaid
flowchart LR
    subgraph Training
        T[Hosted teacher<br/>via LiteLLM gateway] --> F[Compatibility filters<br/>schema · labels · SQL exec · grounding]
        F --> SFT[LoRA SFT<br/>Qwen2.5 1.5B/3B/7B]
        SFT --> M[Failure mining<br/>6 samples per prompt]
        M --> DPO[DPO<br/>GRPO ablation]
        DPO --> Q[Merge + GGUF<br/>q8_0 for CPU]
    end
    subgraph Service
        L[Raw logs / live stream] --> D[Drain3 parsing]
        D --> A[Anomaly triage<br/>once per template]
        A --> W[Incident windows]
        W --> R[Retrieval of<br/>similar incidents]
        R --> S[Summary + diagnosis]
        S --> G[Guard: isolate · validate<br/>abstain · scan]
        G --> UI[FastAPI + dashboard]
    end
    Q -.llama.cpp.-> A
```

Every finding is marked **accepted**, **abstained** (confidence below 0.5) or **rejected**
(failed validation). Log text is always treated as untrusted data, never as instructions.

---

## Quick start

### 1. Install

```bash
uv venv .venv && source .venv/bin/activate          # or python -m venv .venv (Python ≥ 3.10)
uv pip install -e ".[dev,training,service]"          # core + Drain3 + FastAPI
pytest                                               # 109 passed, data-dependent tests skip
```

For training or evaluating with Hugging Face models, install PyTorch for your hardware first
(CUDA, ROCm or CPU), then add `uv pip install -e ".[post]"`.

### 2. Try the service (no model needed)

```bash
python -m capstone.api --backend heuristic           # dashboard at http://127.0.0.1:8000/
```

### 3. Run it with the trained model

The deployed model is on Hugging Face:
[loeee/log-analysis-slm-3b-GGUF](https://huggingface.co/loeee/log-analysis-slm-3b-GGUF).
[llama.cpp](https://github.com/ggml-org/llama.cpp) downloads and serves it in one command;
then point the service at it:

```bash
llama-server -hf loeee/log-analysis-slm-3b-GGUF:Q8_0 --port 8080
python -m capstone.api --backend openai --base-url http://127.0.0.1:8080
# optional: --stream for live ingestion (POST /stream/lines), or --tail /var/log/app.log
```

```bash
curl -s localhost:8000/analyze -H 'content-type: application/json' \
     -d '{"logs": "<paste raw log lines here>"}' | jq .
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Review dashboard |
| `POST /analyze` | Full pipeline: parse → triage → incidents → summary and diagnosis |
| `POST /query` | Natural-language question over logs (NL → SQL) |
| `POST /task/{task}` | A single task: parsing, anomaly, rca, summary or nl2query |
| `POST /stream/lines`, `GET /stream/status`, `GET /stream/windows` | Live ingestion |
| `GET /health` | Model, guard and abstention settings |

Scripted demos: [`scripts/demo_service.sh`](scripts/demo_service.sh) sends a real BGL window
with a planted injection, and [`scripts/demo_stream.sh`](scripts/demo_stream.sh) replays a live
stream.

---

## Reproducing the results

All datasets are public and re-downloadable; none are committed. See
[`data/README.md`](data/README.md) for sources, licences and the manual steps.

```bash
# Data and the frozen held-out split (fixed before any training)
./scripts/download_data.sh --full
./scripts/freeze_splits.sh

# Teacher data: needs an OpenAI-compatible gateway (CAPSTONE_GATEWAY_* env or configs/llm_gateway.yaml)
./scripts/generate_teacher_data.sh            # --mock for an offline dry run
./scripts/run_filter_ablations.sh             # volume vs. compatibility filtering

# Post-training: SFT -> eval -> failure mining -> DPO -> eval
BASE=Qwen/Qwen2.5-3B-Instruct STRATEGY=compatibility_style ./scripts/run_post_training.sh

# Model selection, injection robustness, CPU Pareto
python -m capstone.eval.select
python -m capstone.eval.injection --backend openai --limit 30
./scripts/run_pareto.sh

# CPU export of the selected model (DPO adapter stacks on the SFT adapter)
BASE=Qwen/Qwen2.5-3B-Instruct NAME=3b-sft-dpo-s42 \
ADAPTERS="checkpoints/sft-v1-qwen2.5-3b-compatibility_style-bal-s42/adapter checkpoints/dpo-v1-qwen2.5-3b-compatibility_style-bal-s42/adapter" \
./scripts/export_gguf.sh

# Figures and report PDF from saved outputs (no model calls)
./scripts/build_report.sh
```

Training ran on NVIDIA A6000s (Vanderbilt ACCRE cluster, Slurm scripts in
[`scripts/accre/`](scripts/accre/)) and on an AMD RX 7900 XT ([`scripts/birch/`](scripts/birch/)).
Seeds, hyperparameters and prompt versions are in [`configs/`](configs/); upstream repo SHAs
and archive checksums are pinned in [`data/MANIFEST.txt`](data/MANIFEST.txt).

---

## Models and artifacts

Model weights are published on Hugging Face:

| Artifact | Where | Contents |
|---|---|---|
| **Deployed model** | [loeee/log-analysis-slm-3b-GGUF](https://huggingface.co/loeee/log-analysis-slm-3b-GGUF) | 3B SFT+DPO (seed 42), GGUF `q8_0`, 3.3 GB |
| **LoRA adapters** | [loeee/log-analysis-slm-adapters](https://huggingface.co/loeee/log-analysis-slm-adapters) | 24 adapters: 1.5B, 3B and 7B; SFT, DPO and GRPO; seeds 13, 21 and 42; follow-up ablations. Each holds `adapter/`, `train_config.yaml` and `train_summary.json`. The model card shows how to load them. |

To use the scripts with local copies, place them where the scripts expect them: the GGUF in
`checkpoints/gguf/`, and the adapter folders in `checkpoints/`
(`hf download loeee/log-analysis-slm-adapters --local-dir checkpoints`).

Run outputs (`outputs/`, which [report Appendix B](reports/final/final_report.md) maps to each
result) and generated data (`data/teacher/`, `data/dpo/`, `data/splits/`: machine-generated
teacher traces, DPO pairs and the held-out split) are not in git and are provided separately.

---

## Repository layout

```
├── src/capstone/
│   ├── parsing/      Drain3 adapter
│   ├── retrieval/    chunking + similar-incident index
│   ├── training/     teacher generation, filters, SFT, DPO pairs, DPO, GRPO, attacked-input SFT
│   ├── eval/         harness, metrics (parsing, anomaly, RCA, summary, calibration, grounding),
│   │                 injection, end-to-end, streaming replay, Pareto, model selection
│   ├── inference/    analyzer pipeline, backends (llama.cpp / HF / heuristic), guard, streaming
│   ├── llm/          OpenAI-compatible gateway client
│   ├── api/          FastAPI service
│   └── dashboard/    review dashboard (static HTML)
├── configs/          experiment configs, prompt packs, selection rules
├── scripts/          data, training, evaluation, export and report pipelines
├── tests/            pytest suite
├── reports/
│   ├── final/        final report (PDF + Markdown)
│   ├── figures/      report figures
│   └── *.md          weekly technical reports (below)
├── docs/             proposal (v1, v2), capstone template and project descriptions, cluster notes
└── data/             README + manifest (datasets themselves are downloaded, not committed)
```

### Technical reports

| Report | Covers |
|---|---|
| [`baseline_reproduction_loghub20_drain.md`](reports/baseline_reproduction_loghub20_drain.md) | Drain reproduction on Loghub-2.0 (53 of 56 published cells match) |
| [`teacher_data_pipeline_w2_3.md`](reports/teacher_data_pipeline_w2_3.md) | Teacher pipeline and filters |
| [`teacher_data_qwen.md`](reports/teacher_data_qwen.md) | Real-teacher batches (v1–v3), filter fixes, recommended data settings |
| [`eval_harness_w2_3.md`](reports/eval_harness_w2_3.md) | Evaluation harness and hosted zero-shot reference |
| [`post_training_w4_5.md`](reports/post_training_w4_5.md) | SFT, failure mining, DPO |
| [`toolchain_w5_7.md`](reports/toolchain_w5_7.md) | Service, guard, injection, Pareto, end-to-end and follow-ups (§11) |
| [`scaleup_7b_w8.md`](reports/scaleup_7b_w8.md) | 7B scale-up over three seeds |
| [`compute_birch.md`](reports/compute_birch.md), [`7900xt_training_feasibility.md`](reports/7900xt_training_feasibility.md) | Compute decisions |

---

## Limitations

- Anomaly evaluation uses BGL alert types that the training data covers, so it is
  in-distribution.
- Loghub-2.0 parsing scores are inflated for every fine-tuned model: 35 of the 120 parsing
  training rows repeat a held-out line word for word.
- The 7B model was evaluated only on GPU.

The full discussion and next steps are in [report §5](reports/final/final_report.md).

## Ethics and reproducibility

- **Public data only:** no proprietary or internship logs.
- **Leakage control:** the held-out split was frozen before any teacher generation or training.
- **Machine-generated labels:** teacher and judge outputs are labeled as machine-generated and
  are never reported as verified results.
- **Human in the loop:** the service never executes instructions found in logs, and operational
  decisions stay with a human reviewer.
