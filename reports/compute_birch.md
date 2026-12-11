# Decision: finish the GPU runs on birch while ACCRE is down

**Date:** 2026-12-07 · **Status:** decided; environment set up and calibrated.

## Context

ACCRE is offline. The runs it still owed are in `reports/toolchain_w5_7.md` §5:

- the W6 seed runs (SFT+DPO, 1.5B and 3B, seeds 13/21/42);
- the GRPO ablation;
- `inj-3b-sft`, the student injection run;
- `inj-teacher-bare`, the teacher injection rerun.

The 7900 XT VM `bronx` does not answer ("no route to host").

The W4 adapters are already local (`.claude/worktrees/w4-sft/checkpoints`). So is the W4
single-seed selection, which picks 3B SFT. The project can therefore finish without new
training, but then the seed variance and the GRPO ablation would be missing.

## Decision

1. **GPU work moves to birch** (`birch.example.internal`, <lan-ip>):
   - Hardware: a Radeon RX 7900 XT (gfx1100, 20 GB VRAM), an i9-13950HX with 32 threads,
     15 GB RAM and 236 GB of free disk.
   - It is the same GPU model `reports/7900xt_training_feasibility.md` rated GO for LoRA
     SFT and DPO.
2. **CPU work stays on allegany:** GGUF export, the CPU Pareto, the demo, selection and
   reports.
3. **Run order on birch:**
   1. 3B seeds 13, 21, 42;
   2. 1.5B seeds 13, 21, 42;
   3. `inj-3b-sft`;
   4. GRPO, only if time is left.

   Each run is SFT+DPO with its evals.
4. **Fallback:** if a run does not finish by the team's cutoff, select on whatever seeds
   exist. Report missing seeds as single-seed with item-bootstrap CIs, and report GRPO as
   not run. Do not change the selection rule.
5. **Teacher injection rerun:**
   - The teacher was served by Strata on ACCRE and does not fit birch.
   - If the LiteLLM gateway key becomes available, run `inj-teacher-bare` through the
     gateway.
   - Otherwise report the §9 run with its caveat.

## Why birch, and its limits

| | birch | ACCRE (W4 runs) |
|---|---|---|
| GPU | RX 7900 XT, 20 GB | RTX A6000, 48 GB |
| Precision | bf16 LoRA (`quantization: none`, same as ACCRE) | bf16 LoRA |
| bf16 matmul (smoke test) | 44.1 TFLOPS | n/a |
| 1.5B SFT speed (bal set) | 2.1 samples/s* | 6.4 samples/s |
| 1.5B SFT, 3 epochs | about 10 min (estimate) | 203 s |
| 3B SFT speed (bal set) | 4.39 samples/s | n/a |
| 3B SFT, 3 epochs / DPO, 2 epochs | 294 s / 166 s | n/a |
| 3B full run (SFT, eval, mine, DPO, eval), seed 13 | **2549 s (42.5 min)** | about 70 min of eval and mining alone |

\*Measured on a 0.1-epoch run (3 steps, start-up included), so it understates the real speed.
On ACCRE, evaluation and failure mining took most of each run's wall time (about 40 min for
1.5B and 70 min for 3B). On birch the first 3B run (`3b-bal-s13`) took 42.5 min end to end,
of which training was under 8 min; the rest was generation for eval and mining.

**Limits:**
- **birch is a personal desktop.** A run needs the GPU free; `run.sh` refuses to start
  below 16 GB of free VRAM.
- **Logging out kills a run.** Linger is off, so a job stops if the user logs out.
  `sudo loginctl enable-linger <user>` would remove that limit.
- **RAM is tight** at 15 GB. Close the browser and games while a run is going.
- **No bitsandbytes.** It is not needed because training does not use quantization.
- **The ROCm runtime prints `(null): No such file or directory`.** This message is
  harmless.

## Setup on birch (done)

- **Project:** `~/Projects/slm-rca`, staged from allegany with rsync: the code plus the
  data the pipeline reads.
  - `data/sft` and `data/dpo` came from the `w4-sft` worktree.
  - Do not touch `~/Projects/capstone` on birch. It is an unrelated repo.
- **Environment:** a `.venv` with Python 3.12 and torch 2.14.1+rocm7.2 (HIP 7.2), plus
  transformers 5.26, peft 0.22 and trl 1.19. Both Qwen2.5 base models are in
  `~/.cache/huggingface`.
- **Scripts** (`scripts/birch/`):

  | Script | What it does |
  |---|---|
  | `setup_env.sh` | Builds the venv and downloads the models |
  | `smoke.sh` | Checks the GPU, a bf16 matmul and SDPA |
  | `sync.sh push\|pull` | The same file set as the ACCRE sync |
  | `run.sh` | Runs `scripts/run_post_training.sh` as a transient `systemd-run --user` unit, logging to `logs/<name>.log` |

- **Calibration run:** `sft-v1-calib-1.5b-compatibility_style-bal` (stages `sft eval_sft`,
  `EPOCHS=0.1`, `EVAL_LIMIT=20`) finished in 120 s. It is not a selection candidate.

## Commands

```bash
# on birch, one run at a time (the GPU fits one)
cd ~/Projects/slm-rca
VARIANT=bal SEED=13 BASE=Qwen/Qwen2.5-3B-Instruct STAGES='sft eval_sft mine dpo eval_dpo' \
    bash scripts/birch/run.sh
tail -f logs/<name>.log                 # "exit 0 wall Ns" marks the end

# on allegany, after runs finish
./scripts/birch/sync.sh pull
python -m capstone.eval.select --config configs/model_selection_w6.yaml --run-id selection-w6
```
