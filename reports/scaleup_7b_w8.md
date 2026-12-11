# W8: 7B scale-up (Qwen2.5-7B-Instruct, LoRA SFT + DPO)

**Date:** 2026-12-08. **Compute:** ACCRE, 1 × RTX A6000 48 GB per run, icelake nodes.
**Recipe:** the same as the W6 3B and 1.5B selection runs:
- the `compatibility_style-bal` SFT set (431 train / 36 val);
- LoRA r16 / α32 on all linear layers, bf16, 3 epochs;
- failure mining (6 samples), then DPO (sigmoid + SFT loss, β 0.1, lr 1e-5, 2 epochs);
- seeds 13, 21 and 42.

Only `BASE` changed.

## Result

7B SFT+DPO has the best composite, **0.593**. That is **+0.027 [+0.013, +0.041]** over the W6
pick (3B SFT+DPO, 0.566), and the interval excludes zero. Most of the gain is LogEval parsing (+0.10). Diagnosis
does not move with scale.

Selection table (`outputs/selection/selection-w8-7b/selection.md`, from
`configs/model_selection_w8_7b.yaml`). It uses the W6 rule and weights: 95% CIs from a 2000-draw
paired bootstrap over items, with seeds averaged. The 3B and 1.5B rows are identical to `selection-w6`.

| Candidate | LogEval PA | Loghub-2.0 PA | Anomaly F1 | Diagnosis acc | NL2Query exec | Composite | Δ vs best |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B SFT+DPO | 0.776 | 0.664 | 0.266 | 0.287 | 0.970 | **0.593** | — |
| 7B SFT | 0.783 | 0.662 | 0.250 | 0.287 | 0.970 | 0.590 | −0.002 [−0.006, +0.002] |
| 3B SFT+DPO (W6 pick) | 0.677 | 0.643 | 0.255 | 0.284 | 0.970 | 0.566 | −0.027 [−0.041, −0.013] |
| 3B SFT | 0.706 | 0.644 | 0.189 | 0.286 | 0.958 | 0.557 | −0.036 [−0.050, −0.021] |
| 1.5B SFT+DPO | 0.506 | 0.557 | 0.215 | 0.416 | 0.964 | 0.531 | −0.061 [−0.079, −0.043] |
| 7B base | 0.387 | 0.383 | 0.178 | 0.297 | 0.696 | 0.388 | −0.204 |
| 3B base | 0.357 | 0.253 | 0.111 | 0.247 | 0.554 | 0.304 | −0.288 |

Selection rule outcome: the cheapest candidate not significantly below the best is **7B SFT**.
DPO adds only +0.003 at 7B; at 3B it added +0.009.

**Per task, 7B SFT+DPO vs 3B SFT+DPO:**
- **LogEval parsing:** 0.68 → 0.78. This is the only task where the gain is clearly larger than item noise.
- **Loghub-2.0 parsing:** +0.02, within noise. Every fine-tuned model sits near 0.64–0.66 here.
- **Anomaly F1:** +0.01. It stays low (0.27) at every size.
- **Diagnosis:** flat at 0.29. The 1.5B models are still the best here (0.42), so the
  diagnosis gap comes from the data or recipe, not from capacity.
- **NL2Query:** saturated at 0.97 for every fine-tuned model.

**Why DPO matters less at 7B.** On seed 42, mining found 204 failure pairs for the 7B SFT model
against 300 for 3B. The other 7B seeds found 192 (s13) and 243 (s21). With fewer failures there is
less preference signal, which matches the smaller DPO effect.

**SFT validation loss** (36 val examples): 7B 0.386–0.395, against 3B 0.421–0.436.

## Cost

| | 3B (W6) | 7B |
|---|---|---|
| SFT, 3 epochs | 297 s (7900 XT) | 439–446 s (A6000) |
| Full SFT → DPO → eval job | ~1.3 h (A6000) | 46 min (s13, s21); 54 min with the base eval (s42) |
| bf16 weights | 6.2 GB | 15.2 GB |

The 7B pipeline fits one A6000 with the 3B batch settings (batch 4 × 2048 tokens, gradient
checkpointing); no settings changed.

## What this means for the deployed model

The deployed model is 3B SFT+DPO at q8_0 on CPU, at 4–8 min per 100 lines (final report §3). We did not export the 7B to GGUF
or measure it on CPU. At q8_0 it would be about 2.3× the 3B's weights. Decoding on CPU is bound by
memory bandwidth, so expect roughly that factor in latency.

The scale-up buys about +0.03 composite, almost all of it on LogEval parsing. Whether that is worth
it depends on the latency budget. For reference, the 3B's importance-matrix q4 recovered its
quality on CPU: 0.576 at 8.0 s/item, against 0.495 at 17.5 s/item for q8_0
(`reports/toolchain_w5_7.md`, §11 "imatrix q4"). End-to-end anomaly recall did not recover, so
q8_0 stays deployed. The next step is a 7B imatrix q4_k_m (about 4.7 GB), measured on the same
CPU Pareto and end-to-end windows.

**Caveat on Loghub-2.0 parsing.** 35 of the 120 parsing SFT rows repeat a held-out Loghub-2.0 line
word for word (found while building the imatrix calibration set, same §11 entry). All SFT models
here share that leak, including 7B, so the column is inflated for every fine-tuned row alike.

## Infrastructure notes

- **No SSH to the gateway from this machine** (`login.accre.vu:22` refused). Everything ran through
  the Visualization Portal's Files app and Job Composer. See
  `docs/accre/accre_cluster_resources.md` §12, `scripts/accre/bundle.sh` and
  `scripts/accre/scaleup_7b.slurm`.
- **"Illegal instruction" on a zen3 node.** SFT crashed on gpu0301 (`amd_7713`, job 15228109).
  `post_training.slurm` now sets `--constraint=icelake`.
- **Bus error on seed 13's first attempt** (job 15228134). It died while building the train set,
  having started at the same moment as seed 42, which was writing the same datasets cache. It reran
  cleanly as 15228157. The launcher now starts later seeds 10 min after the first.
- **`/nobackup` is over its soft quota.** Most of it is the teacher weights (`strata-data`, 196 GB
  on disk). The 7B cache is in `~/hf` instead.

## Artifacts (gitignored, in the main checkout)

- Adapters: `checkpoints/{sft,dpo}-v1-qwen2.5-7b-compatibility_style-bal-s{13,21,42}/adapter`
- Evals: `outputs/eval/{base-qwen2.5-7b,sft-v1-…-7b-…,dpo-v1-…-7b-…}_{logeval,logeval_anomaly,loghub20,nl2query}`
- DPO pairs: `data/dpo/sft-v1-qwen2.5-7b-compatibility_style-bal-s*`
- Job logs: `outputs/accre-logs/cap-7b-*.out`
- Selection: `outputs/selection/selection-w8-7b/`
