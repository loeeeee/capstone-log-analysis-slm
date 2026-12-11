# Baseline reproduction report: Drain on Loghub-2k via the Loghub-2.0 benchmark harness

**Status:** complete — 13/14 datasets reproduce the published numbers exactly; one
discrepancy (HDFS) is isolated to a preprocessing-config drift and documented below.
**Date:** 2026-10-11 · **Workstream:** toolchain / evaluation (W1 milestone: "reproduce a
published parser baseline, not as a contribution")

## 1. What was reproduced

| Item | Value |
|---|---|
| Published baseline | **Drain** (logpai Drain implementation, the classic cheap parsing baseline) |
| Benchmark | **Loghub-2.0** (Jiang et al., *A Large-scale Evaluation for Log Parsing Techniques: How Far are We?*, ISSTA 2024), 2k tier — 14 systems × 2,000 lines |
| Harness | The authors' own harness, `benchmark/evaluation/Drain_eval.py` (TA-Eval-derived; computes GA, PA, FGA, PTA, RTA, FTA), run unmodified |
| Published reference | `data/raw/loghub-2.0/RQs_experiments/RQ2/effectiveness_results.csv`, **Drain** column, 2k side of each `2k / full` cell |
| Metrics compared | GA (grouping accuracy), FGA (frequency-weighted GA), PA (parsing accuracy), FTA (F1 template accuracy) |
| Harness code | `logpai/loghub-2.0` @ `ac4aad2ea86f561e5a0acbc6587fa28b487259f9` (pinned in `data/MANIFEST.txt`) |

Scope note: the "full" side of each published cell needs the Loghub-2.0 full datasets
(Zenodo record 8275861, ~100 GB disk per upstream). That tier is not fetched in this repo
(`download_data.sh` core tier only), so this report reproduces the **2k tier** — the tier
that ships with the repo clone and that the upstream `demo.sh` uses for its 2k demo run.

## 2. Environment

| Component | Version |
|---|---|
| OS / arch | Linux 7.0.14-19-pve, x86_64 |
| Python | 3.13.7 (venv at `.venv/`) |
| numpy / pandas / scipy | 2.5.4 / 3.0.6 / 1.18.1 |
| regex / tqdm / chardet / natsort | 2026.9.29 / 4.70.1 / 7.6.0 / 8.4.0 |

Upstream `requirements.txt` pins 2023-era versions (numpy 1.24.4, pandas 2.0.3); the
harness and Drain ran **unmodified** on the modern stack — no code patches were needed
(the `scipy.misc.comb` → `scipy.special.comb` fallback is already handled upstream).
Runtime: well under one minute for all 14 datasets (Drain parse time 0.18–0.46 s per
dataset).

## 3. Procedure

```bash
./scripts/download_data.sh               # core tier (already present)
./scripts/reproduce_parser_baseline.sh   # runs the official harness + comparison
```

The script:

1. Ensures `.venv/` exists with the harness dependencies (uv-managed).
2. Runs the official harness with the oracle-template-correction ground truth that the
   upstream demo uses for the 2k tier:
   `cd data/raw/loghub-2.0/benchmark/evaluation && python Drain_eval.py -otc`
   → writes per-dataset structured CSVs + `result/result_Drain_2k/summary_[otc=True,...].csv`.
3. Compares the summary against the published RQ2 table:
   `python scripts/compare_loghub20_drain.py` → `outputs/baseline_reproduction/drain_2k_vs_published.{csv,md}`.

## 4. Results

Per-dataset values, `published / reproduced / Δ` (full machine-readable table in
`outputs/baseline_reproduction/drain_2k_vs_published.csv`):

| Dataset | GA | FGA | PA | FTA |
|---|---|---|---|---|
| Proxifier | 0.526 / 0.526 / +0.000 | 0.538 / 0.538 / +0.000 | 0.000 / 0.000 / +0.000 | 0.000 / 0.000 / +0.000 |
| Linux | 0.690 / 0.690 / +0.000 | 0.930 / 0.930 / +0.000 | 0.183 / 0.183 / +0.000 | 0.435 / 0.435 / +0.000 |
| Apache | 1.000 / 1.000 / +0.000 | 1.000 / 1.000 / +0.000 | 0.694 / 0.694 / +0.000 | 0.500 / 0.500 / +0.000 |
| Zookeeper | 0.967 / 0.967 / +0.000 | 0.854 / 0.854 / +0.000 | 0.497 / 0.497 / +0.000 | 0.354 / 0.354 / +0.000 |
| Hadoop | 0.948 / 0.948 / +0.000 | 0.820 / 0.820 / +0.000 | 0.269 / 0.269 / +0.000 | 0.276 / 0.276 / +0.000 |
| HealthApp | 0.780 / 0.780 / +0.000 | 0.351 / 0.351 / +0.000 | 0.231 / 0.231 / +0.000 | 0.109 / 0.109 / +0.000 |
| OpenStack | 0.733 / 0.733 / +0.000 | 0.117 / 0.117 / +0.000 | 0.018 / 0.018 / +0.000 | 0.018 / 0.018 / +0.000 |
| HPC | 0.887 / 0.887 / +0.000 | 0.753 / 0.753 / +0.000 | 0.635 / 0.635 / +0.000 | 0.366 / 0.366 / +0.000 |
| Mac | 0.786 / 0.786 / +0.000 | 0.797 / 0.797 / +0.000 | 0.217 / 0.217 / +0.000 | 0.199 / 0.199 / +0.000 |
| OpenSSH | 0.789 / 0.789 / +0.000 | 0.880 / 0.880 / +0.000 | 0.508 / 0.508 / +0.000 | 0.440 / 0.440 / +0.000 |
| Spark | 0.922 / 0.922 / +0.000 | 0.870 / 0.870 / +0.000 | 0.362 / 0.362 / +0.000 | 0.493 / 0.493 / +0.000 |
| Thunderbird | 0.955 / 0.955 / +0.000 | 0.773 / 0.773 / +0.000 | 0.046 / 0.046 / +0.000 | 0.248 / 0.248 / +0.000 |
| BGL | 0.963 / 0.963 / +0.000 | 0.833 / 0.833 / +0.000 | 0.342 / 0.342 / +0.000 | 0.211 / 0.211 / +0.000 |
| **HDFS** | 0.998 / 0.998 / +0.000 | 0.839 / 0.867 / **+0.028** | 0.500 / 0.354 / **−0.146** | 0.323 / 0.267 / **−0.056** |

Averages:

| Metric | Published avg row | Mean of published rows | Reproduced avg | Δ vs published avg |
|---|---|---|---|---|
| GA | 0.850 | 0.853 | 0.853 | +0.003 |
| FGA | 0.740 | 0.740 | 0.742 | +0.002 |
| PA | 0.320 | 0.322 | 0.311 | −0.009 |
| FTA | 0.280 | 0.284 | 0.280 | +0.000 |

**Match rate: 53/56 metric cells exact (Δ = 0.000 at the published 3-decimal precision);
13/14 datasets exact on all four metrics.** All average deltas are explained entirely by
HDFS: e.g. the PA gap is (0.354 − 0.500)/14 = −0.010 ≈ −0.009 observed. The small GA
offset (+0.003) is internal rounding in the published artifact: the published "Average GA"
row (0.850) already differs by that amount from the mean of its own per-dataset rows
(0.853), which our run matches exactly.

## 5. The HDFS discrepancy: cause isolated

Reproduced (current repo settings) vs published, HDFS only:

| | GA | FGA | PA | FTA |
|---|---|---|---|---|
| Published Drain (2k) | 0.998 | 0.839 | 0.500 | 0.323 |
| Reproduced, `Drain_benchmark.py` HDFS settings (`rex=[blk_-?\d+, IPv4]`, st=0.5) | 0.998 | 0.867 | 0.354 | 0.267 |

Ruled out as causes:

- **Ground-truth variant.** Scoring the same Drain output against the loghub-2.0
  original GT, the loghub-2.0 corrected GT (`-otc`), and the logpai/loghub HDFS GT
  (which keeps `blk_<*>` in templates): the two loghub-2.0 variants give identical
  scores; the logpai/loghub variant gives PA=0.000/FTA=0.000 — none yields the published
  row.
- **Data drift.** `HDFS_2k.log` in `logpai/loghub` and `loghub-2.0` is byte-identical
  except CRLF vs LF line endings.
- **Similarity threshold.** st ∈ {0.4, 0.5} under the current settings gives the same
  reproduced scores; st=0.6 collapses FGA (0.169), so threshold tuning is not the cause.

Isolated cause — the HDFS preprocessing regex list. Same Drain implementation, same
data, same GT (loghub-2.0 corrected), varying only `rex`:

| HDFS `rex` | GA | FGA | PA | FTA | Matches published? |
|---|---|---|---|---|---|
| `[blk_-?\d+, IPv4]` (repo setting) | 0.998 | 0.867 | 0.354 | 0.267 | no |
| `[]` (no preprocessing) | 0.998 | 0.839 | 0.500 | 0.323 | **yes** |
| `[blk_-?\d+]` only | 0.998 | 0.839 | 0.500 | 0.323 | **yes** |
| `[IPv4]` only | 0.998 | 0.839 | 0.354 | 0.258 | no |
| Published Drain row | 0.998 | 0.839 | 0.500 | 0.323 | — |

**Conclusion:** the published Drain HDFS row was generated with a run in which the IPv4
preprocessing regex was not applied — i.e., a different HDFS entry in the benchmark
settings than the one currently checked into `logpai/loghub-2.0` (the repo's history is
shallow at the pinned SHA, so the exact earlier revision cannot be inspected locally).
The current harness + current settings are self-consistent and deterministic; the
published artifact contains a single-dataset configuration drift relative to the current
repo state. (Circumstantial support: on HDFS, the published Drain row also coincides with
parser-independent behavior — several other parsers share its FGA/FTA values — while the
drifted run's PA/FGA sit on the same values as the published AEL row.)

## 6. Secondary observations

- **`-otc` is score-invariant for Drain on the 2k tier.** Running the harness with and
  without `-otc` produces identical GA/PA/FGA/PTA/RTA/FTA on all 14 datasets. The flag
  only swaps the GT template file; for Drain's 2k outputs the original and corrected
  2k GTs score identically.
- **Modern-stack determinism.** Despite the 2023-era pins upstream, Drain + the
  evaluator are fully deterministic on Python 3.13 / pandas 3.0 — 53/56 cells match at
  exact 3-decimal precision, so this reproduction doubles as a regression anchor for our
  own harness import.
- **Loghub-2.0 2k GT generalizes templates** (e.g. HDFS `blk_<*>` → `<*>`) relative to
  the original logpai/loghub 2k GT. Any parser evaluated against logpai/loghub's HDFS GT
  instead will score PA/FTA ≈ 0 — dataset choice matters as much as parser choice.

## 7. Impact on the capstone

1. **Harness anchor established.** The FGA/FTA/GA metric implementations we will import
   into `src/capstone/eval/` are now validated end-to-end against a published artifact:
   exact recovery on 13/14 systems, and the one gap is explained rather than mysterious.
2. **Baseline pinned for parsing.** When Drain/Drain3 serves as the cheap parsing
   baseline in later weeks, cite this reproduction: default = current repo settings
   (with IPv4 regex); state explicitly which HDFS variant is used when comparing against
   the published RQ2 table.
3. **Config-drift lesson adopted.** Benchmark settings files (log formats, regexes,
   thresholds, GT variant) go into `configs/` with the same pinning discipline as
   `data/MANIFEST.txt` — published numbers are only comparable under identical configs.

## 8. Artifacts

| Artifact | Path |
|---|---|
| One-command reproduction | `scripts/reproduce_parser_baseline.sh` |
| Comparison utility | `scripts/compare_loghub20_drain.py` |
| Comparison table (run artifact, gitignored) | `outputs/baseline_reproduction/drain_2k_vs_published.{csv,md}` |
| Harness run outputs (gitignored) | `data/raw/loghub-2.0/result/result_Drain_2k/` (structured CSVs + summary), `data/raw/loghub-2.0/result/Drain_2k_complex=0_frequent=0.csv` |
| Published reference (pinned clone) | `data/raw/loghub-2.0/RQs_experiments/RQ2/effectiveness_results.csv` @ `ac4aad2` |

## 9. Follow-ups (out of scope here)

- Reproduce the **full-tier** (Loghub-2.0 full) Drain column: fetch Zenodo 8275861 into
  `data/raw/loghub-2.0/full_dataset/`, then `python Drain_eval.py -full` (upstream demo
  estimates 2–3 h for Drain on the full tier).
- Port the validated GA/FGA/PA/FTA computations into `src/capstone/eval/` as the
  project's metric harness, with this reproduction as its regression fixture.
- Revisit the LogPub note in `data/README.md`: still no public release located at setup
  time; not needed for this baseline.
