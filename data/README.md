# Data

All datasets live under `data/` and are **gitignored** — nothing here is committed.
Everything is reproducible from `scripts/download_data.sh` plus the manual steps
listed at the bottom.

```
data/
├── raw/        # downloads (git clones, Zenodo archives + extracted logs)
│   └── _archives/   # original archives, kept for re-extraction
├── processed/  # parsed/chunked/retrieval-ready artifacts built by src/
├── teacher/    # teacher-model generations + filtered SFT/DPO datasets
└── splits/     # frozen held-out test split (fixed before any training)
```

## Downloading

```bash
./scripts/download_data.sh              # core tier: repos + small Loghub logs (~60 MB)
./scripts/download_data.sh --full       # + HDFS_v1 (1.47 GiB) and BGL (709 MiB)
./scripts/download_data.sh --huge       # + Thunderbird (29.6 GiB)
./scripts/download_data.sh --only BGL   # single dataset
./scripts/download_data.sh --list       # show all sources
./scripts/download_data.sh --force      # re-download everything
```

Downloads resume (`curl --continue-at -`), are idempotent, and are skipped when
the target directory already exists.

## Sources (core tier — fetched)

| Dataset | Local path | Source | Used for |
|---|---|---|---|
| Loghub (samples) | `raw/loghub/` | [logpai/loghub](https://github.com/logpai/loghub) | 16 systems, 2k-line samples + structured CSVs, parsing & anomaly prototyping |
| Loghub-2.0 | `raw/loghub-2.0/` | [logpai/loghub-2.0](https://github.com/logpai/loghub-2.0) | parsing benchmark: ground-truth structure, FGA/FTA/GA evaluation |
| LogEval | `raw/logeval/` (JSONs in `raw/logeval/dataset/`) | [LinDuoming/LogEval](https://github.com/LinDuoming/LogEval) | zero/few-shot eval sets: parsing, anomaly, diagnosis, summary (en/zh) |
| OpenRCA (harness) | `raw/openrca/` | [microsoft/OpenRCA](https://github.com/microsoft/OpenRCA) | RCA benchmark code, prompts, task specs (telemetry: see manual steps) |
| RCAEval | `raw/racaeval/` | [phamquiluan/RCAEval](https://github.com/phamquiluan/RCAEval) | RCA benchmark suite (data fetched by its own scripts) |
| Apache, Linux, Proxifier, Zookeeper, Mac, HealthApp | `raw/<name>/` | Zenodo record [8196385](https://zenodo.org/records/8196385) | labeled/unlabeled raw logs for parsing + anomaly baselines |

## Sources (large tiers — opt-in)

| Dataset | Tier | Download | Extracted | Local path | Used for |
|---|---|---|---|---|---|
| BGL | `--full` | 57 MiB zip | 709 MiB (`BGL.log`) | `raw/BGL/` | anomaly detection benchmark |
| HDFS_v1 | `--full` | 178 MiB zip | 1.47 GiB (`HDFS.log`) + `preprocessed/` labels | `raw/HDFS_v1/` | anomaly detection benchmark |
| Thunderbird | `--huge` | ~30 GB tarball | 29.6 GiB | `raw/Thunderbird/` | anomaly detection benchmark (only if needed) |

## Manual / pending sources

- **OpenRCA telemetry** (Telecom/Bank/Market, ~80 GB): the repo ships only code and
  `main/task_specification.json`. Fetch the telemetry from the
  [Google Drive link](https://drive.google.com/drive/folders/1wGiEnu4OkWrjPxfx5ZTROnU37-5UDoPM?usp=drive_link)
  and place it under `raw/openrca/dataset/` as documented in its README.
- **LogPub** (parsing benchmark used by LogParser-LLM): no public repository was
  found at setup time — locate the official release (or contact authors) and drop it
  under `raw/logpub/`. Do not invent a substitute; note the outcome in the report.
- **LogEval submissions**: `raw/logeval/` is the leaderboard front end; the evaluation
  sets themselves are the unpacked JSONs under `raw/logeval/dataset/`.
- **RCAEval data**: downloaded on first run by RCAEval's own scripts
  (see `raw/racaeval/README.md`), not by `download_data.sh`.

## Provenance & reproducibility

- Loghub / Loghub-2.0 archives come from **Zenodo record 8196385**; cite the
  Loghub (ISSRE'23) and Loghub-2.0 (ISSTA'24) papers when using them.
- Pin exact revisions of cloned repos when reporting results:
  `git -C data/raw/<repo> rev-parse HEAD` — or regenerate the full pinfile
  (`data/MANIFEST.txt`) with `./scripts/data_manifest.sh` after any download.
- Only public, research-permitted datasets are used (see each source's license);
  no proprietary or internship logs may enter this directory.
- Teacher-generated data must land in `data/teacher/` only, tagged as
  machine-generated (per the proposal's ethics section).

## Held-out splits and teacher data (W2–3)

- **`splits/held_out_test.jsonl` + `SPLITS_MANIFEST.json`**: frozen 20% held-out
  lines per Loghub-2.0 2k system (seed 13). Created by
  `./scripts/freeze_splits.sh` **before** any teacher generation; never used for
  teacher data or filtering. Changing it requires `--force` and invalidates
  comparability. Test: `tests/test_splits.py`.
- **`teacher/raw/<run_id>/<task>.jsonl`**: raw teacher traces with provenance
  (`model`, `prompt_version`, `temperature`, `machine_generated: true`),
  plus `config_snapshot.yaml`, `usage.jsonl`, `generation_summary.json`.
  Built by `scripts/generate_teacher_data.sh`; resumable per instance id.
- **`teacher/filtered/<strategy>/`**: filtered sets per ablation strategy, written
  by `scripts/run_filter_ablations.sh` into `outputs/filter_ablation/<run_id>/filtered/`.
- Teacher pools additionally exclude every log-line content that appears in any
  LogEval eval set (zero- and few-shot, EN+ZH) — LogEval stays eval-only.
