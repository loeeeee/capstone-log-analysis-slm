# ACCRE Cluster Resources — `<vunetid>` (group `<slurm-account>`)

What is available to *you* on Vanderbilt's ACCRE cluster, verified live over SSH on
**2026-10-11** from `login.accre.vu` (gateway `gw01.vm.accre.vu`, Rocky Linux 9.8).
Static/policy details come from the ACCRE wiki (`help.accre.vanderbilt.edu`, VUNetID
login required) and `vanderbilt.edu/accre`.

Re-verify any section with the commands in [§10](#10-how-to-re-verify).

---

## 1. Access

| Method | Endpoint | Notes |
|---|---|---|
| SSH (terminal) | `ssh <vunetid>@login.accre.vu` | Resolves to 4 gateways `129.59.197.181–.184` (gw00…, DNS round-robin). VUNetID + password, or SSH key (key auth from this laptop works). |
| Visualization Portal (browser) | `https://viz.accre.vu` | File explorer, in-browser terminal, job submission/monitoring, virtual desktop (`Interactive Apps > ACCRE Desktop`), JupyterLab, RStudio. |
| Jupyter cluster (browser) | separate service | Available to any VUNetID **without** a cluster account; has no access to your `/home`, Lmod modules, or SLURM. Use the Visualization Portal instead when you need cluster files/jobs. |
| File transfer | `scp` / `sftp` / `rsync` / FileZilla | e.g. `rsync -vz <src> <vunetid>@login.accre.vu:<dst>`; `aspera-cli` module for large transfers. |
| X11 GUI | `ssh -Y <vunetid>@login.accre.vu` | Needs XQuartz (Mac) / Xming+PuTTY X11 (Windows). Prefer portal desktops for heavy GUIs. |

Gateway specs (login node, `gw01.vm.accre.vu`): **16 cores, 125 GB RAM**, Rocky 9.8.
Use it for editing, `git`, data staging, and job submission only — running long/CPU-heavy
work directly on the gateway is against policy (submit a job instead).

> ⚠️ Use exactly `login.accre.vu`. `login.accre.vu.edu` / `login.accre.vanderbilt.edu`
> do not exist; on this laptop a wildcard DNS search domain resolves such typos to a
> local host and you get "Connection refused".

Internet egress from the cluster works (verified: `https://pypi.org` reachable), so
`pip`, `git clone`, `wget` from gateways are fine.

---

## 2. Your account, group and limits (live)

```
uid=961033(<vunetid>)  gid=20861(<slurm-account>)  groups=20861(<slurm-account>)
```

**Parent account `dsi_account`** (fairshare shared by all DSI groups):

| Fairshare (cores) | Max CPUs | Max memory | Max CPU-time |
|---|---|---|---|
| 192 | 960 | 9,600 GB | 92,160 core-hours |

Sibling groups under the same parent: `<slurm-account>` (you), `dsi_dgx`, `maiziezhou_lab`,
`maiziezhou_lab_phd`, `yang_lab`. New/guest groups start at fairshare 10 cores
(burst 16) — your group is well above that.

**SLURM accounts available to you** (from `slurm_resources`):

| Account | Partition | Access details |
|---|---|---|
| `<slurm-account>` | `batch` (default) | CPU batch jobs; bursting beyond fairshare allowed. |
| `<slurm-account>` | `batch_gpu` | **Only** `nvidia_rtx_a6000`; burst limit **2 GPUs** at a time (per job and per account). |
| `<slurm-account>` | `interactive` | QoS `debug_int`: 80 CPU / 960 GiB shared, **16 CPU / 192 GiB per user**, max 30 min. QoS `dsi_int`: 128 CPU / 997 GiB shared, no per-user cap. |
| `<slurm-account>` | `interactive_gpu` | QoS `debug_iacc`: 24 CPU / 302 GiB shared, up to **4 × `nvidia_rtx_a4000`**, max 30 min. |

Partition usage accounting is split per account suffix, so GPU usage does not hurt
your CPU priority, etc. Run `qosstate <QOS>` for live QoS usage; `showLimits -g <slurm-account>`
for group limits.

---

## 3. Compute partitions and hardware (live `sinfo`)

| Partition | Nodes (A/I/O/T) | Cores | GPUs | Walltime | Purpose |
|---|---|---|---|---|---|
| `batch` (default) | 378/0/9/**387** | 12,632 | — | max 14 days | Throughput-optimized; bursts allowed; queue is busy (**2,812 jobs** cluster-wide at check time, ~66% cores in use). |
| `interactive` | 9/22/1/32 | 1,576 | — | max 14 days | Immediate start with a QoS; no bursting; overprovisioned. |
| `batch_gpu` | 31/8/0/**39** | 2,928 | **200** | max 14 days | Batch GPU; ~52% GPUs in use at check time. |
| `interactive_gpu` | 1/6/0/7 | — | DGX + A4000 nodes | max 14 days | On-demand GPU debug sessions. |
| `reserved` | inactive | — | — | — | Reservations. |

**Node shapes:** 12–256 cores and 124 GB – 1.5 TB RAM per node. CPU generations
present: haswell, skylake, cascadelake (Intel), zen2/zen3/zen4/zen5 (AMD EPYC).
Target a generation with `#SBATCH --constraint=skylake` (etc.) if your binaries
need it — otherwise SLURM picks randomly and old/new mixes can break locally
compiled code ("Illegal instruction").

**GPU inventory** (`--gres` types, GPUs per node):

| GRES type | Nodes / GPUs | Partition | Available to you? |
|---|---|---|---|
| `nvidia_rtx_a6000` (48 GB) | ~25 nodes, 4–8 each | `batch_gpu` | ✅ **Yes — your only batch GPU** (limit 2). |
| `nvidia_rtx_a4000` (16 GB) | 3 nodes × 8 | `interactive_gpu` | ✅ via `debug_iacc` QoS (≤4, ≤30 min). |
| `nvidia_l40s` (48 GB) | 9 nodes × 8 | `batch_gpu` | ❌ not in your account. |
| `nvidia_h100_80gb` / `nvidia_h100_nvl` / `nvidia_h200` (HGX, 8/node) | hgx02, hgx03, gpu0085 | `batch_gpu` | ❌ |
| `nvidia_gh200` (Grace Hopper) | 2 | `batch_gpu` | ❌ |
| `nvidia_geforce_rtx_3090` | 1 × 2 | `interactive_gpu` | ❌ |

**Scheduling policies that affect you:**

- **Memory:** max **20 GiB per core**; a request above that is auto-inflated by
  adding cores (charged to your fairshare). Typical nodes have 6–8 GiB/core.
- **Walltime:** max **14 days** (`336:00:00`); default 30 min if unspecified.
  Aim for 12–48 h jobs; jobs > 48 h should be staged.
- **Queue:** max 30,000 jobs per user without special permission (cluster accepts 500,000).
  Thousands of very short jobs are discouraged — batch them.
- Bursting beyond fairshare is allowed in `batch`, **not guaranteed**, and may wait
  hours to days when the cluster is full (it was busy at check time).

---

## 4. Storage (live `accre_storage`)

| Path | Your quota | Hard limit | Used (2026-10-11) | Backed up? | Use for |
|---|---|---|---|---|---|
| `/home/<vunetid>` | 186.3 GiB | 232.8 GiB | 49.6 GiB | ✅ nightly tape (TiBS), 2× replication | Code, configs, small results. |
| `/nobackup/user/<vunetid>` | 186.3 GiB | 232.8 GiB | 32 KiB | ❌ | Scratch, intermediate data. |
| `/data/<slurm-account>` (group) | 14.6 TiB | 15.5 TiB | **12.4 TiB (85%)** | ✅ nightly | Shared datasets — **nearly full, coordinate before large writes**. |
| node-local `/tmp` | — | 10 GB per core allocated | — | ❌ | Fast temp files, virtualenvs (use `source setup_accre_runtime_dir`). |

File-count quota: 3,000,000 files (soft) / 3,500,000 (hard) per user on home and nobackup.

Other filesystems mounted cluster-wide:

- `/afs` — AuriStor (2 TB, VUnetID auth, encrypted, group-managed shares).
- `/lfs_roots/...` — LStore (35 PB low-cost object/bulk storage; backs S3-style object store).
- `/cvmfs/...` — CVMFS: Compute Canada software stack, OSG, CERN, Singularity images.
- `/data/hs/*` — lab NFS exports (not yours).
- `DORS` (GPFS) — currently in a **long outage**; storage requests go through a helpdesk ticket.

Check usage any time: `accre_storage` (shows quota, soft quota and hard limit).

---

## 5. Software and environment

- **Environment setup:** `setup_accre_software_stack` then `module load <name>`.
  ~**871 modules** available (Compute Canada-style stack over CVMFS).
- **Language runtimes:** `python/3.6 … 3.14` (e.g. `python/3.12.4` → **pip 24.0**),
  `scipy-stack/2023b–2026a` (numpy/scipy/pandas/matplotlib), R (`r-bundle-bioconductor`),
  MATLAB (`matlab/2020a–2025b`), Octave, Julia.
- **Compilers/libraries:** `gcc/12.3`, `gcc/13.3`, `gcc/14.3`, Intel compilers, foss
  toolchains (OpenMPI, OpenBLAS, FFTW), MKL.
- **CUDA:** hidden modules `cuda/12.2`, `cuda/12.6`, `cuda/12.9`, `cuda/13.2`
  (`module --show-hidden avail | grep cuda`). Driver is on the GPU nodes; only load
  what you need for building/compiling.
- **Containers:** `apptainer`/`singularity` (`/usr/bin/apptainer`, modules 1.2.4–1.4.5).
  Docker images can be converted; GPU-enabled containers supported; no root inside.
- **Other:** `vscode`, `blender`, `COMSOL`, `abaqus`, bioinformatics suite
  (bwa, samtools, gatk, STAR, blast, diamond, HMMER, …), `faiss`.
- **⚠️ No PyTorch / TensorFlow / JAX modules exist.** For ML work, create a venv and
  `pip install` (egress works), or use an Apptainer image:
  ```bash
  module load python/3.12.4
  python -m venv ~/venvs/llm && source ~/venvs/llm/bin/activate
  pip install torch  # CUDA wheels work on GPU nodes
  ```
- ACCRE does **not** install lab-specific custom software for free; self-managed
  installs only, or paid Research Software Engineer hours ($84/h subsidized).

---

## 6. Job submission quickstart (your accounts)

**CPU batch job (default partition):**
```bash
#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=batch
#SBATCH --account=<slurm-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --mail-user=you@vanderbilt.edu
#SBATCH --mail-type=END,FAIL

setup_accre_software_stack
module load python/3.12.4 scipy-stack/2025a
python my_script.py
```

**GPU job (your 2 × RTX A6000 burst limit):**
```bash
#SBATCH --partition=batch_gpu
#SBATCH --account=<slurm-account>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1   # type must be explicit; ≤2 total
```

**Immediate interactive session (128 cores / 997 GiB pool):**
```bash
salloc --partition=interactive --account=<slurm-account> --qos=dsi_int \
       --cpus-per-task=8 --mem=64G --time=04:00:00
# quick debug (shared 80-core pool, ≤16 cores/192 GB per user, 30 min):
salloc --partition=interactive --account=<slurm-account> --qos=debug_int \
       --cpus-per-task=4 --mem=16G --time=00:15:00
# interactive GPU debug (≤4 × A4000 total, 30 min):
salloc --partition=interactive_gpu --account=<slurm-account> --qos=debug_iacc \
       --gres=gpu:nvidia_rtx_a4000:1 --time=00:30:00
```

**Essential commands:**

| Command | Purpose |
|---|---|
| `sbatch script.slurm` / `squeue -u <vunetid>` / `scancel <id>` | submit / monitor / cancel |
| `sacct`, `rtracejob <id>` | accounting & resource usage of finished jobs |
| `sinfo`, `SlurmActive` | cluster status / live utilization |
| `slurm_resources` | your valid accounts, GPU types, QoS |
| `qosstate <qos>`, `qSummary -g <slurm-account>`, `showLimits -g <slurm-account>` | QoS/queue/limits |
| `accre_storage` | disk quotas |
| `module avail`, `module spider <name>`, `module --show-hidden spider <name>` | find software |

Environment variables in scripts: `$SLURM_JOBID`, `$SLURM_CPUS_ON_NODE`,
`$SLURM_ARRAY_TASK_ID`, `$SLURM_JOB_NODELIST`. Job arrays: `#SBATCH --array=1-100`.

---

## 7. Interactive and graphical resources

- **Interactive SLURM jobs** (`salloc`, above) — best for debugging and long shells;
  X11 via `salloc --x11` or `xalloc`.
- **Visualization Portal desktops** — `viz.accre.vu → Interactive Apps > ACCRE Desktop`
  (virtual Linux desktop in the browser), plus JupyterLab and RStudio servers launched
  as SLURM jobs.
- **Remote editors** — VS Code / Cursor over SSH already set up in `~/.cursor-server`.
- **X11 forwarding** — `ssh -Y` (slow off-campus; prefer portal desktops).

---

## 8. Getting more resources (pricing, FY2026 subsidized rates)

| Item | Subsidized (VU/VUMC) | Full price |
|---|---|---|
| CPU rent (fairshare) | $6/core/month (min 2 cores, 3-month term) | $16/core |
| GPU rent | $125/card/month (Level 1) · $250/card/month (Level 2) | $400 / $800 |
| `/data` storage | $7/TB/month (backed up) | $9/TB |
| `/nobackup` storage | $6/TB/month (not backed up) | $8/TB |
| S3 object storage | $5/TB/month | $7/TB |
| Support fee | $105/server (bulk plan required) | $400/server |
| RSE / software-engineering hours | $84/h | $153/h |

Requests go through the **PI Dashboard** (`dashboard.accre.vanderbilt.edu`) and **iLab**
service agreements, then a helpdesk ticket. To reach H100/L40S/H200 nodes you must rent
or purchase GPU capacity — they are not part of your current entitlement. Minimum ACCRE
membership is a 2-core CPU rent per year.

---

## 9. Support and training

- **Helpdesk:** `dashboard.accre.vanderbilt.edu` → open a ticket (also used for quota
  increases, backup restores, group/QoS changes).
- **Documentation:** `help.accre.vanderbilt.edu` (requires VUNetID login) — SLURM,
  GPUs, storage, containers, Jupyter, VS Code, Parallel Processing & Job Arrays.
- **Slack:** `accre-forum` workspace; **Open office hours** Mon & Tue 2–4 pm Zoom
  (Research Software Engineers); training modules on the PI Dashboard, in-person
  trainings in Hill Center.
- **AI/ML support:** dedicated page + embedded research scientists, DGX systems,
  ACCRE X exploratory program.

---

## 10. How to re-verify

```bash
ssh <vunetid>@login.accre.vu
slurm_resources                 # accounts, GPU types, QoS (§2)
sinfo -s                        # partition/node summary (§3)
sinfo -N -p batch_gpu -o "%12N %4c %8m %G"   # GPU nodes + GRES (§3)
accre_storage                   # quotas (§4)
setup_accre_software_stack && module avail 2>&1 | wc -l   # software (§5)
showLimits -g <slurm-account> && qosstate dsi_int        # group limits / QoS (§2)
```

**Snapshot caveats:** figures reflect a single check on 2026-10-11 (queue depth, GPU
utilization and free space change constantly). Wiki-sourced policy numbers (14-day
walltime, 20 GiB/core, 30k-job queue cap, guest 10-core fairshare) were confirmed
against live `sinfo`/`scontrol` output where possible.

---

## 11. What this means for the capstone (LoRA/QLoRA fine-tuning)

- **Your GPU budget:** 1–2 × RTX A6000 48 GB in `batch_gpu` (`<slurm-account>`), plus
  4 × A4000 16 GB for ≤30-min smoke tests via `debug_iacc`. QLoRA on a 1.5B–3B model
  fits comfortably on one A6000; 2 cards lets you train/eval in parallel or shard.
- **Data:** stage the curated log dataset under `/data/<slurm-account>` (group-shared, backed
  up) or `/nobackup/user/<vunetid>` for scratch — but **`/data/<slurm-account>` is at 12.4/14.6 TiB**;
  ask the lab before adding large files.
- **Env:** no torch module — build a venv with `python/3.12.4` + `pip install torch`
  (or an Apptainer image) and keep it in `~/venvs`.
- **Scheduling:** design runs as 12–48 h jobs (max 14 days), submit to `batch_gpu`
  with `--gres=gpu:nvidia_rtx_a6000:1`, and expect queue waits — the cluster had
  ~2,800 jobs and 66% CPU / 52% GPU utilization at check time.
- **Fallback:** evaluation/inference stays local on the CPU machine, as proposed in
  `docs/proposal/log_analysis_slm_proposal.md`.

---

## 12. Running the capstone post-training pipeline on ACCRE

Kit: `scripts/accre/` (sync, one-time env setup, SLURM job) driving the same
`scripts/run_post_training.sh` used for CPU pilots. Target: 1 × RTX A6000 48 GB
(`batch_gpu`, account `<slurm-account>`), which covers bf16 LoRA SFT + DPO for 1.5B and 3B
(see the VRAM table in `reports/7900xt_training_feasibility.md`; the A6000 has 2.4× the 7900 XT's memory).

```bash
# 0. local: produce the filtered pools (CPU), then stage code + ~50 MB data
./scripts/run_filter_ablations.sh
./scripts/accre/sync.sh push                     # needs an SSH key ACCRE accepts
# 1. on the gateway, once: venv + CUDA torch + pre-fetched models (compute jobs run offline)
ssh <vunetid>@login.accre.vu 'cd ~/capstone && bash scripts/accre/setup_env.sh Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct'
# 2. smoke (~minutes), then the full pipeline; 2 jobs may run at once (1.5B and 3B)
ssh <vunetid>@login.accre.vu 'cd ~/capstone && sbatch --time=00:45:00 --export=ALL,STAGES="sft_data sft eval_sft",EPOCHS=0.05,EVAL_LIMIT=20 scripts/accre/post_training.slurm'
ssh <vunetid>@login.accre.vu 'cd ~/capstone && sbatch scripts/accre/post_training.slurm && sbatch --export=ALL,BASE=Qwen/Qwen2.5-3B-Instruct scripts/accre/post_training.slurm'
# 3. local: pull adapters + eval outputs
./scripts/accre/sync.sh pull
```

The ≤30-min `interactive_gpu` A4000 QoS (`debug_iacc`) is the place to debug a failing
stage interactively: `salloc ... --gres=gpu:nvidia_rtx_a4000:1`, then run
`STAGES=... PY=~/venvs/capstone/bin/python bash scripts/run_post_training.sh`.

**Access (2026-12-02):** login is SSH key (first factor) + Okta push (second factor), so
every new connection prompts for 2FA. Open one shared master connection by hand, and
`sync.sh` (and any `ssh -S`) reuses it without prompting until it expires:

```bash
ssh -fN -M -S ~/.ssh/cm-accre -o ControlPersist=12h <vunetid>@login.accre.vu   # approve Okta once
ssh -S ~/.ssh/cm-accre <vunetid>@login.accre.vu 'squeue -u <vunetid>'               # no prompt
```

Gateway policy: the SSH client must be a managed Vanderbilt machine with the security agent;
otherwise use the viz portal or ask the helpdesk.

**Without SSH (2026-12-08): the Visualization Portal.** From this machine `login.accre.vu:22`
refuses connections. The portal's shell app does not help either: it opens a fresh SSH session
to `login.vm.accre.vu` that asks for the ePassword. The Files app and the Job Composer, however,
run as you on the portal host and need only the browser session, so they replace `sync.sh` and `sbatch`:

1. `./scripts/accre/bundle.sh` packs the `sync.sh push` file set into one tarball. Upload it to `~`
   with Files.
2. Put a job script in its own directory, e.g. `~/jobs/scaleup-7b/scaleup_7b.slurm`. Then use
   Job Composer > New Job > From Specified Path, and Submit.
   `scripts/accre/scaleup_7b.slurm` unpacks the bundle, fetches the model (compute nodes have
   egress), and `sbatch`es the GPU runs itself, so later jobs need no further portal steps.
3. Read logs under `~/capstone/logs/` with Files. Bring results back as a tarball, made by a
   small job, and download it with Files.

**CPU architecture:** `import torch` from the venv segfaulted on gpu0208 (amd_9965, job
15154512), while zen3 (gpu0082) and icelake (gpu0075) nodes ran fine. On 2026-12-08, however, SFT
died with "Illegal instruction" on the zen3 node gpu0301 (`amd_7713`, `x86-64v3`; job 15228109), after
the CUDA check had passed. Every good run so far was on an icelake node (gpu0070–0078), so
`post_training.slurm` now sets `--constraint=icelake`.

**Run knobs** (env for `run_post_training.sh`, passed via `sbatch --export=ALL,...`):
`VARIANT` (suffix for the SFT set and run ids), `ANOMALY_RATIO` (normal:abnormal cap, default 1.5),
`EXCLUDE_TASKS` (e.g. `rca`), `MINE_SAMPLES` (default 6), `EVAL_BATCH` (default 16). When two jobs
share an SFT set, build it locally (`STAGES=sft_data`), push, and leave `sft_data` out of the jobs' `STAGES`.
Wall time on one A6000 for the full pipeline: about 1 h (1.5B) and 1.3 h (3B).
