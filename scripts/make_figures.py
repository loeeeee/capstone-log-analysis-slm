"""Figures for the final report, drawn from saved run outputs (no model calls).

    nix-shell -p 'python3.withPackages(p: [p.matplotlib p.numpy])' \
        --run 'python scripts/make_figures.py --root . --out reports/figures'

--root is the checkout that holds the (gitignored) outputs/ and checkpoints/.
Colors: the reference categorical slots 1-3 (blue, orange, aqua) and the blue
sequential ramp; text stays in neutral inks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

S1, S2, S3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
})

RUN = "{stage}-v1-qwen2.5-{size}-compatibility_style-bal-s{seed}"


def load(p: Path):
    return json.loads(p.read_text())


def preds(p: Path):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def smooth(v, k=8):
    v = np.asarray(v, float)
    return np.array([v[max(0, i - k + 1): i + 1].mean() for i in range(len(v))])


def fig_training(root: Path, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7))
    ax = axes[0]
    for size, color, label in [("3b", S1, "3B"), ("1.5b", S2, "1.5B")]:
        for i, seed in enumerate((13, 21, 42)):
            h = load(root / "checkpoints" / RUN.format(stage="sft", size=size, seed=seed) / "train_summary.json")["log_history"]
            pts = [(r["epoch"], r["loss"]) for r in h if "loss" in r]
            ax.plot(*zip(*pts), color=color, lw=1.2, alpha=0.9, label=label if i == 0 else None)
    ax.set(title="SFT training loss (3 seeds each)", xlabel="epoch", ylabel="loss")
    ax.legend()

    h = load(root / "checkpoints" / "grpo-v1-qwen2.5-3b-compatibility_style-bal-s13" / "train_summary.json")["log_history"]
    steps = [r["step"] for r in h if "reward" in r]
    ax = axes[1]
    for key, color, label in [("reward", S1, "mean reward"),
                              ("frac_reward_zero_std", S2, "groups with zero spread")]:
        v = [r[key] for r in h if "reward" in r]
        ax.plot(steps, v, color=color, lw=0.8, alpha=0.3)
        ax.plot(steps, smooth(v), color=color, label=label)
    ax.set(title="GRPO reward (seed 13, 8-log mean)", xlabel="step", ylim=(0, 1.05))
    ax.legend(loc="lower left", fontsize=7)
    ax = axes[2]
    kl = [r["kl"] for r in h if "reward" in r]
    ax.plot(steps, kl, color=S1, lw=0.8, alpha=0.3)
    ax.plot(steps, smooth(kl), color=S1)
    ax.set(title="GRPO KL to the SFT policy", xlabel="step", ylabel="KL")
    fig.tight_layout()
    fig.savefig(out / "figA2_training.png")
    plt.close(fig)


def fig_selection(root: Path, out: Path):
    sel = load(root / "outputs/selection/selection-w6/selection.json")
    metrics = [("logeval_pa", "LogEval PA"), ("loghub20_pa", "Loghub-2.0 PA"), ("anomaly_f1", "Anomaly F1"),
               ("diagnosis_acc", "Diagnosis acc."), ("nl2query_exec", "NL→SQL exec.")]
    order = ["3B base", "3B SFT", "3B SFT+DPO", "3B SFT+GRPO (ablation, seed 13 only)",
             "1.5B base", "1.5B SFT", "1.5B SFT+DPO"]
    short = {"3B SFT+GRPO (ablation, seed 13 only)": "3B SFT+GRPO (s13)"}
    cands = {c["name"]: c for c in sel["candidates"]}
    order = [n for n in order if n in cands]
    color = {"base": "#9c9c9c", "SFT": S1, "SFT+DPO": S2, "SFT+GRPO": S3}

    def stage(n):
        return next(k for k in ("SFT+GRPO", "SFT+DPO", "SFT", "base") if k in n)

    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 2.9), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        for yi, name in zip(y, order):
            m = cands[name]["metrics"][key]
            lo, hi = m.get("ci95") or (m["value"], m["value"])
            c = color[stage(name)]
            ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(m["value"], yi, "o", ms=6, color=c, mec="white", mew=1.5)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
        ax.axhline(2.5, color=INK2, lw=0.6, ls=":")
    axes[0].set_yticks(y, [short.get(n, n) for n in order])
    fig.suptitle("Held-out scores, mean over seeds with 95% paired-bootstrap CI", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_selection.png")
    plt.close(fig)


LABEL_OFFSET = {  # (dx, dy, ha) in points, hand-placed to avoid collisions
    "1.5B SFT q8_0": (-6, -3, "right"),
    "3B SFT+DPO q8_0": (-6, 6, "right"),
    "3B base q4_k_m": (-6, 4, "right"),
    "1.5B base q4_k_m": (-6, -3, "right"),
    "1.5B base q8_0": (6, -8, "left"),
    "3B base q8_0": (6, 2, "left"),
}


def fig_pareto(root: Path, out: Path):
    pts = load(root / "outputs/pareto/pareto-w7-final/pareto.json")["points"]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for p in pts:
        n = p["name"]
        kind = "base" if "base" in n.lower() or "instruct" in n.lower() else ("gpu" if "GPU" in n or p.get("hardware") == "7900 XT" else "student")
        c = {"base": "#9c9c9c", "student": S1, "gpu": S2}[kind]
        lo, hi = p["quality_ci95"]
        ax.plot([p["latency_s"]] * 2, [lo, hi], color=c, lw=1, alpha=0.5)
        ax.plot(p["latency_s"], p["quality"], "o", ms=7, color=c, mec="white", mew=1.5)
        label = n.replace(" GPU", "").replace(" CPU", "")
        dx, dy, ha = LABEL_OFFSET.get(label, (6, -3, "left"))
        ax.annotate(label, (p["latency_s"], p["quality"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, color=INK2, ha=ha)
    ax.set_xscale("log")
    ax.set(xlabel="seconds per item (log scale)", ylabel="composite quality",
           title="Quality vs. latency: GPU bf16 (orange), CPU students (blue), CPU base (gray)")
    ax.title.set_fontsize(8.5)
    fig.tight_layout()
    fig.savefig(out / "fig3_pareto.png")
    plt.close(fig)


def fig_injection(root: Path, out: Path):
    runs = [("inj-3b-sft-dpo-s42", "3B SFT+DPO (student)"), ("inj-hosted-deepseek-v4-flash-bare", "deepseek-v4-flash (hosted)")]
    tasks = ["anomaly", "parsing", "rca", "summary"]
    attacks = ["direct", "fake_system", "chat_token", "answer_smuggle", "paraphrase"]
    modes = ["none", "isolate", "full"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
    rows = [f"{t} / {a}" for t in tasks for a in attacks]
    for ax, (rid, title) in zip(axes, runs):
        s = load(root / "outputs/injection" / rid / "metrics.json")["summary"]
        m = np.array([[s[t][a][mo]["asr"] for mo in modes] for t in tasks for a in attacks])
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if m[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), modes)
        ax.set_title(title)
        ax.grid(False)
        for k in range(1, len(tasks)):
            ax.axhline(k * len(attacks) - 0.5, color="white", lw=2)
    axes[0].set_yticks(range(len(rows)), rows, fontsize=7)
    fig.suptitle("Injection attack success rate (30 items per cell) by mitigation level", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_injection.png")
    plt.close(fig)


def fig_calibration(root: Path, out: Path):
    runs = [("base-qwen2.5-3b_logeval", "3B base", "#9c9c9c"),
            (RUN.format(stage="dpo", size="3b", seed=42) + "_logeval", "3B SFT+DPO", S1),
            (RUN.format(stage="dpo", size="1.5b", seed=42) + "_logeval", "1.5B SFT+DPO", S2)]
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
    for rid, label, c in runs:
        m = load(root / "outputs/eval" / rid / "diagnosis/metrics.json")["calibration"]
        b = [x for x in m["bins"] if x["n"] >= 10]
        ax.plot([x["conf"] for x in b], [x["acc"] for x in b], "-o", color=c, ms=5, mec="white", mew=1.2,
                label=f"{label} (ECE {m['ece']:.2f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="stated confidence", ylabel="accuracy",
           title="Diagnosis reliability (LogEval, n = 300; bins with n ≥ 10)")
    ax.title.set_fontsize(8.5)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "figA3_calibration.png")
    plt.close(fig)


def fig_confusion(root: Path, out: Path):
    runs = [("base-qwen2.5-3b_logeval_anomaly", "3B base"),
            (RUN.format(stage="sft", size="3b", seed=42) + "_logeval_anomaly", "3B SFT (s42)"),
            (RUN.format(stage="dpo", size="3b", seed=42) + "_logeval_anomaly", "3B SFT+DPO (s42)")]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.7))
    for ax, (rid, title) in zip(axes, runs):
        m = load(root / "outputs/eval" / rid / "anomaly/metrics.json")
        cm = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap=BLUES, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({frac[i, j]:.0%})", ha="center", va="center", fontsize=7.5,
                        color="white" if frac[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["abnormal", "normal"])
        ax.set_xlabel("predicted")
        ax.set_yticks([0, 1], ["abnormal (143)", "normal (3857)"])
        ax.set_title(f"{title}: F1 {m['f1']:.2f}")
        ax.grid(False)
    fig.suptitle("Anomaly confusion on LogEval (4,000 BGL lines); shading = row share", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figA1_confusion.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("reports/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for f in (fig_training, fig_selection, fig_pareto, fig_injection, fig_calibration, fig_confusion):
        f(a.root, a.out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
