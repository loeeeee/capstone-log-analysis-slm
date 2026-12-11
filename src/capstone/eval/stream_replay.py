"""Replay a labeled log into the running service's live-ingestion endpoint and measure it.

Pushes lines of a contiguous BGL slice (label column stripped) to `POST /stream/lines` in
micro-batches, on a schedule: a constant `--rate` (lines/s), or the log's own timestamps sped up
by `--speedup` (keeps BGL's bursts). After the last line it flushes the open window and waits for
the service to drain its backlog, then scores what it got back:

* **keeps up?** dropped windows/lines (bounded queue overflowed), the backlog after the last line
  (`drain_s`: last line sent -> last window processed), and per-window lag (first line of the
  window arrived -> its result ready) by thirds of the run, so a growing lag is visible;
* **quality**: line-level P/R/F1/MCC against the BGL alert tags (`unknown` and dropped lines count
  as predicted normal), plus the share of lines left `unknown`.

    python -m capstone.eval.stream_replay --url http://127.0.0.1:8001 --start 0 --lines 2000 --rate 6 \
        --run-id stream-q8-rate6

Caveat (as for capstone.eval.e2e): BGL alert types overlap the training pool.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from capstone.eval.metrics import anomaly_metrics

ROOT = Path(__file__).resolve().parents[3]
BGL_FULL = ROOT / "data" / "raw" / "BGL" / "BGL.log"


def load_slice(path: Path, start: int, n: int) -> list[tuple[str, str, float]]:
    """(line without label, 'normal'|'abnormal', epoch seconds) for lines start..start+n."""
    out = []
    with open(path, errors="replace") as f:
        for i, raw in enumerate(f):
            if i < start:
                continue
            if len(out) >= n:
                break
            raw = raw.rstrip("\n")
            tag, _, rest = raw.partition(" ")
            try:
                ts = float(rest.split(" ", 1)[0])
            except ValueError:
                ts = out[-1][2] if out else 0.0
            out.append((rest, "normal" if tag == "-" else "abnormal", ts))
    return out


def schedule(rows: list[tuple[str, str, float]], rate: float | None, speedup: float | None) -> list[float]:
    """Send offset (s from start) of each line."""
    if rate:
        return [i / rate for i in range(len(rows))]
    t0 = rows[0][2]
    return [(ts - t0) / (speedup or 1.0) for _, _, ts in rows]


def _q(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 2)


def run(url: str, rows: list[tuple[str, str, float]], offsets: list[float], batch_s: float,
        timeout_s: float) -> dict[str, Any]:
    c = httpx.Client(base_url=url, timeout=60)
    base = c.get("/stream/status").json()
    first_id: int | None = None
    sent_at: list[float] = []
    t0 = time.monotonic()
    i = 0
    while i < len(rows):
        now = time.monotonic() - t0
        j = i
        while j < len(rows) and offsets[j] <= now:
            j += 1
        if j > i:
            r = c.post("/stream/lines", json={"lines": [x for x, _, _ in rows[i:j]]}).json()
            if first_id is None:
                first_id = r["first_line_id"]
            sent_at.extend([now] * (j - i))
            i = j
        if i < len(rows):
            time.sleep(max(0.0, min(batch_s, offsets[i] - (time.monotonic() - t0))))
    t_last = time.monotonic() - t0
    c.post("/stream/flush")
    st = {}
    while time.monotonic() - t0 - t_last < timeout_s:
        st = c.get("/stream/status").json()
        done = st["lines_processed"] - base["lines_processed"] + st["lines_dropped"] - base["lines_dropped"]
        if done >= len(rows) and st["windows_pending"] == 0:
            break
        time.sleep(1.0)
    t_done = time.monotonic() - t0
    wins, after = [], base["windows_processed"] - 1
    while True:
        page = c.get("/stream/windows", params={"after": after, "limit": 500, "line_labels": True}).json()["windows"]
        if not page:
            break
        wins.extend(page)
        after = page[-1]["window"]
    last = first_id + len(rows) - 1 if first_id is not None else -1
    wins = [w for w in wins if "timing" in w and first_id is not None and w["first_line_id"] >= first_id
            and w["last_line_id"] <= last]
    return {"windows": wins, "status": st, "status_before": base, "first_line_id": first_id,
            "send_s": round(t_last, 1), "wall_s": round(t_done, 1), "drain_s": round(t_done - t_last, 1),
            "timed_out": t_done - t_last >= timeout_s}


def score(rows: list[tuple[str, str, float]], res: dict[str, Any]) -> dict[str, Any]:
    first = res["first_line_id"] or 0
    pred = ["unknown"] * len(rows)
    for w in res["windows"]:
        for lid, lab in w["line_labels"].items():
            k = int(lid) - first
            if 0 <= k < len(rows):
                pred[k] = lab
    golds = [lab for _, lab, _ in rows]
    m = anomaly_metrics(["abnormal" if p == "abnormal" else "normal" for p in pred], golds)
    lags = [w["timing"]["lag_s"] for w in res["windows"]]
    thirds = [lags[k * len(lags) // 3:(k + 1) * len(lags) // 3] for k in range(3)]
    st, b = res["status"], res["status_before"]
    return {
        "lines": len(rows), "gold_abnormal": golds.count("abnormal"),
        "line_metrics": m, "unknown_share": round(pred.count("unknown") / len(rows), 3),
        "windows": len(res["windows"]),
        "windows_dropped": st.get("windows_dropped", 0) - b.get("windows_dropped", 0),
        "lines_dropped": st.get("lines_dropped", 0) - b.get("lines_dropped", 0),
        "anomaly_calls": st.get("anomaly_calls", 0) - b.get("anomaly_calls", 0),
        "incident_calls": st.get("incident_calls", 0) - b.get("incident_calls", 0),
        "incidents": sum(len(w["incidents"]) for w in res["windows"]),
        "lag_s": {"p50": _q(lags, 0.5), "p95": _q(lags, 0.95), "max": _q(lags, 1.0),
                  "mean_by_third": [round(statistics.mean(t), 1) if t else None for t in thirds]},
        "process_s": {"p50": _q([w["timing"]["process_s"] for w in res["windows"]], 0.5),
                      "max": _q([w["timing"]["process_s"] for w in res["windows"]], 1.0)},
        "send_s": res["send_s"], "drain_s": res["drain_s"], "wall_s": res["wall_s"], "timed_out": res["timed_out"],
        "offered_rate_lps": round(len(rows) / res["send_s"], 2) if res["send_s"] else None,
        "processed_rate_lps": round(len(rows) / res["wall_s"], 2) if res["wall_s"] else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--source", type=Path, default=BGL_FULL)
    ap.add_argument("--start", type=int, default=0, help="first line (0-based) of the slice")
    ap.add_argument("--lines", type=int, default=2000)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rate", type=float, help="constant lines/s")
    g.add_argument("--speedup", type=float, help="replay the log's own timestamps this many times faster")
    ap.add_argument("--batch-s", type=float, default=0.5, help="push interval")
    ap.add_argument("--timeout-s", type=float, default=3600, help="max wait for the backlog after the last line")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "stream")
    args = ap.parse_args(argv)

    rows = load_slice(args.source, args.start, args.lines)
    offsets = schedule(rows, args.rate, args.speedup)
    res = run(args.url, rows, offsets, args.batch_s, args.timeout_s)
    out = args.out_root / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "windows.jsonl", "w") as fh:
        for w in res["windows"]:
            fh.write(json.dumps(w) + "\n")
    m = {"run_id": args.run_id, "source": str(args.source), "start": args.start, "rate": args.rate,
         "speedup": args.speedup, "slice_span_s": round(rows[-1][2] - rows[0][2], 1),
         "service_config": res["status"].get("config"), **score(rows, res)}
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
