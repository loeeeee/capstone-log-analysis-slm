"""Run the analysis service: `python -m capstone.api --help`.

    python -m capstone.api --base-url http://127.0.0.1:8080 --tail /var/log/syslog   # live syslog
"""

from __future__ import annotations

import argparse
from pathlib import Path

from capstone.inference import AnalyzerConfig, LogAnalyzer


def build_backend(args: argparse.Namespace):
    from capstone.inference import backends as B

    if args.backend == "heuristic":
        return B.HeuristicBackend()
    if args.backend == "hf":
        if not args.base_model:
            raise SystemExit("--backend hf needs --base-model")
        return B.HFBackend(args.base_model, adapters=args.adapter)
    return B.OpenAIBackend(base_url=args.base_url, model=args.model, api_key=args.api_key,
                           max_tokens=getattr(args, "max_tokens", None))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["openai", "hf", "heuristic"], default="openai")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI-compatible server (llama.cpp)")
    ap.add_argument("--model", default="student", help="model name the server expects")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-model", default=None, help="hf backend: base model id/path")
    ap.add_argument("--adapter", action="append", default=[], help="hf backend: LoRA adapter(s), in order")
    ap.add_argument("--index", type=Path, default=None, help="incident index (capstone.retrieval.index --out)")
    ap.add_argument("--no-guard", action="store_true", help="disable injection mitigation (harness use only)")
    ap.add_argument("--abstain-below", type=int, default=50)
    ap.add_argument("--stream", action="store_true", help="enable live ingestion (POST /stream/lines)")
    ap.add_argument("--tail", type=Path, default=None, help="follow this log file like tail -F (implies --stream)")
    ap.add_argument("--tail-from-start", action="store_true", help="read the tailed file from its start")
    ap.add_argument("--window-lines", type=int, default=200)
    ap.add_argument("--window-seconds", type=float, default=30.0)
    ap.add_argument("--max-pending-windows", type=int, default=20)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    import uvicorn

    from capstone.api.app import create_app
    from capstone.retrieval import IncidentIndex

    index = IncidentIndex.load(args.index) if args.index else None
    cfg = AnalyzerConfig(guard=not args.no_guard, abstain_below=args.abstain_below)
    analyzer = LogAnalyzer(build_backend(args), index=index, config=cfg)
    stream = None
    if args.stream or args.tail:
        import threading

        from capstone.inference.stream import StreamAnalyzer, StreamConfig, follow

        stream = StreamAnalyzer(analyzer, StreamConfig(window_lines=args.window_lines,
                                                       window_seconds=args.window_seconds,
                                                       max_pending_windows=args.max_pending_windows))
        stream.start()
        if args.tail:
            stop = threading.Event()
            threading.Thread(target=follow, args=(args.tail, stream.ingest, stop),
                             kwargs={"from_start": args.tail_from_start}, daemon=True, name="tail").start()
    app = create_app(analyzer, stream=stream)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
