"""Command line interface for live runs and the local result viewer."""

import argparse
import json
from pathlib import Path

from .providers import DEFAULT_MODELS
from .runner import DEFAULT_DB, load_report, run_experiment, summarize


def main() -> None:
    parser = argparse.ArgumentParser(prog="python3 -m breakingpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run paired real API experiments")
    run.add_argument("--providers", nargs="+", choices=("groq", "gemini"),
                     default=["groq", "gemini"])
    run.add_argument("--groq-model", default=DEFAULT_MODELS["groq"])
    run.add_argument("--gemini-model", default=DEFAULT_MODELS["gemini"])
    run.add_argument("--problems", type=int, default=2)
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--variants", nargs="+", choices=("addition", "revision"),
                     default=["addition", "revision"])
    run.add_argument("--max-calls", type=int, default=32)
    run.add_argument("--first-seed", type=int, default=101)
    run.add_argument("--min-interval", type=float, default=12.5,
                     help="Minimum seconds between calls to the same provider")
    run.add_argument("--db", type=Path, default=DEFAULT_DB)
    report = sub.add_parser("report", help="Print a saved run summary")
    report.add_argument("run_id", type=int)
    report.add_argument("--db", type=Path, default=DEFAULT_DB)
    serve = sub.add_parser("serve", help="View saved runs in a browser")
    serve.add_argument("--db", type=Path, default=DEFAULT_DB)
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "run":
        models = {"groq": args.groq_model, "gemini": args.gemini_model}
        run_id = run_experiment(args.db, args.providers, models, args.problems,
                                args.repeats, args.variants, args.max_calls, args.first_seed,
                                args.min_interval)
        print(json.dumps(summarize(load_report(args.db, run_id)), indent=2))
    elif args.command == "report":
        print(json.dumps(summarize(load_report(args.db, args.run_id)), indent=2))
    elif args.command == "serve":
        import uvicorn
        from .web import make_app
        uvicorn.run(make_app(args.db), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
