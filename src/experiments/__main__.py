"""Usage: python -m src.experiments [demo|policy|simulate|agent|human]"""
import argparse
import json
from pathlib import Path

from . import DEMO, OUTPUT, settings
from .pilot import analyse
from .runner import demo, run_benchmark, run_policy, run_simulation
from .store import database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["demo", "policy", "simulate", "agent", "human"])
    parser.add_argument("--data", type=Path, help="PaySim-shaped CSV for the policy subcommand")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mixed", action="store_true", help="Optional mixed-effects sensitivity")
    parser.add_argument("--provider", choices=["offline", "openai", "ollama"], default="offline")
    parser.add_argument("--limit", type=int, help="Number of cases; each runs three strategies")
    parser.add_argument("--trial", choices=["aa", "ab_offline", "ab_openai", "ab_ollama"],
                        default="ab_offline")
    args = parser.parse_args()
    if args.command != "agent" and (args.provider != "offline" or args.limit is not None):
        parser.error("--provider and --limit are only used with agent")
    if args.command != "policy" and args.data:
        parser.error("--data requires policy")
    cfg = settings(args.config) if args.config else settings()
    out = args.output
    try:
        if args.command == "demo":
            result = demo(out, cfg, args.mixed)
            summary = {"queues": result["policy"]["metrics"], "simulated": result["review"]["ab"],
                       "offline": result["agent"]["summary"]}
        elif args.command == "policy":
            summary = run_policy(out, cfg, args.data or DEMO)
        elif args.command == "simulate":
            summary = run_simulation(out, cfg, args.mixed)
        elif args.command == "agent":
            limit = args.limit if args.limit is not None else (100 if args.provider == "offline" else 1)
            summary = run_benchmark(out, cfg, args.provider, limit)
        else:
            path = out / f"human_{args.trial}.sqlite3"
            if not path.is_file():
                parser.error("No human trial database. Start the review workspace first.")
            with database(path) as db:
                design = db.execute("SELECT design FROM experiment_config WHERE source='human'").fetchone()
                if not design or json.loads(design["design"])["config"] != vars(cfg):
                    parser.error("The trial configuration has changed")
                summary = analyse(db, cfg, args.mixed)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results in {out.resolve()}")


if __name__ == "__main__":
    main()
