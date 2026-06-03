"""Polymath CLI.

  polymath domains
  polymath run    --domain logistics --query "..."  [--mode multi|baseline]
  polymath stream --domain logistics --query "..."
  polymath compare --domain logistics --query "..."   (MoA vs all-strong cost)
"""

from __future__ import annotations

import argparse
import json
import sys

from polymath.domains.loader import list_domains
from polymath.pipeline import Pipeline, moa_cost_comparison


def _run(args) -> None:
    pipe = Pipeline.create(args.domain)
    result = pipe.run_baseline(args.query) if args.mode == "baseline" else pipe.run(args.query)
    print(result.report)
    print("\n--- metrics ---")
    print(json.dumps(result.metrics, indent=2))


def _stream(args) -> None:
    pipe = Pipeline.create(args.domain)
    for ev in pipe.stream(args.query):
        if ev["type"] == "done":
            print("\n" + ev["report"])
            print("\n--- metrics ---")
            print(json.dumps(ev["metrics"], indent=2))
        else:
            print(f"[{ev['node']}] " + json.dumps({k: v for k, v in ev.items()
                                                   if k not in ("type", "node")}))


def _compare(args) -> None:
    print(json.dumps(moa_cost_comparison(args.domain, args.query), indent=2))


def _domains(_args) -> None:
    for d in list_domains():
        print(d)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="polymath", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("domains", help="list available domains").set_defaults(func=_domains)

    def add_qd(sp):
        sp.add_argument("--domain", default="logistics")
        sp.add_argument("--query", required=True)

    sp_run = sub.add_parser("run", help="run a research query")
    add_qd(sp_run)
    sp_run.add_argument("--mode", choices=["multi", "baseline"], default="multi")
    sp_run.set_defaults(func=_run)

    sp_stream = sub.add_parser("stream", help="stream agent steps")
    add_qd(sp_stream)
    sp_stream.set_defaults(func=_stream)

    sp_cmp = sub.add_parser("compare", help="MoA vs all-strong cost")
    add_qd(sp_cmp)
    sp_cmp.set_defaults(func=_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
