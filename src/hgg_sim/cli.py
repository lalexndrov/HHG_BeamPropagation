"""Command line interface.

    hgg-sim run   config.toml [--resume] [--executor serial|process|mpi] [--workers N] [--output DIR]
    hgg-sim info  config.toml        # derived parameters, nothing is computed
    hgg-sim list                     # registered geometries, pulses and media

MPI: ``mpiexec -n 16 hgg-sim run config.toml --executor mpi``
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import build_simulation, load_config
from .registry import GEOMETRIES, MEDIA, PULSES


def _setup_logging(level: str, executor: str | None) -> None:
    rank = 0
    if executor == "mpi":
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.Get_rank()
    logging.basicConfig(level=getattr(logging, level.upper()) if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s [rank {rank}] %(name)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hgg-sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a simulation")
    run.add_argument("config")
    run.add_argument("--resume", action="store_true", help="continue from output/checkpoint.npz")
    run.add_argument("--executor", choices=["serial", "process", "mpi"])
    run.add_argument("--workers", type=int)
    run.add_argument("--output", help="output directory (overrides the config)")
    run.add_argument("--log-level", default="info")
    info = sub.add_parser("info", help="print derived parameters")
    info.add_argument("config")
    sub.add_parser("list", help="list registered components")
    args = ap.parse_args(argv)

    if args.command == "list":
        print("geometries:", ", ".join(GEOMETRIES.names()))
        print("pulses:    ", ", ".join(PULSES.names()))
        print("media:     ", ", ".join(MEDIA.names()))
        return 0

    cfg = load_config(args.config)
    if args.command == "info":
        sim = build_simulation(cfg, executor="serial")
        print(json.dumps(sim.describe(), indent=2, default=str))
        return 0

    executor = args.executor or cfg.get("parallel", {}).get("executor", "serial")
    _setup_logging(args.log_level, executor)
    sim = build_simulation(cfg, executor=executor, workers=args.workers, output_dir=args.output)
    sim.run(resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
