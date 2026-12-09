"""Command-line interface for case preparation, execution and reporting."""

import argparse
import json
import sys
from pathlib import Path

from .cases import PRESETS, Settings, prepare
from .results import summarize
from .run import run


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="geosustain-finned",
        description="Flow and heat transfer in periodic pipes with alternating internal fins.",
    )
    cmds = parser.add_subparsers(dest="command", required=True)
    p = cmds.add_parser(
        "prepare", help="write mesh, initial fields and solver dictionaries"
    )
    p.add_argument("preset", choices=PRESETS)
    p.add_argument("directory", type=Path)
    p.add_argument("--re", type=float, help="bulk Reynolds number")
    p.add_argument(
        "--pr", type=float, nargs="+", default=[20.0, 40.0, 75.0], metavar="PR"
    )
    p.add_argument(
        "--end", type=float, help="final iteration or dimensionless end time"
    )
    p.add_argument("--dt", type=float, help="fixed transient time step")
    p.add_argument(
        "--write-interval",
        type=float,
        help="transient field output interval in dimensionless time",
    )
    p.add_argument("--ranks", type=int, default=1, help="MPI ranks (default: serial)")
    cmds.add_parser("run", help="check mesh and solve a fresh case").add_argument(
        "directory", type=Path
    )
    q = cmds.add_parser("summary", help="report Darcy f and nominal Nu")
    q.add_argument("directory", type=Path)
    q.add_argument("--start", type=float)
    q.add_argument("--end", type=float)
    a = parser.parse_args(argv)
    try:
        if a.command == "prepare":
            steady = a.preset.startswith("smooth")
            if steady and (a.dt is not None or a.write_interval is not None):
                raise ValueError(
                    "Use --end for the steady iteration count. Time integration options are for finned cases."
                )
            default_end = (
                3000 if steady else 12 if a.preset == "finned-ellipse" else 250
            )
            end = default_end if a.end is None else a.end
            dt = (
                (0.0004 if a.preset == "finned-ellipse" else 0.001)
                if a.dt is None
                else a.dt
            )
            settings = Settings(
                a.preset,
                (500 if steady else 3300) if a.re is None else a.re,
                tuple(a.pr),
                end,
                dt,
                min(end, 50) if a.write_interval is None else a.write_interval,
                a.ranks,
            )
            out = prepare(a.directory, settings)
        elif a.command == "run":
            run(a.directory)
            print(f"Completed {a.directory}")
            return 0
        else:
            out = summarize(a.directory, a.start, a.end)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError) as err:
        print(f"{parser.prog}: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
