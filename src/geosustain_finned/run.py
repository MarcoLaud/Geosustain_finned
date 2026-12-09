"""Run a freshly prepared case in an activated OpenFOAM.com environment."""

import json
import math
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

COURANT = re.compile(r"Courant Number mean:\s*\S+\s+max:\s*(\S+)")


def _command(case, args, log, monitor=False):
    executable = shutil.which(args[0])
    if not executable:
        raise FileNotFoundError(
            f"{args[0]} is not on PATH. Activate OpenFOAM.com v2506 before running."
        )
    with (case / log).open("x") as out:
        with subprocess.Popen(
            [executable, *args[1:]],
            cwd=case,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        ) as process:
            try:
                for line in process.stdout:
                    out.write(line)
                    if monitor and (match := COURANT.search(line)):
                        co = float(match[1])
                        if not math.isfinite(co) or co > 0.4:
                            raise ValueError(
                                f"Peak Courant number {co} exceeds 0.4. See {case / log}."
                            )
                status = process.wait()
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                raise
            if status:
                raise RuntimeError(f"{args[0]} exited {status}. See {case / log}.")


def check_quality(report):
    """Check both the native verdict and the geometric limits for these meshes."""
    if not re.search(r"^\s*Mesh OK\.\s*$", report, re.M):
        raise ValueError("checkMesh did not report Mesh OK.")

    def values(pattern):
        found = re.search(pattern, report)
        if found is None:
            raise ValueError(f"checkMesh did not report the expected metric: {pattern}")
        vals = tuple(float(v) for v in found.groups())
        if not all(map(math.isfinite, vals)):
            raise ValueError("Non-finite mesh quality metric.")
        return vals

    number = r"([-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?)"
    maximum, average = values(
        r"Mesh non-orthogonality Max:\s*" + number + r"\s+average:\s*" + number
    )
    (skew,) = values(r"Max skewness\s*=\s*" + number)
    (area,) = values(r"Minimum face area\s*=\s*" + number)
    (volume,) = values(r"Min volume\s*=\s*" + number)
    if maximum >= 65 or average >= 15 or skew >= 4 or min(area, volume) <= 0:
        raise ValueError(
            f"Mesh outside the geometric limits: non-orthogonality {maximum:g}/{average:g}, skewness {skew:g}, minimum area/volume {area:g}/{volume:g}."
        )


def run(case):
    case = Path(case).resolve()
    meta = json.loads((case / "pipe.json").read_text())
    solver = meta["solver"]
    if solver not in ("simpleFoam", "pimpleFoam"):
        raise ValueError("Unknown solver.")
    if any(
        (case / name).exists()
        for name in ("postProcessing", "log.checkMesh", "log." + solver)
    ) or any(case.glob("processor[0-9]*")):
        raise ValueError(
            "The case already contains run output. Prepare a fresh case directory."
        )
    _command(case, ["checkMesh", "-constant"], "log.checkMesh")
    checks = (case / "log.checkMesh").read_text()
    try:
        check_quality(checks)
    except ValueError as err:
        raise ValueError(f"{err} See {case}/log.checkMesh.") from err
    ranks = meta["ranks"]
    if ranks > 1:
        _command(case, ["decomposePar"], "log.decomposePar")
        _command(
            case,
            ["mpirun", "-np", str(ranks), solver, "-parallel"],
            "log." + solver,
            solver == "pimpleFoam",
        )
        _command(case, ["reconstructPar", "-latestTime"], "log.reconstructPar")
    else:
        _command(case, [solver], "log." + solver, solver == "pimpleFoam")
    log = case / ("log." + solver)
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 16384))
        if not re.search(rb"^End\s*$", f.read(), re.M):
            raise RuntimeError(f"The solver did not reach its normal end. See {log}.")
