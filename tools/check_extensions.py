"""Rebuild the bounded public checks from source in a fresh checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def core(compiler):
    fc = shutil.which(compiler)
    if not fc:
        raise FileNotFoundError("Pass a GNU Fortran executable via --compiler")
    os.environ["LICA_FC"] = str(Path(fc).resolve())
    os.environ["PATH"] = str(Path(fc).resolve().parent) + os.pathsep + os.environ["PATH"]
    run("tools/build_plic.py", "--output", "build/plic_002", "--compiler", fc)
    run("tools/build_transient_mass.py", "--output", "build/transient_mass_001")
    run("tools/build_moving_mass.py", "--from-build", "build/transient_mass_001",
        "--output", "build/moving_mass_002")
    run("-m", "tools.vof_checks.acoustics", "--out", "verification/fwh_002")
    cases = [".".join(p.relative_to(ROOT).with_suffix("").parts)
             for folder in ("species_checks", "vof_checks")
             for p in sorted((ROOT / "tools" / folder).glob("test_*.py"))]
    if not cases:
        raise RuntimeError("Missing test modules")
    run("-m", "unittest", *cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("LICA_FC", "gfortran"))
    parser.add_argument("--suite", choices=("core", "flame", "both"), default="core")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    paths = []
    if args.suite != "flame":
        paths.extend(["build/plic_002", "build/transient_mass_001",
                      "build/moving_mass_002", "verification/fwh_002"])
    if args.suite != "core":
        paths.append("verification/laminar_001")
    for path in paths:
        if (ROOT / path).exists():
            parser.error("Use a fresh checkout to preserve existing results in " + path)
    if args.suite != "flame":
        core(args.compiler)
    if args.suite != "core":
        run("-m", "tools.laminar.pilot")
        run("-m", "unittest", "tools.laminar.test_flame")


if __name__ == "__main__":
    main()
