"""Compile a new extension module. Does not start a simulation."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiler", default="gfortran")
    p.add_argument("--component", choices=("thermal", "sst2003m", "transport", "projection"), default="thermal")
    args = p.parse_args()
    active_path = ROOT / "runs/active_run.json"
    if active_path.exists():
        owner = json.loads(active_path.read_text())
        if owner.get("active") and owner.get("runner_pid"):
            import psutil
            try:
                process = psutil.Process(owner["runner_pid"])
                if abs(process.create_time() - owner["runner_create_time"]) < 1e-3:
                    raise SystemExit("An active verification runner owns shared native libraries. Wait for it to finish; use source-hash-checked --skip-build for read-only regression checks.")
            except psutil.NoSuchProcess:
                pass
    compiler = shutil.which(args.compiler)
    if not compiler:
        raise SystemExit("Specify an installed gfortran executable with --compiler")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
    env.update(OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE")
    stem = args.component + "_core"
    source = ROOT / "src" / {"transport":"scalar_transport.f90","projection":"pressure_projection.f90"}.get(args.component,stem + ".f90")
    library = build / (stem + ".dll" if os.name == "nt" else "lib" + stem + ".so")
    command = [compiler, "-O2", "-fopenmp", "-ffree-line-length-none", "-shared"]
    if os.name != "nt": command += ["-fPIC"]
    dependencies = [ROOT / "src/thermal_core.f90"] if args.component in ("transport","projection") else []
    command += [str(f) for f in dependencies] + [str(source), "-o", str(library)]
    log_name = "build" if args.component == "thermal" else args.component + "_build"
    with (build / (log_name + ".log")).open("w", encoding="utf-8") as out:
        subprocess.run(command, cwd=build, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=120)
    record = {"status": "compiled", "compiler": compiler, "runtime_dir": str(Path(compiler).parent),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "command": command,
              "dependency_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in dependencies},
              "solver_started": False}
    (build / (log_name + ".json")).write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"library": str(library), "status": "compiled"}))

if __name__ == "__main__": main()
