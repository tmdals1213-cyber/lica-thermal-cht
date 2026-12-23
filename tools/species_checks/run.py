"""Run from the repository root with python -m tools.species_checks.run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import unittest

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import psutil


def limit(workers):
    this = psutil.Process()
    try:
        available = this.cpu_affinity()
        this.cpu_affinity(available[-workers:])
        cpus = this.cpu_affinity()
    except AttributeError:
        cpus = None
    if os.name == "nt":
        this.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return cpus


def require(check, why):
    if not check:
        raise RuntimeError(why)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--output", type=Path, required=True, help="New directory")
    p.add_argument("--compact", action="store_true", help="No archived 3D fields required")
    args = p.parse_args()
    cpus = limit(args.workers)
    start = time.monotonic()
    from . import test_species
    from .wet_annulus import wet_benchmark
    from .coupled_tube import thermal_benchmark
    from .gyroid_tracer import tracer_case
    from .wet_gyroid import wet_gyroid
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_species)
    unit = unittest.TextTestRunner(verbosity=1).run(tests)
    require(unit.wasSuccessful(), "Unit regression failed")
    summary = dict(tests_passed=unit.testsRun, affinity=cpus, workers=args.workers,
                   algebra_threads=1, compact=args.compact, spatial=[], tracer={}, wet_3d={})
    sizes = (24, 48, 96, 192)
    def curved(n):
        result = wet_benchmark(n, out)
        result["coupled"] = thermal_benchmark(n, out)
        require(result['relative_mass_imbalance'] < 1.e-9, "Wet annulus mass")
        for key, value in result["coupled"].items():
            require(abs(value["patch_defect_W"]) < 1.e-10, "Wet patch energy")
            sign = 1 if key == 'condensation' else -1
            require(sign*value["calculated"]["to_liquid_kg_s"] > 0, "Phase-change direction")
            require(value['max_bulk_RH'] < 1., "Supersaturation inside gas annulus")
        return result
    with ThreadPoolExecutor(args.workers) as pool:
        summary["spatial"] = list(pool.map(curved, sizes))
        for metric in ("rate_relative_error", "L1_over_span"):
            e = [r[metric] for r in summary["spatial"]]
            require(all(b < a for a, b in zip(e, e[1:])) and e[-1] < .005, metric)
        for name in ('condensation', 'evaporation'):
            entries = [r['coupled'][name] for r in summary['spatial']]
            require(entries[-1]['wall_error_K'] < .01, name+" temperature")
            e = [r["relative_rate_error"] for r in entries]
            require(all(b < a for a, b in zip(e, e[1:])) and e[-1] < .005, name+" rate")
        summary["advection_l1"] = {n:test_species.pulse_error(n) for n in (40,80,160,320,640)}
        print("Curved wall checks passed.", flush=True)
        if not args.compact:
            def source(name):
                return Path("runs")/("gyroid_hpc_001_"+name+"_fixed")
            names = ["base24", "fine36"]
            for name in names:
                (out/name).mkdir()
                wet = wet_gyroid(source(name), out/name)
                require(max(wet['vapor_balance_relative'], wet['sensible_balance_relative']) < 1.e-9,
                        "Gyroid unit-response balance")
                for label in ('condensation', 'evaporation'):
                    val = wet[label]
                    require(abs(val['patch_heat_defect_W']) < 1.e-9, "Gyroid wall energy")
                    require(val['max_RH'] <= 1.+1.e-6, "Gas requires a bulk condensation model")
                    require((1 if label=='condensation' else -1)*val['to_liquid_kg_s'] > 0,
                            "Gyroid flux direction")
                summary["wet_3d"][name] = wet
                summary["tracer"][name] = []
            def job(spec):
                name, dt = spec
                record = tracer_case(source(name), out/name, dt)
                require(record['max_cold_Y'] == 0., "Cross-stream tracer")
                require(record['max_overshoot_Y'] < 1.e-12, "Maximum principle")
                require(record["uniform_relative_error"] < 1.e-9, "Uniform preservation")
                require(record["max_cumulative_relative_defect"] < 1.e-9, "Tracer budget")
                print(name, "dt", dt, "peak ppm", round(record['peak_outlet_Y']*1.e6, 3), flush=True)
                return name, record
            tasks = [('fine36',.125)]+[('base24',.03125*2**k) for k in range(6)]
            for name, record in pool.map(job, tasks):
                summary['tracer'][name].append(record)
            coarse, fine = summary["tracer"]["base24"], summary["tracer"]["fine36"][0]
            rel = lambda x,y: abs(x/y-1)
            summary['comparison'] = dict(
                peak_time_sensitivity=rel(coarse[1]['peak_outlet_Y'], coarse[0]['peak_outlet_Y']),
                peak_grid_sensitivity=rel(coarse[2]['peak_outlet_Y'], fine['peak_outlet_Y']),
                inventory_grid_sensitivity=rel(coarse[2]['remaining_kg'], fine['remaining_kg']))
            require(summary['comparison']['peak_time_sensitivity'] < .01, "Refine timestep")
    summary["elapsed_s"] = time.monotonic()-start
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Verified", out, "in", round(summary['elapsed_s'],1), "s", flush=True)


if __name__ == '__main__':
    main()
