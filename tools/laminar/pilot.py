"""Generate both references and the fixed-duration split-step refinement."""
from pathlib import Path

from lica_thermal.laminar_reference import solve
from .case import run_case


def main():
    base = Path("verification/laminar_001")
    base.mkdir(parents=True, exist_ok=False)
    for name, transport in (("le1", "unity-Lewis-number"), ("mix", "mixture-averaged")):
        print("Generating Cantera reference", name, flush=True)
        result = solve(base / name, transport=transport)
        if not result["passed"]:
            raise RuntimeError("Reference checks failed for " + name)
    for steps in (8, 16, 32, 64):
        print("Integrating", steps, "steps over 16 microseconds", flush=True)
        result = run_case(base / f"split_{steps}", base / "le1", 16.0 / steps,
                          steps, save_every=4)
        if not result["passed"]:
            raise RuntimeError(f"Split integration failed at {steps} steps")


if __name__ == "__main__":
    main()
