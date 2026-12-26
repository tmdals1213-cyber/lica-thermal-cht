"""Regenerate the small single-phase table and off-grid checks with CoolProp."""
import argparse
import json
from pathlib import Path


def generate():
    import CoolProp
    from CoolProp.CoolProp import PropsSI
    pressure = 200000.

    def sample(T, backend):
        return [T]+[PropsSI(key, 'T', T, 'P', pressure, backend+'::Water')
                    for key in ('Dmass', 'V', 'L', 'Cpmass', 'Hmass')]

    nodes = [273.15+t for t in range(5, 101, 5)]
    checks = [t+2.5 for t in nodes[:-1]]
    return dict(pressure_Pa=pressure, CoolProp_version=CoolProp.__version__,
                columns=['T_K', 'rho_kg_m3', 'mu_Pa_s', 'k_W_mK', 'cp_J_kgK', 'h_J_kg'],
                HEOS=[sample(t, 'HEOS') for t in nodes],
                checks={b: [sample(t, b) for t in checks] for b in ('HEOS', 'IF97')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = generate()
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write('\n')
