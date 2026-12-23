from pathlib import Path
import json
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.species import FixedTransport, diffusion_links, moving_species_step

def load_fields(root):
    r = json.loads((root/'result.json').read_text(encoding='utf-8'))
    if not r['passed'] or not all(s['steady_converged'] for s in r['flows']):
        raise ValueError("Requires accepted steady water CFD")
    g = GyroidCut.load(root/'geometry.npz', json.loads((root/'geometry_audit.json').read_text(encoding='utf-8')))
    q = []
    with np.load(root/'hot_checkpoint.npz') as h, np.load(root/'cold_checkpoint.npz') as c:
        for d in range(3):
            key = f'volume_flux_{d}'
            # The cold checkpoint is in its local flow frame.
            q.append(WATER['rho_kg_m3']*np.stack([h[key], (-1 if d==0 else 1)*c[key][::-1]]))
    return g, q


def tracer_case(root, destination, dt=.5, end_s=60.):
    """Pulse a 1000 ppm inert test solute for 10 s. All incoming reversal
    faces use the external reservoir on that side. No wall permeability.
    """
    import csv
    from hashlib import sha256
    import time
    started = time.monotonic()
    g, q = load_fields(root)
    rho, diffusivity, dose = WATER['rho_kg_m3'], 1.e-9, .001
    v, areas = g.volume[1:], [a[1:] for a in g.faces]
    mass = rho*v
    links = diffusion_links(v, g.phase_centroids[1:], areas, rho*diffusivity)
    solver = FixedTransport(mass, q, areas, links, dt)
    reference = np.full_like(mass, .0004)
    check, _, _ = solver.step(reference, np.full((2, 3, 2), .0004))
    const_error = float(np.nanmax(abs(check-reference))/.0004)
    bc = np.zeros((2, 3, 2))
    y = np.zeros_like(mass)
    scale = np.maximum(q[0][0, 0], 0).sum()
    supply = dose*scale*10.
    time_ratio = 10./dt
    if not time_ratio.is_integer() or end_s < 10 or not float(end_s/dt).is_integer():
        raise ValueError("Timestep must divide injection and run intervals")
    injected, drained, worst, cold, overshoot = 0., 0., 0., 0., 0.
    rows, frames = [], {}
    positive_out = np.maximum(q[0][0, -1], 0)
    for it in range(1, round(end_s/dt)+1):
        t = it*dt
        bc[0, 0, 0] = dose if t <= 10. else 0.
        y, _, r = solver.step(y, bc)
        injected += r["inlet_kg_s"][0]*dt
        drained += r["outlet_kg_s"][0]*dt
        held = r["inventory_kg"][0]
        cold = max(cold, float(np.nanmax(abs(y[1]))))
        overshoot = max(overshoot, r["high"]-dose)
        worst = max(worst, abs(injected-drained-held)/supply)
        outlet = np.nansum(y[0, -1]*positive_out)/positive_out.sum()
        rows.append(dict(t_s=t, hot_inlet_Y=bc[0, 0, 0], hot_outlet_Y=outlet,
                         hot_injected_kg=injected, hot_left_kg=held, hot_discharged_kg=drained,
                         cold_max_Y=float(np.nanmax(y[1])), cold_left_kg=r['inventory_kg'][1],
                         defect_kg_s=r['defect_kg_s'][0]))
        if t in (5., 10., 20., 30., 45., 60.):
            frames[f'Y_{int(t):03d}s'] = y.copy()
    folder = Path(destination)
    tag = f"gyroid_dt{dt:g}"
    with (folder/(tag+'.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(folder/(tag+'.npz'), volume_m3=v, **frames)
    peak = max(rows, key=lambda r: r['hot_outlet_Y'])
    return dict(source=root.name,
                sha256={k:sha256((root/k).read_bytes()).hexdigest() for k in
                        ('geometry.npz','hot_checkpoint.npz','cold_checkpoint.npz','result.json')},
                grid=list(g.shape), active_fluid_dofs=[int(np.sum(j>0)) for j in v],
                common_cells=int(np.sum((v[0]>0)&(v[1]>0))), lu_nnz=int(solver.factor.nnz),
                dt_s=dt, duration_s=end_s, tracer_D_m2_s=diffusivity,
                flow_net_kg_s=float(q[0][0, 0].sum()), residence_s=float(mass[0].sum()/q[0][0, 0].sum()),
                peak_outlet_Y=float(peak['hot_outlet_Y']), peak_s=peak['t_s'],
                uniform_relative_error=const_error, max_cold_Y=cold, max_overshoot_Y=float(overshoot),
                injected_kg=float(injected), discharged_kg=float(drained), remaining_kg=float(held),
                max_cumulative_relative_defect=float(worst), gcl=solver.gcl.tolist(),
                elapsed_s=time.monotonic()-started)
