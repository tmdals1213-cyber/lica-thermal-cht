"""Through-film diffusion of a nonvolatile tracer in a quiescent flat layer."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from lica_thermal.coating import SolutionLaw, transport_solute
from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_wetting import embedded_grid

DEPTH = 100.e-6
D = 1.e-9
RHO = 1000.
MEAN = .20
AMPLITUDE = .10
FOURIER = .04


def slab(kernel, cells, shift):
    """Move the origin of the grid, keeping thickness and footprint fixed."""
    h = DEPTH/cells
    base = (1+shift)*h if shift else 0.
    top = base+DEPTH
    ny = int(np.ceil(top/h))+2
    spacing = [1.e-4, h, 1.e-4]
    edges = np.arange(ny+1)*h
    if shift:
        phi = np.broadcast_to(edges[None, :, None]-base, (4, ny+1, 4))
        g = embedded_grid(kernel, phi, spacing)
    else:
        g = GeometricVOF(kernel, (3, ny, 3), spacing)
    # Independent physical overlaps. No sampling of the mode at a cell center.
    position = np.clip((edges-base)/DEPTH, 0., 1.)
    lo, hi = position[:-1], position[1:]
    length = hi-lo
    open_length = np.maximum(0., edges[1:]-np.maximum(base, edges[:-1]))
    fill = np.divide(DEPTH*length, open_length, out=np.zeros_like(length), where=open_length>0.)
    fill[abs(fill-1.) < 1.e-12] = 1.
    fill[abs(fill) < 1.e-12] = 0.
    alpha = np.broadcast_to(fill[None, :, None], g.shape).copy()
    wall = WettedFilm(g)
    eta, _, _, _ = wall.geometry(alpha)
    np.testing.assert_allclose(eta, top, rtol=1.e-12, atol=1.e-18)
    np.testing.assert_allclose(g.vol*alpha, np.broadcast_to(
        (DEPTH*length*spacing[0]*spacing[2])[None, :, None], g.shape), rtol=1.e-11, atol=1.e-25)
    mode = np.cos(np.pi*.5*(hi+lo))*np.sinc(.5*length)
    return g, alpha, mode[None, :, None]


def trial(kernel, cells, shift, steps, corrected=False):
    g, a, mode = slab(kernel, cells, shift)
    carrier = RHO*g.vol*a
    law = SolutionLaw(D, 0., .8, flat_film_diffusion=corrected)
    flux = [np.zeros_like(area) for area in g.areas]
    dt = FOURIER*DEPTH**2/(D*steps)
    mass = carrier*(MEAN+AMPLITUDE*mode)
    initial = float(mass.sum())
    defect = 0.
    for _ in range(steps):
        mass, w, audit = transport_solute(g, RHO, a, a, mass, flux, dt, law)
        defect = max(defect, audit['solute_cell_defect_kg']/initial, abs(mass.sum()/initial-1.))
    n = int((a[1, :, 1]>0).sum())
    top = np.flatnonzero(a[1, :, 1]>0)[-1]
    amplitude = AMPLITUDE*np.exp(-np.pi**2*FOURIER)
    be = AMPLITUDE*(1+np.pi**2*FOURIER/steps)**(-steps)
    def error(amp):
        if n == 1:
            return None
        target = amp*mode
        return float(np.sqrt(np.sum(carrier*(w-MEAN-target)**2)/np.sum(carrier*target**2)))
    if corrected and (audit['film_liquid_layers'] != n or
                      audit['film_depth_gradient_available'] != (n >= 2)):
        raise RuntimeError('Invalid depth gradient diagnostic')
    # Orthogonal projection onto piecewise constants. A single mean can
    # capture no cosine variance even when the cell-average error is zero.
    resolved = float(2*np.sum(carrier*mode**2)/carrier.sum()) if n > 1 else 0.
    cell_error = error(amplitude)
    field_error = np.sqrt(1.-resolved + resolved*(cell_error or 0.)**2)
    # An aligned uniform grid has a known semi-discrete cosine eigenvalue.
    time_only = None
    if not shift and n > 1:
        time_only = error(AMPLITUDE*np.exp(-FOURIER*(2*n*np.sin(np.pi/(2*n)))**2))
    share = float(carrier[1, :, 1].max()/carrier[1, :, 1].sum())
    if corrected and abs(share-audit['film_largest_depth_fraction']) > 1.e-12:
        raise RuntimeError('Incorrect depth inventory')
    if defect > 1.e-10 or np.any(mass[~(a > 0)]):
        raise ArithmeticError('Unbalanced transport or solute outside the liquid')
    return dict(cells_per_depth=cells, shift=shift, wet_layers=n, steps=steps,
                largest_depth_fraction=share, projected_variance_fraction=resolved,
                transient_cell_L2=cell_error, piecewise_constant_L2=float(field_error),
                matched_BE_L2=error(be), time_only_L2=time_only,
                top_cell_error=float(w[1, top, 1]-MEAN-amplitude*mode[0, top, 0]),
                top_minus_surface=float(w[1, top, 1]-MEAN+amplitude),
                peak_relative_mass_defect=float(defect))


def reference(kernel):
    """Preserve under-resolved cases, including unfavorable comparisons."""
    def pair(n, shift):
        return dict(minimum_fill=trial(kernel, n, shift, 24),
                    centroid=trial(kernel, n, shift, 24, True))
    samples = [pair(.5, .25)] + [pair(n, shift) for n in (1, 2, 4, 8, 16, 32)
                                 for shift in (.05, .25, .50, .75, .95)]
    time = [trial(kernel, 8, 0., steps, True) for steps in (6, 12, 24, 48)]
    order = [float(np.log2(x['time_only_L2']/y['time_only_L2']))
             for x, y in zip(time, time[1:])]
    if min(order) < .94 or samples[0]['centroid']['matched_BE_L2'] is not None:
        raise RuntimeError('Time integration or one-layer diagnostic failed')
    files = ['lica_thermal/'+name+'.py' for name in
             ('vof', 'vof_wetting', 'vof_film', 'coating', 'vof_phase')]
    files += ['tools/vof_checks/'+name+'.py' for name in
              ('film_diffusion', 'test_film_diffusion')]
    return dict(scope='Stationary flat film. Cell-averaged solute only. No phase change.',
                depth_m=DEPTH, diffusivity_m2_s=D, density_kg_m3=RHO, mean=MEAN,
                initial_amplitude=AMPLITUDE, duration_s=FOURIER*DEPTH**2/D,
                shifted_grid=samples, uniform_time=time, time_orders=order,
                source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(reference(PLIC('build/plic_002', 2)), allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data+'\n')
    else:
        print(data)
