"""Extruded annulus. Use the same positive-simplex cut as LICA GyroidCut."""
from pathlib import Path
import numpy as np
from lica_thermal.gyroid_cut import positive_simplex
from lica_thermal.species import FixedTransport, diffusion_links
from lica_thermal.wet_surface import wet_wall, vapor_fraction, latent_load_W

RI, RO, DEPTH = .005, .012, .01
RHO, DIFFUSIVITY = 1.18, 2.5e-5
WARM, COOL = 298.15, 288.15


def annulus(n):
    """Cut a uniform x-y mesh, extrude by DEPTH, insulate z ends.

    Intersect each triangle with a piecewise-linear signed gap. The same
    interpolant defines volumes, active Cartesian apertures and wet segments.
    """
    e = np.linspace(-.014, .014, n+1)
    h = e[1]-e[0]
    if h >= (RO-RI)/3:
        raise ValueError("Gap under-resolved")
    xy = np.stack(np.meshgrid(e, e, indexing="ij"), axis=-1)
    r = np.linalg.norm(xy, axis=-1)
    gap = np.minimum(r-RI, RO-r)
    xyz = np.concatenate([xy, np.zeros_like(r)[..., None]], axis=-1)
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    p = np.stack([xyz[i:i+n, j:j+n] for i, j in corners], axis=2).reshape(-1, 4, 3)
    s = np.stack([gap[i:i+n, j:j+n] for i, j in corners], axis=2).reshape(-1, 4)
    a, moment = np.zeros(n*n), np.zeros((n*n, 3))
    pieces = []
    for tri in ([0, 1, 2], [0, 2, 3]):
        pt, vals = p[:, tri], s[:, tri]
        da, dm, _ = positive_simplex(pt, vals)
        a += da
        moment += dm
        use = np.flatnonzero((vals.max(1) > 0) & (vals.min(1) <= 0))
        idx = np.argsort(vals[use], axis=1)
        f = np.take_along_axis(vals[use], idx, axis=1)
        x = np.take_along_axis(pt[use], idx[:, :, None], axis=1)
        def cross(i, j):
            return x[:, i]+(x[:, j]-x[:, i])*(f[:, i]/(f[:, i]-f[:, j]))[:, None]
        start = cross(0, 2)
        j = (f[:, 1] <= 0).astype(int)
        row = np.arange(len(j))
        end = x[:, 1]+(x[row, 2*j]-x[:, 1])*(f[:, 1]/(f[:, 1]-f[row, 2*j]))[:, None]
        dl = np.linalg.norm(end-start, axis=1)
        keep = dl > 0
        pieces.append((use[keep], dl[keep], start[keep], end[keep]))
    cell, length, u, w = (np.concatenate(z) for z in zip(*pieces))
    mid = (u+w)/2
    inner = np.linalg.norm(mid, axis=1) < (RI+RO)/2
    center = np.divide(moment, a[:, None], out=np.zeros_like(moment), where=a[:, None] > 0)
    distance = np.linalg.norm(np.cross(w-u, center[cell]-mid), axis=1)/length
    areas = []
    for ax in (0, 1):
        first = np.take(gap, np.arange(n), axis=1-ax)
        last = np.take(gap, np.arange(1, n+1), axis=1-ax)
        frac = ((first > 0) & (last > 0)).astype(float)
        split = (first > 0) != (last > 0)
        frac[split] = np.maximum(first, last)[split]/abs(last-first)[split]
        areas.append((frac*h*DEPTH)[None, :, :, None])
    areas.append(np.zeros((1, n, n, 2)))
    volume = a.reshape(1, n, n, 1)*DEPTH
    centroid = center.reshape((*volume.shape, 3))
    return volume, centroid, areas, cell, length*DEPTH, distance, inner


def wet_benchmark(n, destination=None):
    volume, c, area, cell, patch_area, dist, inside = annulus(n)
    links = diffusion_links(volume, c, area, RHO*DIFFUSIVITY)
    temp = np.where(inside, WARM, COOL)
    law = wet_wall(cell, patch_area, dist, RHO*DIFFUSIVITY, temp)
    solver = FixedTransport(volume*RHO, [np.zeros_like(a) for a in area], area, links, None, wall=law)
    field, rate, audit = solver.step(None, np.full((1, 3, 2), np.nan))
    inner, outer = vapor_fraction(np.array([WARM, COOL]), 1.)
    radius = np.linalg.norm(c, axis=-1)
    use = volume > 0
    ref = np.full_like(field, np.nan)
    ref[use] = inner + (outer-inner)*np.log(radius[use]/RI)/np.log(RO/RI)
    exact = 2*np.pi*DEPTH*RHO*DIFFUSIVITY*(inner-outer)/np.log(RO/RI)
    evap, cond = -rate[inside].sum(), rate[~inside].sum()
    if np.any(rate[inside] > 0) or np.any(rate[~inside] < 0):
        raise AssertionError("Wrong phase-change direction")
    if destination is not None:
        np.savez_compressed(Path(destination)/f"wet_{n}.npz", Y=field.squeeze(),
                            Y_exact=ref.squeeze(), volume_m3=volume.squeeze(),
                            xy_m=c[0, :, :, 0, :2], patch_cell=cell,
                            patch_area_m2=patch_area, to_liquid_kg_s=rate,
                            inner=inside, latent_W=latent_load_W(rate))
    return dict(n=n, active=int(use.sum()), exact_kg_s=float(exact),
                evaporation_kg_s=float(evap), condensation_kg_s=float(cond),
                warm_wall_load_W=float(latent_load_W(-evap)),
                cold_wall_load_W=float(latent_load_W(cond)),
                rate_relative_error=float(abs(evap/exact-1)),
                relative_mass_imbalance=float(abs(cond-evap)/exact),
                L1_over_span=float(np.nansum(volume*abs(field-ref))/volume.sum()/(inner-outer)),
                area_relative_error=float(abs(volume.sum()/(np.pi*(RO**2-RI**2)*DEPTH)-1)),
                residual_inf_kg_s=audit['residual_inf_kg_s'])
