"""Optional conservative RT0 heat flux on extruded annular cut triangles.

One-way coupling. Both axial velocity profiles must be supplied. Constant
density, cp and conductivity, no axial diffusion or viscous dissipation.
"""
import numpy as np
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import splu

from .gyroid_exchanger import WATER
from .water_crossflux import CrossFlux
from .water_cht import WaterLaw


class CrossHeat:
    """Conservative axial march with integrated fluxes and P0 temperature."""

    def __init__(self, section):
        self.flow = f = CrossFlux(section)
        self.law = WaterLaw()
        b = section.bore
        # Give each exterior edge its own outward conductive flux DOF.
        # Fluid motion still only has the original internal edge DOFs.
        m = f.B.shape[1]
        rows = np.arange(3*f.n)
        # Wall records follow sorted vertex pairs, not triangle storage order.
        ends = b.tri[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        _, first, count = np.unique(np.sort(ends, axis=1), axis=0,
                                    return_index=True, return_counts=True)
        outside = first[count == 1]
        if not np.array_equal(outside//3, b.owners):
            raise ValueError('Unexpected annular wall ordering')
        ids = np.empty_like(rows)
        ids[f.slots] = f.cols
        ids[outside] = m+np.arange(len(b.owners))
        signs = np.ones(len(rows))
        signs[f.slots] = f.sign
        size = m+len(b.owners)
        self.transform = coo_matrix((signs, (rows, ids)), shape=(3*f.n, size)).tocsr()
        self.div = coo_matrix((signs, (rows//3, ids)), shape=(f.n, size)).tocsr()
        # Exact integral of RT0 basis products via the three edge midpoints.
        points = b.points[b.tri]
        gram = np.zeros((f.n, 3, 3))
        for j in range(3):
            mid = .5*(points[:, j]+points[:, (j+1) % 3])
            delta = mid[:, None, :]-points
            gram += (delta @ delta.transpose(0, 2, 1))/(12*b.weight[:, None, None])
        ii = rows.reshape(-1, 3)
        local = coo_matrix((gram.ravel(), (np.repeat(ii, 3, axis=1).ravel(),
                                          np.tile(ii, (1, 3)).ravel())))
        self.gram = (self.transform.T @ local.tocsr() @ self.transform).tocsr()
        self.boundary = {name: m+np.flatnonzero(sides)
                         for name, (sides, _) in section.walls.items()}

    def advance(self, u0, u1, dx_m, inlet_K, wall_K, source_W_m3, *,
                reference_K=303.15, scheme='backward'):
        """Supply wall K (inner, outer) and triangle sources at the scheme station.

        Use the downstream end for backward or slab centre for midpoint.

        Positive source and wall duty heat the fluid. The cross-flow supplies
        integrated volumes per second, NOT velocities to multiply by dx again.
        """
        f = self.flow
        b = f.section.bore
        inlet = self.law.check(inlet_K)
        wall = self.law.check(wall_K)
        source = np.asarray(source_W_m3, float)
        if (inlet.shape != (f.n,) or wall.shape != (2,) or source.shape != (f.n,)
                or not np.isfinite(source).all() or self.law.check(reference_K).ndim):
            raise ValueError('Expect one inlet and source per triangle and two wall temperatures')
        ref = float(reference_K)
        if scheme not in ('midpoint', 'backward'):
            raise ValueError('Unknown axial scheme')
        alpha = .5 if scheme == 'midpoint' else 1.
        known = (1.-alpha)*(inlet-ref)
        slab = f.between(u0, u1, dx_m)
        q0, q1 = f.axial(u0)[0], f.axial(u1)[0]
        q = slab['triangle_outward_m3_s'].ravel()[f.slots]
        # Every shared edge contributes two equal and opposite enthalpy rates.
        donor = np.empty(f.B.shape[1], int)
        positive = f.sign > 0
        donor[f.cols[positive]] = f.rows[positive]
        reverse = (~positive) & (q > 0)
        donor[f.cols[reverse]] = f.rows[reverse]
        owners = donor[f.cols]
        transverse = coo_matrix((q, (f.rows, owners)), shape=(f.n, f.n)).tocsr()
        cap = WATER['rho_kg_m3']*WATER['cp_J_kgK']
        kd = WATER['k_W_mK']*dx_m
        if not np.isfinite(kd) or kd <= 0.:
            raise ValueError('Invalid slab conductance')
        heat = source*b.weight*dx_m
        adv = (diags(q1)+alpha*transverse)*(cap/kd)
        # Unknowns are j = conductive rate / (k dx) and theta = T - ref.
        # M j - B^T (alpha theta + known) = -theta_wall.
        bc = np.zeros(self.div.shape[1])
        for name, temperature in zip(('inner', 'outer'), wall):
            bc[self.boundary[name]] = ref-temperature
        matrix = bmat([[self.gram, -alpha*self.div.T], [self.div, adv]], format='csc')
        rhs = np.r_[bc+self.div.T @ known,
                    (cap*(q0*(inlet-ref)-transverse @ known)+heat)/kd]
        if not np.isfinite(rhs).all() or not np.isfinite(matrix.data).all():
            raise RuntimeError('Nonfinite energy system')
        lu = splu(matrix)
        result = lu.solve(rhs)
        result += lu.solve(rhs-matrix @ result)
        j = result[:len(bc)]
        theta = result[len(bc):]
        if not np.isfinite(result).all():
            raise RuntimeError('Nonfinite heat or temperature')
        outlet = self.law.check(ref+theta)
        stage = alpha*theta+known
        # Reconstruct signed rates independently of sparse advection assembly.
        conduction = (self.transform @ (j*kd)).reshape(f.n, 3)
        conv = np.zeros(3*f.n)
        conv[f.slots] = cap*q*stage[owners]
        conv = conv.reshape(f.n, 3)
        hin = cap*q0*(inlet-ref)
        hout = cap*q1*theta
        residual = hout-hin+conduction.sum(axis=1)+conv.sum(axis=1)-heat
        duty = {key: -float(kd*j[slots].sum()) for key, slots in self.boundary.items()}
        balance = float(hout.sum()-hin.sum()-heat.sum()-sum(duty.values()))
        # Scale by unsigned energy throughput, not the possibly zero net heat.
        rates = abs(hout)+abs(hin)+abs(heat)+abs(conv).sum(axis=1)+abs(conduction).sum(axis=1)
        scale = max(float(rates.sum()), cap*f.volume)
        wall_scale = max(float(abs(hout).sum()+abs(hin).sum()+abs(heat).sum()
                               +sum(abs(v) for v in duty.values())), cap*f.volume)
        constitutive = self.gram @ j-self.div.T @ stage-bc
        checks = dict(triangle_L1=float(abs(residual).sum()/scale),
                      closure=abs(balance)/wall_scale,
                      fourier=float(abs(constitutive).max()/max(1., abs(theta).max())))
        if not np.isfinite(list(checks.values())).all() or max(checks.values()) > 1.e-9:
            raise RuntimeError(f'Heat balance failure {checks}')
        return dict(outlet_K=outlet, wall_W=duty, source_W=float(heat.sum()),
                    inlet_W=float(hin.sum()), outlet_W=float(hout.sum()),
                    imbalance_W=balance, energy_checks=checks, mass_checks=slab['defects'],
                    triangle_residual_W=residual, outward_conduction_W=conduction,
                    outward_advection_W=conv, transverse_mass_kg_s=WATER['rho_kg_m3']
                    *slab['triangle_outward_m3_s'])
