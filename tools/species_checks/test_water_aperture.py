"""Aperture interpolation, developed pressure and fixed-density CHT regressions."""
import unittest

import numpy as np

from lica_thermal.gyroid_ibm import ProjectionFailure, StreamGeometry, SurfaceProjection
from lica_thermal.water_aperture import DevelopedDuct, solve_exchange
from . import water_aperture as ref


class ApertureTests(unittest.TestCase):
    def test_exact_bilinear_tent_and_zero_wall(self):
        g = ref.ShiftedSquares(5, (0., 0.))
        duct = DevelopedDuct(g, 1, ref.RATE)
        op = duct.op
        shape = [np.maximum(0., 1.-abs(2.*(x-origin)/ref.SIDE-1.))
                 for x, origin in zip(g.centres[1:], g.origins[0])]
        v = [np.zeros_like(a) for a in op.g.areas]
        v[0][:] = np.outer(*shape)
        full = op.E @ op.pack(v)[op.free]
        rate = op.unpack(op.F @ full)[0]
        np.testing.assert_allclose(rate.sum(axis=(1, 2)), ref.SIDE**2/4., rtol=1.e-12, atol=0.)
        self.assertFalse(rate[op.g.areas[0] == 0.].any())
        self.assertLess(abs(full[op.ghost_rows]+op.ghost_coefs*full[op.ghost_targets]).max(), 1.e-12)

    def test_positive_samples_at_partial_corner(self):
        for shift in ((.1, .25), (.001, .001)):
            q = ref.sample_flux(shift)
            self.assertLess(q['centroid']['minimum'], 0.)
            self.assertGreater(q['wall_hats']['minimum'], 0.)
            self.assertEqual(q['wall_hats']['negative'], 0)

    def test_centroid_weights_and_new_axial_map_are_distinct(self):
        g = ref.ShiftedSquares(4, (.3, .7))
        s = StreamGeometry(g, 1)
        original = SurfaceProjection(s, ref.WATER['rho_kg_m3'], ref.RATE)
        same = SurfaceProjection(s, original.rho, ref.RATE, developed_rectangular=False)
        new = DevelopedDuct(g, 1, ref.RATE).op
        for name in ('E', 'F', 'B', 'A'):
            self.assertEqual((getattr(original, name)-getattr(same, name)).nnz, 0)
        self.assertEqual((original.E-new.E).nnz, 0)
        n = original.sizes[0]
        self.assertEqual((original.F[n:]-new.F[n:]).nnz, 0)
        self.assertGreater((original.F[:n]-new.F[:n]).nnz, 0)
        self.assertGreaterEqual(new.G[:n].data.min(), 0.)
        self.assertLessEqual(float(new.G[:n].sum(axis=1).max()), 1.+1.e-10)

    def test_unresolved_pressure_sensitivity(self):
        normal, small = (ref.unrestricted_probe((a, a)) for a in (.1, .001))
        self.assertLess(small['smallest_scaled_singular_value'],
                        normal['smallest_scaled_singular_value']/1000.)
        # The exact unrestricted pressure spike depends on roundoff.
        result = ref.section_case(6, (.001, .001))
        self.assertAlmostEqual(result['min_open_fraction'], 1.e-6, places=14)
        self.assertLess(result['projection_defects']['pressure'], 1.e-9)

    def test_original_cell_balance_still_enforced(self):
        d = DevelopedDuct(ref.ShiftedSquares(6, (.1, .25)), 1, ref.RATE)
        velocity, _, _, _ = d.solve(np.full_like(d.section.area, ref.MU))
        # Zero integrated perturbation but nonzero local divergence.
        velocity[0][2, 4, 4] += d.op.inlet_speed
        velocity[0][2, 5, 4] -= d.op.inlet_speed
        with self.assertRaises(ProjectionFailure):
            d.op.project(velocity, .001)

    def test_incompatible_geometry_or_solver_is_rejected(self):
        g = ref.ShiftedSquares(4, (.3, .7))
        with self.assertRaisesRegex(ValueError, 'total-flow'):
            SurfaceProjection(StreamGeometry(g, 1), ref.WATER['rho_kg_m3'], ref.RATE,
                              inlet_profile=lambda pt: np.ones(len(pt)), developed_rectangular=True)
        g.faces[0][1, 2, 3, 3] *= .9
        with self.assertRaisesRegex(ValueError, 'rectangular'):
            DevelopedDuct(g, 1, ref.RATE)

    def test_invalid_rate_viscosity_and_centroid(self):
        g = ref.ShiftedSquares(5, (.1, .25))
        with self.assertRaises(ValueError):
            DevelopedDuct(g, 1, 0.)
        d = DevelopedDuct(g, 1, ref.RATE)
        with self.assertRaises(ValueError):
            d.solve(np.zeros_like(d.section.area))
        g.face_centroids[0][1, 1, 3, 3, 1] += .1*g.h
        with self.assertRaisesRegex(ValueError, 'centroid'):
            DevelopedDuct(g, 1, ref.RATE)


class SectionTests(unittest.TestCase):
    def test_grid_and_translation(self):
        errors = []
        for n in (6, 12, 24):
            rows = [ref.section_case(n, shift) for shift in ref.SHIFTS]
            for row in rows:
                self.assertGreater(row['minimum_flow_fraction'], 0.)
                self.assertLess(max(row['defects'].values()), 1.e-9)
                self.assertLess(max(row['projection_defects'].values()), 1.e-9)
                self.assertLess(row['local_mass_defect'], 1.e-9)
                self.assertLess(row['wall_residual_m_s'], 1.e-10)
            errors.append([max(r['relative_pressure_error'] for r in rows),
                           max(r['relative_drag_error'] for r in rows),
                           np.ptp([r['pressure_gradient_Pa_m'] for r in rows])/ref.gradient()])
        for a, b in zip(errors, errors[1:]):
            self.assertTrue((np.array(b) < .5*np.array(a)).all())
        self.assertTrue((np.array(errors[-1]) < [.0027, .007, .0003]).all())

    def test_pressure_and_wall_shear_with_transverse_temperature(self):
        rows = [ref.section_case(n, (.1, .25), True) for n in (6, 12, 24)]
        for a, b in zip(rows, rows[1:]):
            self.assertLess(b['relative_pressure_error'], .3*a['relative_pressure_error'])
            self.assertLess(b['relative_drag_error'], .55*a['relative_drag_error'])
        self.assertLess(rows[-1]['relative_pressure_error'], .0026)
        self.assertLess(rows[-1]['relative_drag_error'], .005)

    def test_reflection_and_flow_scaling(self):
        a = DevelopedDuct(ref.ShiftedSquares(6, (.15, .4)), 1, ref.RATE)
        b = DevelopedDuct(ref.ShiftedSquares(6, (.85, .6)), 1, 2.*ref.RATE)
        mu = np.full_like(a.section.area, ref.MU)
        _, f, _, p = a.solve(mu)
        _, q, _, r = b.solve(mu)
        np.testing.assert_allclose(2.*f[0][:, ::-1, ::-1], q[0], atol=1.e-22)
        self.assertLess(abs(r['drop_Pa']/p['drop_Pa']-2.), 1.e-10)

    def test_energy_feedback_and_mass(self):
        case = ref.exchange_case()
        first, last = case['history'][0], case['history'][-1]
        self.assertGreater(last['drops_Pa'][0], first['drops_Pa'][0])
        self.assertLess(last['drops_Pa'][1], first['drops_Pa'][1])
        self.assertLess(max(last['mu_change'], last['refreshed_force']), 1.e-8)
        for step in case['history']:
            self.assertLess(step['mass_defect'], 1.e-10)
            self.assertLess(step['thermal_residual'], 1.e-10)
            self.assertLess(max(step['heat_defect'], step['interface_defect']), 1.e-7)

    def test_energy_iteration_limit(self):
        g = ref.ShiftedSquares(4, (.1, .25), nx=6, twin=True)
        with self.assertRaisesRegex(RuntimeError, 'coupling limit'):
            solve_exchange(g, 353.15, 298.15, ref.RATES, maxiter=1)
