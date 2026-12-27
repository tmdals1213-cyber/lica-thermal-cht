"""Bore geometry, radial pressure, viscous resistance and two-stream checks."""
import unittest

import numpy as np

from lica_thermal.gyroid_exchanger import WATER, MU
from lica_thermal.water_bore import DevelopedBore, solve_exchange
from .water_bore import Bores, RADIUS, RATE, RATES, SHIFTS, compare, feedback, near_vertex, reference


class BoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = Bores(8.37, SHIFTS[1], nx=3)
        cls.b = DevelopedBore(cls.g, 1, RATE)

    def test_identity_and_boundary(self):
        b = self.b
        K = b.stiffness(MU)
        np.testing.assert_allclose((K-K.T).toarray(), 0., atol=1.e-16)
        np.testing.assert_allclose(K @ np.ones(len(b.free)), 0., atol=2.e-16)
        u, _, p, state = b.solve(MU)
        self.assertTrue(np.all(u[~b.free] == 0.))
        self.assertTrue(np.all(b.wall_shear(u, MU) > 0.))
        np.testing.assert_allclose(-np.diff(p)/self.g.h, state['gradient_Pa_m'])
        self.assertLess(max(state['defects'].values()), 1.e-12)

    def test_physical_apertures(self):
        b = self.b
        u, flux, _, state = b.solve(MU)
        np.testing.assert_array_equal(flux[0] > 0., self.g.faces[0][1] > 0.)
        np.testing.assert_allclose(flux[0].sum(axis=(1, 2))*WATER['rho_kg_m3'], RATE, rtol=1.e-13)
        for axis, component in enumerate(flux):
            self.assertFalse(np.any(np.diff(component, axis=axis)))
        self.assertFalse(np.any(flux[1]) or np.any(flux[2]))
        force = state['gradient_Pa_m']*self.g.faces[0][1, 0].sum()
        self.assertAlmostEqual(state['reaction_N_m']/force, 1., places=12)
        self.assertAlmostEqual((u @ (b.stiffness(MU) @ u))*WATER['rho_kg_m3']/
                               (state['gradient_Pa_m']*RATE), 1., places=12)

    def test_linear_scaling(self):
        u, _, p, _ = self.b.solve(MU)
        v, _, q, _ = DevelopedBore(self.g, 1, 2.*RATE).solve(3.*MU)
        np.testing.assert_allclose(v, 2.*u, atol=0., rtol=2.e-12)
        np.testing.assert_allclose(q, 6.*p, atol=0., rtol=2.e-12)

    def test_translation_and_refinement(self):
        for shift in SHIFTS:
            a, b = [compare(n, shift)['relative_errors'] for n in (8.37, 16.37)]
            for name in ('area', 'perimeter', 'gradient', 'speed_max_over_centre'):
                self.assertLess(abs(b[name]), .30*abs(a[name]))
            self.assertLess(abs(b['gradient']), .01)
            self.assertLess(b['shear_mean_abs'], .03)
            self.assertLess(b['shear_max_abs'], .08)

    def test_radius_at_fixed_spacing(self):
        for n in (12.8, 16., 19.2):
            r = compare(n, SHIFTS[1], n*.0000625)
            self.assertAlmostEqual(r['h_m'], .000125)
            self.assertLess(abs(r['relative_errors']['gradient']), .018)

    def test_radial_reference(self):
        x = np.linspace(0., 1., 17)
        G, u = reference(RADIUS, x, True)
        q, v = reference(RADIUS, x, True, order=14)
        self.assertTrue(np.all(np.diff(u) < 0.))
        self.assertEqual(u[-1], 0.)
        self.assertAlmostEqual(G/q, 1., places=13)
        np.testing.assert_allclose(u, v, atol=0., rtol=2.e-13)
        r = compare(32.37, SHIFTS[1], variable=True)
        self.assertLess(abs(r['relative_errors']['gradient']), .005)
        self.assertLess(r['relative_errors']['speed_max_over_centre'], .004)
        self.assertLess(r['relative_errors']['shear_max_abs'], .05)

    def test_vertex_and_small_cut(self):
        a, b = [compare(n, SHIFTS[0]) for n in (8., 8.000001)]
        self.assertLess(b['min_area_fraction'], 2.e-12)
        self.assertGreater(b['min_flow_fraction'], 0.)
        self.assertLess(abs(b['gradient_Pa_m']/a['gradient_Pa_m']-1.), 1.e-6)
        self.assertIn('Unresolved', near_vertex()['rejected'])

    def test_input_guards(self):
        for phase, mass in ((0, RATE), (2, RATE), (1, 0.), (1, np.nan)):
            with self.assertRaises(ValueError):
                DevelopedBore(self.g, phase, mass)
        for mu in (-MU, 0., np.nan, np.inf, np.ones(3)):
            with self.assertRaises(ValueError):
                self.b.solve(mu)
        wet = self.b.area > 0.
        self.b.solve(np.where(wet, MU, np.nan))
        with self.assertRaises(ValueError):
            self.b.solve(np.where(wet, np.nan, MU))

    def test_geometry_guards(self):
        g = Bores(6.37, SHIFTS[0])
        g.node_field[0, 0, 4, 4] += g.h
        with self.assertRaisesRegex(ValueError, 'extruded'):
            DevelopedBore(g, 1, RATE)
        g.node_field[0, 0] = g.node_field[0, 1]
        g.patches['area'] *= .95
        with self.assertRaisesRegex(ValueError, 'patches'):
            DevelopedBore(g, 1, RATE)
        g.faces[0][1, 1] *= .99
        with self.assertRaisesRegex(ValueError, 'geometry'):
            DevelopedBore(g, 1, RATE)

    def test_feedback(self):
        r = feedback()
        first, last = r['history'][0], r['history'][-1]
        self.assertGreater(last['drops_Pa'][0], first['drops_Pa'][0])
        self.assertLess(last['drops_Pa'][1], first['drops_Pa'][1])
        self.assertGreater(last['heat_W'], 0.)
        self.assertLess(max(last['mu_change'], last['refreshed_force']), 1.e-8)
        for row in r['history']:
            for name in ('mass_defect', 'heat_defect', 'interface_defect', 'thermal_residual'):
                self.assertLess(row[name], 1.e-8)
        for name, m in zip(('hot', 'cold'), RATES):
            self.assertAlmostEqual(r['streams'][name]['outlet_kg_s']/m, 1., places=12)

    def test_coupling_guards(self):
        g = Bores(6.37, SHIFTS[1], nx=4, twin=True)
        with self.assertRaisesRegex(RuntimeError, 'coupling limit'):
            solve_exchange(g, 353.15, 298.15, RATES, maxiter=1)
        for hot, cold in ((290., 310.), (380., 305.)):
            with self.assertRaises(ValueError):
                solve_exchange(g, hot, cold, RATES)


if __name__ == '__main__':
    unittest.main()
