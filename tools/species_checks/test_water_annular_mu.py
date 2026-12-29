"""Numerical and failure checks for the optional two-temperature annulus."""
import unittest

import numpy as np

from lica_thermal.gyroid_exchanger import MU, WATER
from lica_thermal.water_annular_mu import solve
from lica_thermal.water_cht import WaterLaw
from .water_annulus import MASS, SHIFTS, section
from .water_annular_mu import CASES, compare, reference


class AnnularViscosityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = section(32.37, .5, SHIFTS[1], True)
        cls.hot = solve(cls.s, 353.15, 293.15)
        cls.cold = solve(cls.s, 293.15, 353.15)

    def test_temperature_and_no_slip(self):
        for name, temp in zip(('inner', 'outer'), (353.15, 293.15)):
            nodes = self.s.walls[name][1]
            np.testing.assert_allclose(self.hot['temperature_K'][nodes], temp, atol=1.e-12, rtol=0.)
            self.assertFalse(self.hot['velocity_m_s'][nodes].any())

    def test_flux_and_mass(self):
        for r in (self.hot, self.cold):
            q, y, z = r['volume_flux_m3_s']
            np.testing.assert_array_equal(q[0], q[1])
            self.assertFalse(y.any() or z.any())
            self.assertAlmostEqual(q[0].sum()*WATER['rho_kg_m3']/MASS, 1., places=12)
            np.testing.assert_array_equal(q[0] > 0., self.s.bore.area > 0.)

    def test_two_signed_heat_rates(self):
        for sign, r in zip((1, -1), (self.hot, self.cold)):
            a, b = (r['walls'][k]['heat_W_m'] for k in ('inner', 'outer'))
            self.assertGreater(sign*a, 0.)
            self.assertLess(abs(a+b)/abs(a), 1.e-10)
        self.assertAlmostEqual(self.hot['walls']['inner']['heat_W_m'],
                               -self.cold['walls']['inner']['heat_W_m'], places=10)

    def test_wall_order_matters(self):
        np.testing.assert_allclose(self.hot['temperature_K']+self.cold['temperature_K'],
                                   646.30, atol=1.e-10, rtol=0.)
        self.assertGreater(self.hot['gradient_Pa_m']/self.cold['gradient_Pa_m'], 1.20)
        self.assertLess(self.hot['walls']['inner']['drag_fraction'], .32)
        self.assertGreater(self.cold['walls']['inner']['drag_fraction'], .46)

    def test_constant_viscosity_matches_section(self):
        before = self.s.u.copy()
        fixed = WaterLaw([[290., 995., MU, .6, 4200.], [360., 995., MU, .6, 4200.]])
        r = solve(self.s, 353.15, 293.15, law=fixed)
        ref = self.s.momentum['gradient_Pa_m']
        self.assertAlmostEqual(r['gradient_Pa_m']/ref, 1., places=9)
        np.testing.assert_allclose(r['velocity_m_s'], before, atol=2.e-12, rtol=1.e-9)
        np.testing.assert_array_equal(self.s.u, before)

    def test_frozen_table_value_has_its_own_pressure_scale(self):
        r = solve(self.s, 353.15, 293.15, freeze_K=303.15)
        mu = float(WaterLaw().properties(303.15)['mu_Pa_s'])
        self.assertAlmostEqual(r['gradient_Pa_m']/self.s.momentum['gradient_Pa_m'],
                               mu/MU, places=9)
        np.testing.assert_allclose(r['velocity_m_s'], self.s.u, atol=2.e-12, rtol=1.e-9)

    def test_equal_wall_temperatures(self):
        r = solve(self.s, 353.15, 353.15)
        np.testing.assert_array_equal(r['temperature_K'], 353.15)
        self.assertEqual(r['walls']['inner']['heat_W_m'], 0.)
        self.assertEqual(r['walls']['outer']['heat_W_m'], 0.)
        self.assertGreater(r['conductance_W_mK'], 0.)

    def test_mass_scaling(self):
        half = section(32.37, .5, SHIFTS[1], True, mass=MASS/2.)
        r = solve(half, 353.15, 293.15)
        self.assertAlmostEqual(r['gradient_Pa_m']/self.hot['gradient_Pa_m'], .5)
        self.assertAlmostEqual(r['conductance_W_mK'], self.hot['conductance_W_mK'])

    def test_drag_and_pressure_work(self):
        for r in (self.hot, self.cold):
            self.assertLess(max(r['defects'].values()), 1.e-9)
            drag = sum(v['mean_shear_Pa']*v['perimeter_m'] for v in r['walls'].values())
            self.assertAlmostEqual(drag/(r['gradient_Pa_m']*self.s.bore.area.sum()), 1.)

    def test_radial_integral_and_log_temperature(self):
        for val in CASES.values():
            r = compare(self.s, .5, val, reference(.5, *val))
            self.assertLess(max(abs(v) for v in r['errors'].values()), .002)
            self.assertLess(r['max_node_error_K'], .4)

    def test_coarse_narrow_gap_mass_is_insufficient(self):
        val = CASES['hot_inside']
        exact = reference(.8, *val)
        coarse, fine = [compare(section(n, .8, SHIFTS[1], True), .8, val, exact)
                        for n in (16.37, 32.37)]
        self.assertLess(coarse['defects']['mass'], 1.e-12)
        self.assertGreater(abs(coarse['errors']['drop_100mm_Pa']), .04)
        self.assertLess(abs(fine['errors']['drop_100mm_Pa']), .001)

    def test_invalid_temperatures(self):
        for value in (np.nan, 275., 401., [300.]):
            with self.assertRaises(ValueError):
                solve(self.s, value, 323.15)
            with self.assertRaises(ValueError):
                solve(self.s, 353.15, 293.15, freeze_K=value)

    def test_input_domain(self):
        with self.assertRaises(ValueError):
            solve(section(16.37, .5, SHIFTS[1], False), 353.15, 293.15)
        with self.assertRaises(ValueError):
            solve(self.s, 353.15, 293.15, law={})
        law = WaterLaw([[290., 995., .001, .6, 4200.], [300., 995., .001, .6, 4200.]])
        with self.assertRaises(ValueError):
            solve(self.s, 353.15, 293.15, law=law)


if __name__ == '__main__':
    unittest.main()
