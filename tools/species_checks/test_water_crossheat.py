"""Conservation, reference and rejection checks for the optional energy march."""
import unittest

import numpy as np

from lica_thermal.water_annular_mu import solve as profile
from lica_thermal.water_crossheat import CrossHeat
from .water_annulus import section, SHIFTS
from .water_crossheat import CAP, LENGTH, VOLUME, WALL, compare, exact_change, source


class CrossHeatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = section(32.37, .5, SHIFTS[1], True)
        cls.h = CrossHeat(cls.s)
        cls.f = cls.h.flow
        cls.u, cls.v = [profile(cls.s, *p)['velocity_m_s'] for p in WALL]
        cls.zero = np.zeros(cls.f.n)
        cls.inlet = cls.zero+323.15
        cls.wall = np.array([315., 332.])
        cls.problem = (32.37, .5, SHIFTS[1], 4)

    def step(self, **kw):
        return self.h.advance(self.u, self.v, LENGTH, self.inlet, self.wall, self.zero, **kw)

    def test_interior_mass_matrix_and_edge_incidence(self):
        n = self.f.M.shape[0]
        np.testing.assert_allclose((self.h.gram[:n, :n]-self.f.M).data, 0., atol=1.e-12)
        self.assertEqual((self.h.div[:, :n]-self.f.B).nnz, 0)
        np.testing.assert_array_equal(np.asarray(self.h.div[:, n:].sum(axis=0)).ravel(), 1)

    def test_both_schemes_preserve_uniform_with_nonzero_radial_motion(self):
        for scheme in ('backward', 'midpoint'):
            a = self.h.advance(self.u, self.v, LENGTH, self.inlet, [323.15]*2,
                               self.zero, scheme=scheme)
            self.assertGreater(abs(a['transverse_mass_kg_s']).sum(), 1.e-6)
            np.testing.assert_allclose(a['outlet_K'], self.inlet, atol=1.e-10, rtol=0.)
            self.assertLess(max(map(abs, a['wall_W'].values())), 1.e-10)

    def test_uniform_increment_source_and_sign(self):
        q = self.f.axial(self.u)[0]
        gen = CAP*7.*q/(LENGTH*self.s.bore.weight)
        for scheme, wall in [('backward', 330.15), ('midpoint', 326.65)]:
            a = self.h.advance(self.u, self.u, LENGTH, self.inlet, [wall]*2, gen, scheme=scheme)
            np.testing.assert_allclose(a['outlet_K'], 330.15, rtol=0., atol=1.e-10)
            self.assertAlmostEqual(a['outlet_W']-a['inlet_W'], CAP*7.*VOLUME, places=10)
            self.assertAlmostEqual(a['source_W'], CAP*7.*VOLUME, places=10)

    def test_individual_triangle_and_shared_edge_balance(self):
        a = self.step()
        q0, q1 = [self.f.axial(u)[0] for u in (self.u, self.v)]
        budget = CAP*(q1*(a['outlet_K']-303.15)-q0*(self.inlet-303.15))
        for k in ('outward_conduction_W', 'outward_advection_W'):
            rates = a[k]
            budget += rates.sum(axis=1)
            sums = np.bincount(self.f.cols, rates.ravel()[self.f.slots])
            self.assertLess(abs(sums).max(), 1.e-13)
        self.assertLess(abs(budget).max(), 1.e-12)
        self.assertLess(a['wall_W']['inner'], 0.)
        self.assertGreater(a['wall_W']['outer'], 0.)
        self.assertAlmostEqual(sum(a['wall_W'].values()), a['outlet_W']-a['inlet_W'], places=10)

    def test_donor_temperatures_follow_each_flux_direction(self):
        a = self.step(scheme='midpoint')
        mass = a['transverse_mass_kg_s']
        adv = a['outward_advection_W']
        temp = .5*(self.inlet+a['outlet_K'])-303.15
        select = mass > 0.
        from lica_thermal.gyroid_exchanger import WATER
        expected = WATER['cp_J_kgK']*temp[:, None]*mass
        np.testing.assert_allclose(adv[select], expected[select], atol=1.e-14)

    def test_reference_temperature_invariance(self):
        for scheme in ('backward', 'midpoint'):
            a, b = [self.step(reference_K=ref, scheme=scheme) for ref in (290., 345.)]
            np.testing.assert_allclose(a['outlet_K'], b['outlet_K'], atol=1.e-9, rtol=0.)
            for k in a['wall_W']:
                self.assertAlmostEqual(a['wall_W'][k], b['wall_W'][k], places=9)

    def test_circular_energy_and_wall_integrals(self):
        a = compare(*self.problem)
        self.assertLess(a['rms_K'], .10)
        self.assertLess(abs(a['change_W']-exact_change(.5)), .03)
        self.assertLess(abs(a['wall_W']['inner']-a['inner_exact_W']), .03)
        self.assertLess(abs(a['wall_W']['outer']+a['inner_exact_W']), .05)
        self.assertLess(abs(a['imbalance_W']), 1.e-10)

    def test_missing_radial_source_changes_duty(self):
        a = compare(*self.problem, radial_term=False)
        self.assertGreater(abs(a['inner_mismatch_W']), .10)

    def test_independent_volume_source(self):
        for ratio in (.5, .8):
            from .water_annulus import OUTER
            r = np.linspace(OUTER*ratio, OUTER, 513)
            x, w = np.polynomial.legendre.leggauss(12)
            avg = sum(.5*v*source(.5*(1.+t), ratio, r) for t, v in zip(x, w))
            integral = 2.*np.pi*LENGTH*np.trapezoid(r*avg, r)
            self.assertAlmostEqual(integral, exact_change(ratio), delta=6.e-5)

    def test_axial_scheme_bias_in_wall_integral(self):
        a = compare(*self.problem, scheme='backward')
        self.assertAlmostEqual(a['inner_stage_integral_W'], .5*a['inner_exact_W'])
        self.assertNotAlmostEqual(a['inner_stage_integral_W'], a['inner_exact_W'])

    def test_variable_conductive_drive_no_net_source(self):
        a = self.step()
        self.assertEqual(a['source_W'], 0.)
        self.assertLess(max(a['mass_checks'].values()), 1.e-9)
        self.assertLess(max(a['energy_checks'].values()), 1.e-9)

    def test_invalid_temperature_and_shape(self):
        for inlet, wall, gen in [(self.zero, self.wall, self.zero),
                                 (self.inlet, [323., np.nan], self.zero),
                                 (self.inlet, self.wall, self.zero[:-1]),
                                 (self.inlet, self.wall, self.zero+np.inf)]:
            with self.assertRaises(ValueError):
                self.h.advance(self.u, self.v, LENGTH, inlet, wall, gen)

    def test_reject_bad_mass_scheme_and_spacing(self):
        with self.assertRaises(ValueError):
            self.h.advance(self.u, 1.01*self.v, LENGTH, self.inlet, self.wall, self.zero)
        with self.assertRaises(ValueError):
            self.h.advance(self.u, self.v, 0., self.inlet, self.wall, self.zero)
        with self.assertRaises(ValueError):
            self.step(scheme='other')

    def test_reject_superheated_outlet(self):
        with self.assertRaisesRegex(ValueError, 'outside liquid table'):
            self.h.advance(self.u, self.v, LENGTH, self.inlet, self.wall, self.zero+1.e12)


if __name__ == '__main__':
    unittest.main()
