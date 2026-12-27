"""Radial checks use the actual cut-cell energy assembly with two exterior traces."""
import unittest

import numpy as np

from lica_thermal.gyroid_cut_cht import solve as assemble
from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_radial import BoreSection
from .water_radial import (Bores, SHIFTS, DT, MASS, NUSSELT, TW, affine, compare)


class RadialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = Bores(8.37, SHIFTS[1])
        cls.op = BoreSection(cls.g, quadratic=True)

    def test_default_assembly(self):
        g = self.g
        before = g.volume.copy()
        zero = [np.zeros_like(a[1]) for a in g.faces]
        _, original = assemble(g, zero, zero, single_fluid=True, assembly_only=True)
        reference = BoreSection(g)
        self.assertFalse(reference.quadratic)
        self.assertEqual((reference.matrix-original['matrix']).nnz, 0)
        np.testing.assert_array_equal(reference.G, original['interface_G'])
        np.testing.assert_array_equal(before, g.volume)

    def test_conservative_and_constant(self):
        K = self.op.matrix
        for axis in (0, 1):
            self.assertLess(np.max(abs(K.sum(axis=axis))), 1.e-13)
        zero = np.zeros(self.g.shape[1:])
        T, wall, q, _ = self.op.solve(zero, TW)
        np.testing.assert_allclose(T[self.g.volume > 0.], TW, rtol=0., atol=1.e-12)
        self.assertTrue(np.isnan(T[self.g.volume == 0.]).all())
        np.testing.assert_array_equal(wall, TW)
        np.testing.assert_array_equal(q, 0.)

    def test_equal_k_linear_field(self):
        case = affine()
        self.assertGreater(case['baseline']['max_flux_W_m2'], 10.)
        corrected = case['quadratic']
        self.assertLess(corrected['max_T_K'], 1.e-10)
        self.assertLess(corrected['max_wall_K'], 1.e-10)
        self.assertLess(corrected['max_flux_W_m2'], 1.e-7)
        self.assertLess(max(corrected['energy']['defects'].values()), 1.e-10)

    def test_power_reversal(self):
        power = self.g.volume[1, 0]*1.e6
        T, wall, q, state = self.op.solve(power, TW)
        U, cold, p, opposite = self.op.solve(-power, TW)
        np.testing.assert_array_equal(np.isnan(U+T), self.g.volume == 0.)
        np.testing.assert_allclose((U+T)[self.g.volume > 0.], 2.*TW, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(wall+cold, 2.*TW, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(q, -p)
        for key in ('water_W', 'wall_W', 'exterior_W'):
            self.assertAlmostEqual(state[key]/power.sum(), 1., places=10)
            self.assertAlmostEqual(opposite[key]/power.sum(), -1., places=10)

    def test_conduction_refinement(self):
        for shift in SHIFTS:
            cases = [compare(n, shift) for n in (8.37, 16.37, 32.37)]
            a, b, c = [v['quadratic']['errors'] for v in cases]
            self.assertLess(b['water_rms_over_DT'], .31*a['water_rms_over_DT'])
            self.assertLess(c['water_rms_over_DT'], .31*b['water_rms_over_DT'])
            self.assertLess(c['wall_rms_K'], .0004)
            self.assertLess(c['flux_rms'], .004)
            self.assertLess(c['flux_max'], .021)
            for v in cases:
                for method in ('baseline', 'quadratic'):
                    self.assertLess(max(v[method]['defects'].values()), 1.e-10)
                self.assertLess(v['quadratic']['errors']['flux_rms'],
                                v['baseline']['errors']['flux_rms'])
                self.assertAlmostEqual(v['quadratic']['errors']['flux_mean'],
                                       v['baseline']['errors']['flux_mean'], places=11)

    def test_developed_heat_transfer(self):
        for shift in SHIFTS:
            case = compare(32.37, shift, developed=True)
            self.assertLess(max(case['momentum_defects'].values()), 1.e-10)
            self.assertEqual(case['water_mass_kg_s'], MASS)
            expected = -case['bulk_gradient_K_m']*case['h_m']*MASS*WATER['cp_J_kgK']
            self.assertAlmostEqual(expected/case['quadratic']['wall_W'], 1., places=11)
            a, b = [case[m]['errors'] for m in ('baseline', 'quadratic')]
            self.assertLess(abs(b['Nu']), .001)
            self.assertLess(abs(b['Nu']), .1*abs(a['Nu']))
            self.assertLess(b['flux_max'], .021)

    def test_exact_mixed_mean(self):
        x, weights = np.polynomial.legendre.leggauss(5)
        r2 = .5*(x+1.)
        mixed = np.average(DT*(1.5-2.*r2+.5*r2**2), weights=weights*(1.-r2))
        self.assertAlmostEqual(4.*DT/mixed, NUSSELT, places=13)

    def test_rejected_correction(self):
        case = compare(8.37, SHIFTS[0], solid_k=390., diagnostic=True)
        self.assertLess(max(case['rejected']['defects'].values()), 1.e-10)
        self.assertGreater(case['rejected']['reverse_patches'], 0)
        self.assertEqual(case['quadratic']['reverse_patches'], 0)
        self.assertLess(case['quadratic']['errors']['flux_max'], .08)

    def test_vertex_cut(self):
        a, b = [compare(n, SHIFTS[0]) for n in (8., 8.000001)]
        self.assertLess(b['min_volume_fraction'], 2.e-12)
        for case in (a, b):
            self.assertLess(case['quadratic']['errors']['flux_max'], .07)
            self.assertLess(max(case['quadratic']['defects'].values()), 1.e-10)

    def test_shape_guards(self):
        for kwargs in (dict(twin=True), dict(nx=2)):
            with self.assertRaisesRegex(ValueError, 'one layer'):
                BoreSection(Bores(8.37, SHIFTS[1], **kwargs), quadratic=True)
        with self.assertRaisesRegex(ValueError, 'support'):
            BoreSection(Bores(1.6, SHIFTS[0]), quadratic=True)
        with self.assertRaises(ValueError):
            BoreSection(self.g, solid_k=-1.)
        with self.assertRaises(RuntimeError):
            self.op._correct(half_cell=False)

    def test_invalid_loads(self):
        zero = np.zeros(self.g.shape[1:])
        for power, temp in ((zero-1., TW), (zero+np.nan, TW), (zero[1:], TW),
                            (zero, -1.), (zero, np.nan), (zero, np.ones(3))):
            with self.assertRaises(ValueError):
                self.op.solve(power, temp)
        with self.assertRaisesRegex(RuntimeError, 'Invalid computed'):
            self.op.solve(-self.g.volume[1, 0]*1.e10, TW)


if __name__ == '__main__':
    unittest.main()
