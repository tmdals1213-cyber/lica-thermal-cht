"""Bore dissipation, nonlinear response and per-iteration conservation."""
import unittest

import numpy as np

from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_dissipation import DissipativeBore, dissipation_W
from .water_dissipation import (Bores, CASES, COUNTS, K, MW, RHO, SHIFTS, TW,
                                compare, fixture, radial, rejected)


class ThermoviscousTests(unittest.TestCase):
    def test_exact_constant_viscosity(self):
        ref, sol = radial('micro', fixed=True)
        U, R = ref['mean_m_s'], ref['radius_m']
        x = np.linspace(0., 1., 91)
        t, h, v = sol(x)
        np.testing.assert_allclose(t, 1.-x*x, rtol=0., atol=1.e-11)
        np.testing.assert_allclose(h, .5*x*x, rtol=0., atol=1.e-11)
        np.testing.assert_allclose(v-v[-1], 2.*(1.-x), rtol=0., atol=1.e-11)
        self.assertAlmostEqual(ref['rise_K'], MW*U**2/K, places=11)
        self.assertAlmostEqual(ref['gradient_Pa_m']*R**2/(8.*MW*U), 1., places=11)
        self.assertAlmostEqual(ref['bulk_mu_pressure_bias'], 0., places=11)

    def test_reference_refinement(self):
        x = np.linspace(0., 1., 257)
        for case in CASES:
            a, f = radial(case)
            b, g = radial(case, step=.01)
            self.assertAlmostEqual(a['gradient_Pa_m']/b['gradient_Pa_m'], 1., places=9)
            np.testing.assert_allclose(f(x), g(x), rtol=0., atol=1.e-9)
            q = 2.*np.pi*a['radius_m']*a['q_W_m2']
            self.assertAlmostEqual(q/(a['work_W_m']+a['added_W_m']), 1., places=12)

    def test_element_deposition_and_wall_trace(self):
        op, _ = fixture('tube', COUNTS[0], SHIFTS[1])
        b = op.flow
        rng = np.random.default_rng(136)
        mu = np.where(op.wet, MW*(1.+rng.random(b.area.shape)), np.nan)
        u = np.where(b.free, rng.normal(size=len(b.free)), 0.)
        power = dissipation_W(b, u, mu)
        self.assertFalse(power[~op.wet].any())
        self.assertTrue(np.all(power >= 0.))
        work = b.length*(u @ (b.stiffness(mu) @ u))
        self.assertAlmostEqual(power.sum()/work, 1., places=12)
        np.testing.assert_allclose(dissipation_W(b, -2.*u, mu), 4.*power)
        with self.assertRaises(ValueError):
            dissipation_W(b, u+1., mu)
        with self.assertRaises(ValueError):
            dissipation_W(b, u, -mu)

    def test_micro_feedback_and_conservation(self):
        op, outer = fixture('micro', 16.37, SHIFTS[1])
        T, wall, _, state, viscous, history = op.solve(outer, start_K=TW)
        self.assertGreater(len(history), 1)
        self.assertLess(history[-1]['gradient_Pa_m'], .99*history[0]['gradient_Pa_m'])
        self.assertLess(max(history[-1][key] for key in
                            ('mu_change', 'refreshed_heat', 'refreshed_force')), 1.e-9)
        self.assertGreater(np.nanmax(T), TW+1.)
        self.assertTrue(np.all(abs(wall-TW) < .01))
        self.assertAlmostEqual(viscous.sum()/(state[3]['drop_Pa']*op.flow.mass/RHO),
                               1., places=11)
        for row in history:
            self.assertEqual(row['extra_W'], 0.)
            self.assertLess(max(row['mass_defect'], row['work_defect'], row['heat_defect']),
                            1.e-11)
            np.testing.assert_allclose(row['port_mass_kg_s'], op.flow.mass, atol=0., rtol=1.e-12)
            self.assertAlmostEqual(row['exterior_W']/row['pressure_work_W'], 1., places=10)

    def test_translation_and_grid(self):
        for shift in SHIFTS:
            a, b, c = [compare('micro', n, shift)['relative_errors'] for n in COUNTS]
            for key in ('gradient', 'water_rms_over_rise', 'heating_L1', 'viscous'):
                self.assertLess(abs(b[key]), .33*abs(a[key]))
                self.assertLess(abs(c[key]), .33*abs(b[key]))
            self.assertLess(abs(c['gradient']), .0026)
            self.assertLess(c['speed_max_over_bulk'], .0051)
            self.assertLess(c['water_rms_over_rise'], .0014)
            self.assertLess(c['flux_rms'], .0045)

    def test_low_speed_limit(self):
        row = compare('tube', 16.37, SHIFTS[1])
        self.assertLess(abs(row['ratio_to_frozen_pressure']-1.), 3.e-9)
        self.assertTrue(2.e-7 < row['peak_cell_rise_K'] < 2.3e-7)
        self.assertLess(row['worst_work_defect'], 1.e-11)

    def test_separate_volumetric_source(self):
        case = compare('heated', 32.37, SHIFTS[1])
        ref, _ = radial('heated')
        step = case['final']
        self.assertGreater(step['extra_W']/step['viscous_W'], 1.e7)
        self.assertLess(abs(step['wall_W']-step['extra_W']-step['viscous_W']),
                        step['viscous_W']*1.e-5)
        self.assertLess(abs(case['ratio_to_frozen_pressure']-ref['ratio_to_isothermal_pressure']),
                        .001)
        self.assertTrue(-.15 < ref['bulk_mu_pressure_bias'] < -.14)
        self.assertLess(abs(case['bulk_mu_pressure_bias']-ref['bulk_mu_pressure_bias']), .002)

    def test_start_independence(self):
        op, outer = fixture('micro', COUNTS[1], SHIFTS[1])
        a, b = [op.solve(outer, start_K=T) for T in (278.15, 360.15)]
        np.testing.assert_allclose(a[0], b[0], rtol=0., atol=2.e-8)
        self.assertAlmostEqual(a[-1][-1]['gradient_Pa_m']/b[-1][-1]['gradient_Pa_m'],
                               1., places=8)

    def test_fixed_mu_and_density(self):
        op, outer = fixture('micro', COUNTS[0], SHIFTS[0], fixed=True)
        m = op.flow.mass
        state = op.solve(outer)
        self.assertEqual(len(state[-1]), 1)
        probe = WaterLaw([[278.15, 1100., MW, .5, 3900.], [373.15, 930., MW, .8, 4500.]])
        other = DissipativeBore(op.flow.g, m, law=probe).solve(outer)
        np.testing.assert_array_equal(state[0], other[0])
        np.testing.assert_array_equal(state[3][0], other[3][0])
        self.assertAlmostEqual(other[3][1][0][0].sum()*RHO/m, 1., places=12)

    def test_small_cut_and_unresolved(self):
        result = compare('micro', 8.000001, SHIFTS[0])
        self.assertLess(result['worst_work_defect'], 1.e-11)
        with self.assertRaisesRegex(ValueError, 'Unresolved cut triangle'):
            fixture('micro', 8.00000001, SHIFTS[0])

    def test_failed_iteration_and_out_of_table(self):
        self.assertIn('iteration limit', rejected())
        op, outer = fixture('micro', COUNTS[0], SHIFTS[1])
        with self.assertRaisesRegex(ValueError, 'outside liquid table'):
            op.solve(outer, start_K=TW, heating_W_m3=1.e14)
        for kwargs in (dict(start_K=380.), dict(start_K=[TW]), dict(heating_W_m3=-.01),
                       dict(heating_W_m3=np.nan), dict(maxiter=0), dict(maxiter=1.5)):
            with self.assertRaises(ValueError):
                op.solve(outer, **kwargs)

    def test_input_guards(self):
        g = Bores(8.37, SHIFTS[0])
        for kwargs in (dict(mass_kg_s=0.), dict(mass_kg_s=np.nan),
                       dict(mass_kg_s=1.e-5, law=False)):
            with self.assertRaises(ValueError):
                DissipativeBore(g, **kwargs)
        for invalid in (np.nan, -5., np.zeros(4)):
            with self.assertRaises(ValueError):
                DissipativeBore(g, 1.e-5).solve(invalid)


if __name__ == '__main__':
    unittest.main()
