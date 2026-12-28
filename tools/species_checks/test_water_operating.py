"""Steady pressure control with feedback, including near-turning-point failures."""
import unittest
import numpy as np

from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_massline import heated_line
from lica_thermal.water_operating import pressure_line, UnbracketedPressure
from .water_operating import (A, CASES, D, L, analytic, independent, inputs, scan,
                              thermal_reference, turning_point)


class PressureControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = TransientMassProjection('build/transient_mass_001')
        cls.refs = {k: independent(k) for k in CASES}
        cls.lines = {k: pressure_line(cls.op, cells=128, **inputs(k)) for k in CASES}

    def solve(self, case='heat', **kwargs):
        return pressure_line(self.op, cells=32, **{**inputs(case), **kwargs})

    def test_linear_viscosity_exact(self):
        sample = analytic(self.op)
        self.assertLess(abs(sample['relative_error']), 1.e-11)
        self.assertGreater(sample['flow_kg_s']/sample['frozen_mu_kg_s'], 1.2)

    def test_isothermal_pressure_control(self):
        props = WaterLaw().properties(293.15)
        rho, mu = props['rho_kg_m3'], props['mu_Pa_s']
        exact = 155.*A*D**2*rho/(32.*L*mu)
        r = self.solve(heat_W=0., bracket_kg_s=(1.e-6, 5.e-6))
        self.assertAlmostEqual(r['flow_kg_s']/exact, 1., places=11)
        np.testing.assert_allclose(r['temperature_K'], 293.15)
        self.assertEqual(r['acceleration_Pa'], 0.)

    def test_reference_and_refinement(self):
        for k in ('heat', 'cool', 'heat_fixed', 'cool_fixed'):
            m = self.refs[k]['flow_kg_s']
            errors = [abs(scan(self.op, k, n)['flow_kg_s']/m-1.) for n in (8, 16, 32, 64)]
            self.assertTrue(np.all(np.diff(errors) < 0.))
            self.assertLess(abs(self.lines[k]['flow_kg_s']/m-1.), 1.6e-5)
            self.assertLess(abs(self.lines[k]['temperature_K'][-1]-self.refs[k]['outlet_K']), .001)

    def test_every_face_and_segment(self):
        law = WaterLaw()
        for k, r in self.lines.items():
            tin, watts, dp, _, _, density = CASES[k]
            np.testing.assert_allclose(r['mass_kg_s'], r['flow_kg_s'], rtol=1.e-10)
            rho = density if density else law.properties(r['temperature_K'])['rho_kg_m3']
            np.testing.assert_allclose(r['volume_m3_s']*rho, r['mass_kg_s'], rtol=1.e-12)
            power = r['mass_kg_s']*law.enthalpy(r['temperature_K'], tin)
            np.testing.assert_allclose(np.diff(power), watts/128., atol=1.e-12, rtol=0.)
            self.assertLess(abs(r['inlet_Pa']/dp-1.), 1.e-10)
            self.assertLess(abs((r['friction_Pa']+r['acceleration_Pa'])/dp-1.), 1.e-9)
            self.assertLess(r['momentum_residual'], 1.e-9)

    def test_fixed_density_changes_operating_point(self):
        for key in ('heat', 'cool'):
            variable, fixed = self.lines[key], self.lines[key+'_fixed']
            self.assertEqual(fixed['acceleration_Pa'], 0.)
            self.assertGreater(abs(variable['flow_kg_s']/fixed['flow_kg_s']-1.), .003)
            self.assertGreater(abs(variable['temperature_K'][-1]-fixed['temperature_K'][-1]), .2)

    def test_two_independent_crossings(self):
        ref = thermal_reference(353.15, -1.)
        turn = turning_point()
        self.assertTrue(149.55 < turn['pressure_Pa'] < 149.7)
        for k, sign in (('cool_lower', -1), ('cool_upper', 1)):
            r = self.lines[k]
            self.assertGreater(sign*(r['flow_kg_s']-turn['flow_kg_s']), 0.)
            self.assertLess(abs(r['flow_kg_s']/self.refs[k]['flow_kg_s']-1.), .00018)
            self.assertLess(abs(r['temperature_K'][-1]-self.refs[k]['outlet_K']), .014)
            t = self.refs[k]['outlet_K']
            self.assertGreater(sign*(ref(t+.01)['pressure_Pa']-ref(t-.01)['pressure_Pa']), 0.)

    def test_same_sign_pair_requires_explicit_brackets(self):
        with self.assertRaises(UnbracketedPressure):
            self.solve('cool_lower', bracket_kg_s=(3.19e-6, 5.e-6))
        self.assertIn('rejected', scan(self.op, 'cool_lower', 8))

    def test_false_crossings_on_coarse_mesh(self):
        for key in ('cool_lower', 'cool_upper'):
            coarse = scan(self.op, key, 16, 149.55)
            self.assertLess(abs(coarse['pressure_error_Pa']), 2.e-8)
            self.assertIn('rejected', scan(self.op, key, 64, 149.55))

    def test_enthalpy_range_rejected_before_trial(self):
        with self.assertRaisesRegex(ValueError, 'enthalpy table'):
            self.solve('cool', bracket_kg_s=(3.e-6, 5.e-6))

    def test_invalid_controls(self):
        for args in (dict(bracket_kg_s=(0., 1.)), dict(bracket_kg_s=[4.e-6]),
                     dict(bracket_kg_s=(5.e-6, 4.e-6)), dict(bracket_kg_s=(1., np.inf)),
                     dict(pressure_drop_Pa=np.nan), dict(pressure_drop_Pa=0.),
                     dict(max_iter=0), dict(max_iter=2.5)):
            with self.assertRaises(ValueError):
                self.solve(**args)

    def test_failed_iterations_are_not_roots(self):
        with self.assertRaisesRegex(RuntimeError, 'momentum residual'):
            self.solve(max_passes=1)
        with self.assertRaises(RuntimeError):
            self.solve(max_iter=1)

    def test_endpoint_and_predictor_increment(self):
        kw = inputs('heat')
        for end in kw.pop('bracket_kg_s'):
            dp = heated_line(self.op, cells=32, heat_W=kw['heat_W'], length_m=L,
                             diameter_m=D, mass_kg_s=end, inlet_K=kw['inlet_K'])['inlet_Pa']
            self.assertEqual(self.solve(pressure_drop_Pa=dp)['flow_kg_s'], end)
        a = self.solve('cool', pseudo_s=1.e-4)
        b = self.solve('cool', pseudo_s=2.e-3)
        self.assertAlmostEqual(a['flow_kg_s']/b['flow_kg_s'], 1., places=10)
