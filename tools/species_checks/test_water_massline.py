"""Independent references and rejection checks for the 1D mass line."""
import unittest
import numpy as np

from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_massline import heated_line
from .water_massline import (A, D, L, M, V, CASES, COUNT, independent, inputs,
                             rejection, synthetic)


class MassLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = TransientMassProjection('build/transient_mass_001')
        cls.rows = {k: heated_line(cls.op, cells=64, **inputs(k)) for k in CASES}

    def line(self, **kw):
        return heated_line(self.op, **{**inputs('heat_mass'), 'cells': 32, **kw})

    def test_linear_density_logarithmic_reference(self):
        rows = [synthetic(n, self.op) for n in COUNT]
        error = np.abs([r['relative_error'] for r in rows])
        self.assertTrue(np.all(error[1:] < .3*error[:-1]))
        self.assertLess(error[-1], 3.e-7)
        self.assertLess(max(abs(r['delta_acceleration_Pa']) for r in rows), 1.e-12)

    def test_isothermal_half_cells(self):
        r = self.line(heat_W=0.)
        p = WaterLaw().properties(293.15)
        dp = 32.*p['mu_Pa_s']*L*M/(p['rho_kg_m3']*A*D**2)
        self.assertAlmostEqual(r['inlet_Pa']/dp, 1., places=11)
        np.testing.assert_allclose(r['pressure_Pa']/dp, 1.-(np.arange(32)+.5)/32.,
                                   rtol=0., atol=2.e-13)
        self.assertEqual(r['passes'], 1)

    def test_cp_quadrature_and_hydraulic_integral(self):
        for k, r in self.rows.items():
            with self.subTest(case=k):
                ref = independent(k)
                self.assertLess(abs(ref['outlet_K']-r['temperature_K'][-1]), 1.e-8)
                self.assertLess(abs(r['inlet_Pa']/ref['pressure_Pa']-1.), 3.e-5)
                self.assertAlmostEqual(r['acceleration_Pa'], ref['acceleration_Pa'], places=11)
                self.assertAlmostEqual(r['volume_m3_s'][-1]/ref['volumetric_out_m3_s'], 1., places=11)

    def test_recovered_flow_and_cell_energy(self):
        for k, r in self.rows.items():
            q = inputs(k)['heat_W']
            np.testing.assert_allclose(r['mass_kg_s'], r['mass_kg_s'][0], rtol=5.e-12, atol=0.)
            np.testing.assert_allclose(r['volume_m3_s']*r['rho_kg_m3'], r['mass_kg_s'],
                                       rtol=1.e-14, atol=0.)
            np.testing.assert_allclose(np.diff(r['energy_W']), q/64., rtol=0., atol=1.e-12)
            self.assertGreater(r['projection']['max_mass_residual_before_kg_m3_s'], 1.)
            self.assertLess(r['momentum_residual'], 1.e-10)
            self.assertEqual(r['passes'], 2)

    def test_mass_and_inlet_volume_controls(self):
        for kind in ('heat', 'cool'):
            a, b = self.rows[kind+'_mass'], self.rows[kind+'_volume']
            self.assertAlmostEqual(a['mass_kg_s'][0]/M, 1., places=12)
            self.assertAlmostEqual(b['volume_m3_s'][0]/V, 1., places=12)
            self.assertGreater(abs(b['mass_kg_s'][0]/M-1.), .001)
            self.assertGreater(abs(b['temperature_K'][-1]-a['temperature_K'][-1]), .05)
        self.assertGreater(self.rows['heat_volume']['mass_kg_s'][0],
                           self.rows['cool_volume']['mass_kg_s'][0])

    def test_volume_release_and_false_volume_constraint(self):
        for k, sign in [('heat_mass', 1.), ('cool_mass', -1.)]:
            r = self.rows[k]
            self.assertGreater(sign*(r['volume_m3_s'][-1]/r['volume_m3_s'][0]-1.), .02)
            wrong = r['volume_m3_s'][0]*r['rho_kg_m3'][-1]
            self.assertGreater(sign*(1.-wrong/M), .02)
            self.assertGreater(sign*r['acceleration_Pa'], 0.)

    def test_fixed_density_also_at_ports(self):
        r = self.line(mass_kg_s=None, inlet_m3_s=V, fixed_rho=995.7)
        self.assertEqual(r['acceleration_Pa'], 0.)
        np.testing.assert_allclose(r['volume_m3_s']/V, 1., rtol=1.e-12)
        self.assertAlmostEqual(r['mass_kg_s'][0]/V, 995.7, places=10)
        for kind in ('heat', 'cool'):
            a, b = self.rows[kind+'_mass'], self.rows[kind+'_fixed']
            np.testing.assert_allclose(a['temperature_K'], b['temperature_K'], atol=1.e-9, rtol=0.)
            self.assertGreater(abs(a['inlet_Pa']/b['inlet_Pa']-1.), .003)

    def test_projection_increment_independence(self):
        for dt in (1.e-4, 1.e-3, 2.e-3):
            r = self.line(cells=64, pseudo_s=dt)
            np.testing.assert_allclose(r['pressure_Pa'], self.rows['heat_mass']['pressure_Pa'],
                                       atol=1.e-9, rtol=0.)

    def test_rejections(self):
        errors = rejection(self.op)
        self.assertIn('momentum residual', errors['lagged'])
        self.assertIn('liquid table', errors['table_bounds'])
        self.assertIn('inlet control', errors['two_controls'])
        for opts in (dict(cells=1), dict(pseudo_s=0.), dict(heat_W=np.nan),
                     dict(mass_kg_s=None), dict(fixed_rho=-3.), dict(diameter_m=0.),
                     dict(max_passes=0), dict(inlet_K=200.), dict(mass_kg_s=-M)):
            with self.assertRaises(ValueError):
                self.line(**opts)

    def test_corrupt_projection_rejected(self):
        op = self.op

        class Leak:
            def project(self, *args, **kwargs):
                m, p, audit = op.project(*args, **kwargs)
                m[0][-1] *= 1.0001
                return m, p, audit

        with self.assertRaisesRegex(RuntimeError, 'projection failed conservation'):
            heated_line(Leak(), cells=8, **inputs('cool_volume'))

    def test_corrupt_pressure_rejected_after_thermal_refresh(self):
        op = self.op

        class Biased:
            def project(self, *args, **kwargs):
                m, p, audit = op.project(*args, **kwargs)
                p[0] += .01
                return m, p, audit

        with self.assertRaisesRegex(RuntimeError, 'momentum residual'):
            heated_line(Biased(), cells=16, **inputs('heat_mass'))

    def test_grid_sensitivity(self):
        for k in ('heat_mass', 'cool_volume'):
            ref = independent(k)
            pressure = [heated_line(self.op, cells=n, **inputs(k))['inlet_Pa'] for n in COUNT]
            errors = np.abs(np.array(pressure)/ref['pressure_Pa']-1.)
            self.assertTrue(np.all(errors[1:] < .3*errors[:-1]))
