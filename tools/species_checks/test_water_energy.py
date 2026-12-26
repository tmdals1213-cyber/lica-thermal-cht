"""Small on-grid and independent checks of the optional water energy solve."""
import unittest

import numpy as np

from . import water_energy as ref
from lica_thermal.water_cht import WaterLaw, solve as variable


class WaterEnergyTests(unittest.TestCase):
    def test_water_table_between_nodes(self):
        errors = ref.properties()
        self.assertLess(max(errors['HEOS'].values()), 5.e-4)
        self.assertLess(errors['HEOS']['enthalpy_difference'], 2.e-6)
        self.assertLess(max(errors['IF97'].values()), 6.e-4)

    def test_range_and_malformed_data_are_rejected(self):
        law = WaterLaw()
        for bad in (270., 374., np.nan, np.inf):
            with self.assertRaises(ValueError):
                law.properties(bad)
        for bad in ([[300., 1., 1., 1., 1.]]*2,
                    [[300., 1., 1., 1., 1.], [310., 1., 0., 1., 1.]]):
            with self.assertRaises(ValueError):
                WaterLaw(bad)

    def test_integrated_linear_cp_and_zero_secant(self):
        law = ref.linear_properties()
        T = np.array([301., 310., 335., 350., 357.])
        expect = 3900.*(T-300.)+4.*(T-300.)**2
        np.testing.assert_allclose(law.enthalpy(T, 300.), expect, rtol=2.e-13)
        self.assertAlmostEqual(float(law.secant(342., 342.)), 4236.)
        self.assertAlmostEqual(float(law.secant(342.+1.e-9, 342.)), 4236., places=7)

    def test_two_independent_energy_balances(self):
        result = ref.series_reference()
        self.assertLess(result['max_error_K'], 2.e-8)
        self.assertLess(result['energy_defect'], 1.e-7)
        self.assertLess(result['interface_defect'], 1.e-7)

    def test_curved_replay_and_two_linear_solvers(self):
        result = ref.channels()
        self.assertLess(result['replay_max_K'], 1.e-8)
        self.assertLess(result['direct_iterative_max_K'], 1.e-7)
        self.assertGreater(abs(result['variable_W']-result['reference_W']), .001)
        self.assertLess(result['energy_defect'], 1.e-7)
        self.assertLess(result['interface_defect'], 1.e-7)
        self.assertLessEqual(result['history'][-1], 1.e-10)
        self.assertGreater(result['variable_iterations'], 1)

    def test_outlet_enthalpy_and_reference_mass(self):
        g, hot, cold = ref.fixture(True)
        law = WaterLaw()
        T, report = ref.solve(g, hot, cold, ref.HOT, ref.COLD, water_law=law)
        self.assertFalse(report['momentum_feedback'])
        for i, (name, face, flux, Tin) in enumerate(
                [('hot', -1, hot, ref.HOT), ('cold', 0, cold, ref.COLD)], 1):
            outlet = T[i, face]
            valid = flux[0][-1] > 0.
            mass = ref.WATER['rho_kg_m3']*flux[0][-1][valid]
            energy = mass @ law.enthalpy(outlet[valid], Tin)
            stream = report['streams'][name]
            self.assertAlmostEqual(stream['heat_gained_W'], energy, places=10)
            self.assertAlmostEqual(mass.sum(), stream['inlet_kg_s'], places=14)
            self.assertAlmostEqual(float(law.enthalpy(stream['outlet_K'], Tin)),
                                   energy/mass.sum(), places=6)

    def test_temperature_limit_and_failed_iteration(self):
        failures = ref.failures()
        self.assertIn('iteration limit', failures['limit'])
        self.assertIn('outside', failures['outside'])

    def test_nonconservative_and_leaking_fluxes(self):
        g, hot, cold = ref.fixture(True)
        hot[0][1] *= .9
        with self.assertRaisesRegex(ValueError, 'Nonconservative'):
            variable(g, hot, cold, ref.HOT, ref.COLD, law=WaterLaw())
        hot[0][1] = hot[0][0]
        cold[0][0, 0, 0] = 1.e-8
        with self.assertRaisesRegex(ValueError, 'closed face'):
            variable(g, hot, cold, ref.HOT, ref.COLD, law=WaterLaw())

    def test_unsupported_couplings_raise(self):
        g, a, b = ref.fixture()
        for extra in (dict(single_fluid=True), dict(mixed_outlet=True), dict(assembly_only=True)):
            with self.assertRaisesRegex(ValueError, 'two-stream'):
                ref.solve(g, a, b, ref.HOT, ref.COLD, water_law=WaterLaw(), **extra)

    def test_fouling_remains_in_series(self):
        g, a, b = ref.fixture()
        _, clean = ref.solve(g, a, b, ref.HOT, ref.COLD, water_law=WaterLaw())
        extra = np.full(len(g.patches['area']), .001)
        _, dirty = ref.solve(g, a, b, ref.HOT, ref.COLD, water_law=WaterLaw(), fouling_m2K_W=extra)
        self.assertLess(dirty['heat_transfer_W'], clean['heat_transfer_W'])
        self.assertLess(dirty['relative_interface_balance'], 1.e-7)

    def test_exit_backflow_is_counted_from_the_actual_face(self):
        g, a, b = ref.fixture(True)
        j, k = np.argwhere(a[0][0] > 0.)[0]
        a[0][:, j, k] *= -.25
        _, report = ref.solve(g, a, b, ref.HOT, ref.COLD, water_law=WaterLaw())
        reverse = -a[0][-1, j, k]*ref.WATER['rho_kg_m3']
        self.assertGreater(reverse, 0.)
        self.assertAlmostEqual(report['streams']['hot']['total_boundary_reverse_inflow_kg_s'],
                               reverse, places=15)
        self.assertEqual(report['streams']['cold']['total_boundary_reverse_inflow_kg_s'], 0.)
        self.assertLess(report['relative_heat_balance'], 1.e-7)
