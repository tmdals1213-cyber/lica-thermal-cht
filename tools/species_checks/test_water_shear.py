"""Distinguish independent momentum references from plate coupling checks."""
import unittest

import numpy as np

from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_shear import channel, solve_plates
from . import water_energy
from . import water_shear as ref


class WaterMomentum(unittest.TestCase):
    def test_poiseuille_with_two_half_cell_walls(self):
        n, h, mu, G = 32, ref.GAP/32, .0007, ref.DRIVE
        y = (np.arange(n)+.5)*h
        u, tau, report = channel(np.full(n, h), np.full(n, mu), drive_Pa_m=G)
        analytic = G*y*(ref.GAP-y)/(2.*mu)
        # Difference for this cell-centred wall rule and constant forcing.
        np.testing.assert_allclose(u, analytic+G*h*h/(8.*mu), rtol=1.e-12)
        np.testing.assert_allclose(tau, G*(ref.GAP/2.-np.arange(n+1)*h), atol=1.e-14)
        self.assertLess(report['work_defect'], 1.e-12)

    def test_smooth_water_pressure_reference(self):
        rows = [ref.pressure_reference(n) for n in (16, 32, 64, 128)]
        for key in ('velocity_L2', 'flow_relative', 'stress_over_total'):
            for a, b in zip(rows, rows[1:]):
                self.assertLess(b[key], .26*a[key])
        self.assertLess(rows[-1]['flow_relative'], .00014)
        self.assertLess(rows[-1]['velocity_L2'], .0001)
        self.assertLess(rows[-1]['stress_over_total'], 5.e-6)

    def test_viscosity_jump_and_single_traction(self):
        a, b = (ref.pressure_reference(n, True) for n in (32, 64))
        self.assertLess(b['flow_relative'], .26*a['flow_relative'])
        self.assertLess(b['velocity_L2'], .26*a['velocity_L2'])
        self.assertLess(b['stress_over_total'], 1.e-12)
        self.assertLess(b['momentum_defect'], 1.e-12)

    def test_unequal_widths_flow_control_and_dissipation(self):
        dy = np.array([.05, .3, .3, .3, .05])*.001
        mu = np.array([.0003, .0004, .0004, .0009, .0012])
        u, tau, state = channel(dy, mu, flow_m2_s=1.5e-5)
        G = state['drive_Pa_m']
        np.testing.assert_allclose(np.diff(tau), -G*dy, rtol=1.e-12)
        np.testing.assert_allclose(np.diff(u), .5*tau[1:-1]*((dy/mu)[1:]+(dy/mu)[:-1]))
        self.assertAlmostEqual(float(dy @ u), 1.5e-5, places=15)
        self.assertAlmostEqual(G*1.5e-5, state['dissipation_W_m2'], places=14)

    def test_agrees_with_existing_mac_restriction(self):
        self.assertLess(ref.mac_channel(32), 1.e-12)

    def test_existing_full_tensor_manufactured_solution(self):
        rows = [ref.tensor(n) for n in (5, 10, 20)]
        for r in rows:
            self.assertLess(r['symmetry_max'], 1.e-12)
            self.assertGreater(r['dissipation'], 0.)
            self.assertGreater(r['omitted_gradient_L2'], .05)
        for a, b in zip(rows, rows[1:]):
            self.assertLess(b['full_L2'], .27*a['full_L2'])
        self.assertLess(rows[-1]['full_L2'], .008)

    def test_invalid_channel_inputs(self):
        for dy, mu, args in [([1], [1], {}), ([1, 1], [1, 0], dict(flow_m2_s=1.)),
                             ([1, 1], [1, 1], dict(drive_Pa_m=np.nan)),
                             ([1, 1], [1, 1], dict(flow_m2_s=-1.)),
                             ([1, 1], [1, 1], dict(flow_m2_s=1., drive_Pa_m=1.))]:
            with self.assertRaises(ValueError):
                channel(dy, mu, **args)


class WaterFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = ref.Plates()
        cls.T, cls.flux, cls.result = solve_plates(cls.g, ref.HOT, ref.COLD,
                                                  drive_Pa_m=ref.PRESSURE)

    def test_pressure_feedback_and_each_balance(self):
        history = self.result['coupling_history']
        self.assertTrue(self.result['momentum_feedback'])
        self.assertFalse(self.result['density_feedback'])
        self.assertLess(history[-1]['mass_kg_s'][0], history[0]['mass_kg_s'][0])
        self.assertGreater(history[-1]['mass_kg_s'][1], history[0]['mass_kg_s'][1])
        for step in history:
            self.assertLess(step['mass_defect'], 1.e-12)
            self.assertLess(step['energy_residual'], 1.e-10)
            self.assertLess(max(step['heat_defect'], step['interface_defect']), 1.e-7)
            np.testing.assert_array_equal(step['drive_Pa_m'], ref.PRESSURE)
        self.assertLess(history[-1]['refreshed_momentum_defect'], 1.e-9)
        self.assertLess(history[-1]['mu_change'], 1.e-9)
        self.assertEqual(self.result['prescribed_flux_defects'], [0., 0.])

    def test_recompute_both_viscosities_and_pointwise_fluxes(self):
        for p, side in enumerate(('hot', 'cold'), 1):
            state = self.result['hydraulics'][side]
            wet = self.g.volume[p, 0, :, 0] > 0.
            expected = WaterLaw().properties(self.T[p][:, wet, :])['mu_Pa_s'].mean(axis=(0, 2))
            np.testing.assert_allclose(expected, state['mu_Pa_s'], rtol=1.e-9)
            f = self.flux[p-1]
            np.testing.assert_array_equal(np.diff(f[0], axis=0), 0.)
            self.assertFalse(f[1].any() or f[2].any())
            self.assertFalse(f[0][self.g.faces[0][p] == 0.].any())
            self.assertAlmostEqual(state['drop_Pa'], ref.PRESSURE[p-1]*.0064)

    def test_mass_replay_recovers_both_pressure_drives(self):
        rates = [self.result['streams'][key]['outlet_kg_s'] for key in ('hot', 'cold')]
        T, _, replay = solve_plates(self.g, ref.HOT, ref.COLD, mass_kg_s=rates)
        np.testing.assert_allclose(T, self.T, atol=1.e-7, rtol=0.)
        for step in replay['coupling_history']:
            np.testing.assert_allclose(step['mass_kg_s'], rates, rtol=1.e-12)
        np.testing.assert_allclose(step['drive_Pa_m'], ref.PRESSURE, rtol=2.e-9)

    def test_constant_water_reproduces_frozen_solution(self):
        T, flows, state = solve_plates(self.g, ref.HOT, ref.COLD, mass_kg_s=ref.MASS,
                                      law=water_energy.constant())
        old, _ = water_energy.solve(self.g, *flows, ref.HOT, ref.COLD)
        np.testing.assert_allclose(T, old, atol=1.e-8, rtol=0.)
        self.assertEqual(len(state['coupling_history']), 1)

    def test_iteration_limit_and_inlet_start(self):
        cases = ref.failures()
        self.assertIn('iteration limit', cases['one_outer_iteration'])
        self.assertIn('maximum principle', cases['midpoint_start'])
        ok = cases['same_flux_with_inlet_start']
        self.assertLessEqual(ok['temperature_max_K'], ref.HOT)
        self.assertGreaterEqual(ok['temperature_min_K'], ref.COLD)
        self.assertLess(ok['scaled_thermal_residual'], 1.e-10)

    def test_unsupported_geometry_and_controls(self):
        g, _, _ = water_energy.fixture(True)
        with self.assertRaisesRegex(ValueError, 'planar'):
            solve_plates(g, ref.HOT, ref.COLD, mass_kg_s=ref.MASS)
        for controls in [{}, dict(mass_kg_s=(1.,)), dict(drive_Pa_m=(-1., 1.)),
                         dict(mass_kg_s=ref.MASS, drive_Pa_m=ref.PRESSURE)]:
            with self.assertRaises(ValueError):
                solve_plates(self.g, ref.HOT, ref.COLD, **controls)
