"""Heat-flux jump checks at fixed geometry and during a vented VOF step."""
from dataclasses import replace
import os
import unittest

import numpy as np
from lica_thermal.film_heat import FlatInterfaceHeat, normal_resistance
from . import film_thermal as ft
from .film_jump import reference


class FilmJump(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = ft.PLIC(os.environ.get('PLIC_BUILD', 'build/plic_002'), 2)
        pr = ft.MovingMassProjection(os.environ.get('PRESSURE_BUILD', 'build/moving_mass_002'))
        cls.data = reference(cls.k, pr)
        cls.prop = ft.AirWater(ft.RESERVOIR, .8, flat_film_conduction=True, flat_film_jump=True)

    def test_signed_energy_is_local_and_conservative(self):
        for n, offset in ((1, 0.), (4, 0.), (4, .25), (4, .95)):
            g, a, _, _ = ft.layers(self.k, n, offset)
            law = FlatInterfaceHeat(g, a, self.prop, ft.FLUID)
            e = (np.arange(9).reshape(3, 3)-4.)*2.e-9
            source = law.distribute(e)
            np.testing.assert_allclose(source.sum(axis=1), e, atol=0., rtol=1.e-15)
            self.assertTrue(np.all(source*e[:, None, :] >= 0.))
            self.assertFalse(source[~g.active].any())
            if not offset:
                self.assertFalse(law.down.any())
                expected = self.prop.k_g/(self.prop.k_l+self.prop.k_g)
                np.testing.assert_allclose(law.up, expected, atol=0., rtol=1.e-13)

    def test_zero_jump_returns_continuous_temperature(self):
        g, a, _, _ = ft.layers(self.k, 4, .25)
        ref = normal_resistance(g, a, self.prop, ft.FLUID)
        law = FlatInterfaceHeat(g, a, self.prop, ft.FLUID)
        t = np.random.default_rng(119).uniform(290., 310., g.shape)
        np.testing.assert_allclose(law.temperature(t, np.zeros((3, 3)), .0001),
                                   ref.interface_temperature(t), atol=1.e-12, rtol=0.)

    def test_prescribed_jumps_and_cell_integrals(self):
        self.assertEqual(len(self.data['fixed']), 60)
        for r in self.data['fixed']:
            x = r['corrected']
            self.assertLess(x['max_cell_error_K'], 2.e-9)
            self.assertLess(abs(x['interface_bias_K']), 2.e-9)
            self.assertLess(x['max_equilibrium_error'], 1.e-11)
            self.assertLess(x['max_jump_error_W_m2'], 5.e-6)
            self.assertLess(abs(x['heat_defect_W']), 1.e-13)
            if r['depth_over_dy'] == 4.25 and r['jump_W_m2'] == 1200.:
                # A correct surface value can coexist with biased bulk cells.
                self.assertLess(abs(r['continuous']['interface_bias_K']), 1.e-9)
                self.assertGreater(r['continuous']['max_cell_error_K'], .017)
                self.assertGreater(abs(r['continuous_bias_on_exact_cells_K']), .017)

    def test_imposed_humidity_and_both_signs(self):
        for r in self.data['fixed_humidity']:
            self.assertLess(abs(r['corrected']['error_W_m2']), 5.e-6)
            self.assertAlmostEqual(r['corrected']['interface_K'], r['reference_K'], places=8)
            self.assertLess(r['corrected']['jump_W_m2']*r['lower_flux_W_m2'], 0.)

    def test_phase_step_and_independent_local_ledger(self):
        rows = [r for r in self.data['steps'] if r['enabled']]
        self.assertEqual(len(rows), 15)
        for r in rows:
            self.assertEqual(r['state'], 'accepted')
            self.assertEqual(r['face_count'], 0 if r['depth_over_dy'] > 4. else 9)
            self.assertGreater(r['transfer_kg']*r['initial_jump_W_m2'], 0.)
            self.assertLess(r['latent_sum_defect_J'], 1.e-16)
            self.assertLess(r['sensible_defect_J'], 1.e-16)
            self.assertLess(r['vapor_defect_kg'], 1.e-23)
            self.assertLess(r['volume_defect'], 1.e-10)
            self.assertLessEqual(r['min_interface_K'], r['max_interface_K'])

    def test_weak_condensation_reversal(self):
        r = [x for x in self.data['steps']
             if x['depth_over_dy'] == 4.25 and x['initial_jump_W_m2'] == 10.]
        old, new = r
        self.assertLess(old['step_jump_W_m2'], 0.)
        self.assertGreater(new['step_jump_W_m2'], 9.7)
        self.assertLess(new['step_jump_W_m2'], 10.)
        for case in self.data['steps']:
            if case['state'] == 'rejected':
                self.assertFalse(case['enabled'])
                self.assertNotIn('transfer_kg', case)

    def test_step_sensitivity_is_retained(self):
        for depth in (4.001, 4.05, 4.25):
            steps = [x for x in self.data['step_sensitivity'] if x['depth_over_dy'] == depth]
            errors = [abs(x['step_jump_W_m2']-10.) for x in steps]
            self.assertEqual(len(errors), 4)
            self.assertTrue(all(x > y for x, y in zip(errors, errors[1:])))
            if depth == 4.001:
                self.assertGreater(errors[-1], 4.)
            if depth == 4.25:
                self.assertLess(errors[-1], .04)

    def test_invalid_switch_geometry_and_load(self):
        with self.assertRaises(ValueError):
            replace(self.prop, flat_film_conduction=False)
        with self.assertRaises(ValueError):
            replace(self.prop, flat_film_jump=1)
        g, a, _, _ = ft.layers(self.k, 4, .25)
        law = FlatInterfaceHeat(g, a, self.prop, ft.FLUID)
        with self.assertRaises(ValueError):
            law.distribute(np.full((3, 3), np.nan))
        with self.assertRaises(ValueError):
            law.distribute(a)
        with self.assertRaises(ValueError):
            law.temperature(a, np.zeros((3, 3)), 0.)
        a[0, 4, 0] += .01
        with self.assertRaisesRegex(ValueError, 'planar floor'):
            FlatInterfaceHeat(g, a, self.prop, ft.FLUID)
