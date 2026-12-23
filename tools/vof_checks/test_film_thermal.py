"""Resolution checks for optional flat-film thermal transport."""
from dataclasses import replace
import unittest
import numpy as np
from lica_thermal.film_heat import normal_resistance
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import PLIC
from lica_thermal.vof_phase import AirWater, thermal_conductance
from .film_reference import layer
from .film_thermal import DEPTH, RESERVOIR, layers, solve, vented_step
from .wetting import FLUID


class ThermalFilm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = PLIC('build/plic_002', 2)
        cls.pr = MovingMassProjection('build/moving_mass_002')
        cls.prop = AirWater(RESERVOIR, .8, flat_film_conduction=True)

    def test_end_to_end_resistance(self):
        for offset in (.05, .25, .5, .95):
            grid, a, _, _ = layers(self.k, 4, offset)
            resistance = normal_resistance(grid, a, self.prop, FLUID)
            expected = DEPTH*(1/self.prop.k_l+1/self.prop.k_g)
            np.testing.assert_allclose((resistance.lower+resistance.upper).sum(axis=1),
                                       expected, rtol=1.e-13, atol=0.)
            face = resistance.conductance(grid, 1.)
            self.assertFalse(face[:, 0, :].any())
            self.assertTrue((face[:, 1:, :] > 0).all())

    def test_no_change_to_aligned_or_lateral_faces(self):
        for offset in (0., .25):
            grid, a, _, _ = layers(self.k, 4, offset)
            base = replace(self.prop, flat_film_conduction=False)
            stock = thermal_conductance(grid, a, base, FLUID, .0002)
            series = thermal_conductance(grid, a, self.prop, FLUID, .0002)
            for d in (0, 2):
                np.testing.assert_array_equal(stock[d], series[d])
            if not offset:
                np.testing.assert_allclose(stock[1], series[1], rtol=1.e-13, atol=0.)
            else:
                self.assertGreater(np.max(abs(series[1]-stock[1])), 0.)

    def test_fixed_flux_and_interface_value(self):
        for offset in (0., .05, .25, .5, .75, .95):
            r = solve(self.k, 8, offset, True)
            self.assertLess(r['max_cell_error_K'], 1.e-8)
            self.assertLess(abs(r['interface_bias_K']), 1.e-8)
            self.assertLess(r['peak_relative_heat_defect'], 1.e-9)
        base = solve(self.k, 8, .25, False)
        self.assertGreater(abs(base['interface_bias_K']), .25)

    def test_transient_spatial_and_temporal_resolution(self):
        coarse, fine = [solve(self.k, n, .25, True, 24) for n in (4, 8)]
        self.assertLess(fine['matched_BE_error_K'], .35*coarse['matched_BE_error_K'])
        self.assertLess(fine['max_cell_error_K'], .023)
        self.assertLess(abs(fine['interface_bias_K']), .022)
        twice = solve(self.k, 8, .25, True, 48)
        self.assertLess(twice['max_cell_error_K'], .55*fine['max_cell_error_K'])

    def test_invalid_inputs_and_geometry(self):
        with self.assertRaises(ValueError):
            AirWater(RESERVOIR, .8, flat_film_conduction='no')
        g, a, _, _ = layer(self.k, 8)
        with self.assertRaisesRegex(ValueError, 'planar floor'):
            thermal_conductance(g, a, self.prop, FLUID, 1.)
        g, a, _, _ = layers(self.k, 4, .25)
        with self.assertRaisesRegex(ValueError, 'thermal properties'):
            normal_resistance(g, a, replace(self.prop, k_g=0.), FLUID)
        with self.assertRaisesRegex(ValueError, 'temperature'):
            normal_resistance(g, a, self.prop, FLUID).interface_temperature(a[:, :-1, :])

    def test_vented_balance_with_gas_circulation(self):
        for dt in (1.e-7, 5.e-8):
            row = vented_step(self.k, self.pr, True, True, dt)
            self.assertLess(row['transfer_kg'], 0.)
            self.assertLess(row['sensible_defect_J'], 1.e-16)
            self.assertLess(row['vapor_defect_kg'], 1.e-23)
            self.assertLess(row['volume_defect'], 1.e-10)
