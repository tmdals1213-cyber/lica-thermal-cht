"""Regression tests for sampled wall data and the fixed-density feedback march."""
import unittest

import numpy as np

from lica_thermal.water_crossbound import BoundedMu
from lica_thermal.water_crossmarch import MarchFailure, solve
from lica_thermal.water_crossramp import march, slab_walls
from .water_crossramp import (GRIDS, SHIFTS, TIN, WALL, DX, VOLUME, MASS, WATER,
                              inputs, radial, sample, section, wall_reference)


class ScheduleTests(unittest.TestCase):
    def test_nonmatching_grid(self):
        _, k, t = inputs('ramp')
        x = DX*np.array([0., .17, .61, .87, 1.])
        np.testing.assert_allclose(slab_walls(x, k, t), wall_reference(x, 'ramp'),
                                   rtol=0., atol=2.e-12)

    def test_both_sides_and_multiple_knots(self):
        p = [[300., 310.], [320., 320.], [300., 340.], [340., 300.]]
        np.testing.assert_allclose(slab_walls([0., 4.], [0., 1., 2., 4.], p),
                                   [[315., 321.25]])

    def test_partial_schedule(self):
        wall = slab_walls([4., 5., 9.], [0., 10.], [[310., 350.], [330., 300.]])
        np.testing.assert_allclose(wall, [[319., 327.5], [324., 315.]])

    def test_preserves_integral_on_split(self):
        for name in ('step', 'ramp', 'split'):
            x, k, p = inputs(name)
            avg = slab_walls(x, k, p)
            exact = DX*(WALL[0]-TIN)*(1. if name=='step' else .875)
            self.assertAlmostEqual(np.diff(x) @ (avg[:, 0]-TIN), exact, places=13)

    def test_bad_axes(self):
        for bad in ([], [0.], [0., 0.], [0., np.nan], [1., 0.], [[0.], [1.]]):
            with self.assertRaises(ValueError):
                slab_walls(bad, [0., 1.], [WALL, WALL])
            with self.assertRaises(ValueError):
                slab_walls([0., 1.], bad, [WALL, WALL])

    def test_no_extrapolation(self):
        for knots in ([.2, 1.], [0., .9]):
            with self.assertRaises(ValueError):
                slab_walls([0., 1.], knots, [WALL, WALL])

    def test_bad_values_even_outside_domain(self):
        for p in ([WALL], [TIN, TIN], [[380., TIN], WALL], [[TIN, np.inf], WALL]):
            with self.assertRaises(ValueError):
                slab_walls([.2, .7], [0., 1.], p)


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = BoundedMu(section(GRIDS[0], .8, SHIFTS[1], True))
        cls.t = np.full(cls.model.flow.n, TIN)
        x, k, p = inputs('split')
        cls.x, cls.k, cls.p = x[:3], k, p
        cls.result = march(cls.model, cls.x, cls.t, k, p)

    def test_constant_path(self):
        f = self.model
        direct = solve(f, self.x, self.t, [WALL, WALL])
        through = march(f, self.x, self.t, [0., DX], [WALL, WALL])
        np.testing.assert_array_equal(direct['outlet_K'], through['outlet_K'])
        self.assertEqual(direct['drop_Pa'], through['drop_Pa'])

    def test_mass_and_enthalpy(self):
        a = self.result
        self.assertAlmostEqual(self.model.flow.volume, VOLUME, places=15)
        self.assertAlmostEqual(a['gain_W'], MASS*WATER['cp_J_kgK']*(a['outlet_bulk_K']-TIN), places=10)
        self.assertLess(abs(a['imbalance_W']), 1.e-10)
        self.assertLess(max(r['max_mass'] for r in a['slabs']), 1.e-9)
        self.assertLess(max(abs(r['interface_W']) for r in a['slabs']), 1.e-10)

    def test_feedback_direction(self):
        frozen = march(self.model, self.x, self.t, self.k, self.p, freeze_K=TIN)
        self.assertLess(self.result['drop_Pa'], frozen['drop_Pa'])
        self.assertGreater(float(np.ptp(self.result['outlet']['mu_Pa_s'])), 0.)

    def test_adiabatic_equilibrium(self):
        a = march(self.model, self.x, self.t, [0., DX], [[TIN, TIN]]*2)
        self.assertLess(abs(a['gain_W']), 1.e-10)
        np.testing.assert_allclose(a['outlet_K'], TIN, atol=1.e-9, rtol=0.)

    def test_march_failure(self):
        with self.assertRaises(MarchFailure) as exc:
            march(self.model, self.x, self.t, self.k, self.p, max_iter=1)
        self.assertEqual(exc.exception.slab, 1)

    def test_short_slab_still_needs_correction(self):
        ref = radial(.8, self.x[:2], wall_reference(self.x[:2], 'split'))
        a = sample(GRIDS[0], .8, SHIFTS[1], 'split', ref, first=True)
        self.assertGreater(a['peak']['raw_excursion_K'], .03)
        self.assertLess(a['peak']['area'], 1.)
        self.assertGreater(a['corrected_calls'], 0)
        self.assertLess(abs(a['bulk_error_K']), .03)

    def test_frozen_independent_reference(self):
        x = np.linspace(0., DX, 5)
        _, k, p = inputs('ramp')
        w = wall_reference(x, 'ramp')
        ref = radial(.8, x, w, frozen=True)
        a = march(self.model, x, self.t, k, p, freeze_K=TIN)
        self.assertLess(abs(a['drop_Pa']/ref['drop_Pa']-1.), .10)
        self.assertLess(abs(a['outlet_bulk_K']-ref['bulk_K']), 1.5)


if __name__ == '__main__':
    unittest.main()
