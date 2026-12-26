"""Fixed-wall paired inversion checks. No experimental contact law implied."""
import unittest

import numpy as np

from lica_thermal.vof_paired import _pairs
from . import curved_contact as cc


class PairedContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = cc.PLIC('build/plic_002', 2)
        cls.grid, _ = cc.support(cls.kernel, 32, 'sphere')
        cls.a, cls.b, cls.dt = cc.snapshots(cls.grid, cc.SURFACE, .1)

    def setUp(self):
        self.base = cc.model(self.grid)
        self.pair = cc.paired(self.grid)

    def test_same_cell_shift_is_antisymmetric_and_zero_at_rest(self):
        forward = _pairs(self.pair, self.a, self.b)
        reverse = _pairs(self.pair, self.b, self.a)
        for i, (a, b) in enumerate(zip(forward, reverse)):
            np.testing.assert_array_equal(a, -b if i == 3 else b)
        self.assertGreater(max(abs(forward[3])), .05*self.grid.dx[0])
        _, speed = self.pair.measure(self.b, self.b, self.dt)
        np.testing.assert_array_equal(speed, 0.)

    def test_position_bias_dominates_direction_bias(self):
        case = cc.diagnosis(self.grid, cc.SURFACE)
        results = {(x['exact_positions'], x['exact_frame']): x['mae_over_U']
                   for x in case['substitutions']}
        self.assertGreater(results[False, False], .07)
        self.assertGreater(results[False, True], .07)
        self.assertLess(results[True, False], .005)

    def test_crossing_in_both_directions_and_oblique(self):
        for path, angle in ((.1, 0.), (-.1, 0.), (.1, 37.)):
            row = cc.compare(self.base, self.pair, cc.SURFACE, path, angle)
            self.assertGreater(row['new_cells'], 0)
            self.assertGreater(row['baseline']['mae_over_U'], .07)
            self.assertLess(row['paired']['mae_over_U'], .011)
            self.assertLess(row['paired']['peak_over_U'], .04)
            self.assertEqual(row['paired']['wrong_above_10pct'], 0)

    def test_shifted_grid_with_and_without_row_change(self):
        for offset in (-.15, -.02, .01, .15):
            g, height = cc.row_scan(self.kernel, offset)
            row = cc.compare(cc.model(g), cc.paired(g), height, .1)
            self.assertLess(row['paired']['mae_over_U'], .012)
            if abs(offset) < .1:
                self.assertGreater(row['baseline']['mae_over_U'], .02)

    def test_insufficient_shared_stencil_is_not_replaced_by_baseline(self):
        g, _ = cc.support(self.kernel, 48, 'sphere')
        row = cc.compare(cc.model(g), cc.paired(g), cc.SURFACE, .6)
        self.assertIn('Unbracketed', row['stopped'])
        self.assertNotIn('paired', row)
        with self.assertRaisesRegex(ValueError, 'shared mixed'):
            _pairs(self.pair, self.a, np.zeros_like(self.b))

    def test_unsupported_inputs_and_motion_guard(self):
        for dt in (np.nan, 0., -1.):
            with self.assertRaises(ValueError):
                self.pair.measure(self.a, self.b, dt)
        with self.assertRaisesRegex(ValueError, 'two-row'):
            self.pair.measure(self.a, self.b, self.dt, two_rows=True)
        other = cc.PairedFootprintAngle(self.grid, 80., speed_scale=cc.SCALE,
                                        min_deg=45., max_deg=135.)
        with self.assertRaisesRegex(ValueError, '90 degrees'):
            other.measure(self.a, self.b, self.dt)
        with self.assertRaisesRegex(ValueError, 'subcell'):
            self.pair.measure(*cc.snapshots(self.grid, cc.SURFACE, .8))
        self.assertIsNone(self.pair._relative)

    def test_shear_is_not_rigid_motion(self):
        case = cc.pinned(self.kernel)
        self.assertGreater(case['paired']['mae_m_s'], .0008)
        self.assertLess(case['two_rows']['mae_m_s'], .00006)

    def test_angle_reaches_force_projection(self):
        result = cc.coupled(self.kernel)
        self.assertLess(result['transfer_error_m_s'], 1.e-13)
        self.assertGreater(result['velocity_response_m_s'], 1.e-6)
        self.assertLess(abs(result['mass_relative']), 1.e-12)
        self.assertLess(result['continuity'], 1.e-10)
        self.assertLess(result['angle_constraint_deg'], 1.e-9)

    def test_lagged_angle_reaches_plic_transport(self):
        g, _ = cc.support(self.kernel, 24, 'plane')
        wet = cc.paired(g)
        dt = .1*g.dx[0]/cc.SPEED
        a, b = [cc.sphere_fraction(g, cc.ball_center('plane', d), cc.R)[0]
                for d in (-cc.SPEED*dt, 0.)]
        rate = [np.zeros_like(area) for area in g.areas]
        rate[0] = cc.SPEED*g.areas[0]
        with wet.from_history(a, b, dt):
            moved, _, log = g.advance(b, rate, dt, inflow=np.zeros((3, 2)), wetting=wet)
        self.assertIsNone(wet._relative)
        self.assertIsNone(wet._available)
        with wet.motion(np.zeros(3)):
            rest, _, _ = g.advance(b, rate, dt, inflow=np.zeros((3, 2)), wetting=wet)
        self.assertGreater(log['cut_plic'], 0)
        self.assertLess(abs(log['defect_m3']), 1.e-16)
        self.assertGreater(abs(moved-rest).max(), 1.e-5)
