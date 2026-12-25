"""Independent signs and distances, short solver coupling and rejection paths."""
import unittest

import numpy as np

from lica_thermal.vof_footprint import _segments, _quadratic
from . import footprint as fp


class FootprintChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = fp.PLIC('build/plic_002', 2)
        cls.projection = fp.MovingMassProjection('build/moving_mass_002')

    def cap(self, kind='plane'):
        g, height = fp.support(self.kernel, 24, kind)
        return fp.model(g), height, fp.drop(g, height, kind, 90.)

    def test_length_weighted_segments_with_shared_edge(self):
        # Two coplanar triangles. The diagonal is both a shared edge
        # and the exact plane intersection. Length must be counted once.
        tri = np.array([[[[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]],
                         [[0., 0., 0.], [1., 0., 1.], [0., 0., 1.]]]])
        dx = np.array([2., 4., 3.])
        for signed, length, position in ((tri[..., 0]-tri[..., 2], np.sqrt(13.), [1., 0., 1.5]),
                                         (tri[..., 0]-.2, 3., [.4, 0., 1.5])):
            keep, size, pos = _segments(tri, signed, np.ones((1, 2), bool), dx)
            self.assertTrue(keep[0])
            np.testing.assert_allclose(size, [length], atol=1.e-14)
            np.testing.assert_allclose(pos, [position], atol=1.e-14)

    def test_stationary_and_signed_motion_on_both_supports(self):
        for kind in ('plane', 'sphere'):
            wet, height, a = self.cap(kind)
            np.testing.assert_allclose(fp.shifted(wet.grid, height, kind, 0.), a, atol=1.e-13)
            _, stationary = wet.measure(a, a, 1.e-4)
            np.testing.assert_array_equal(stationary, 0.)
            stats = fp.comparison(wet, height, kind, a, .3)
            self.assertGreater(stats['newly_occupied'], 0)
            self.assertEqual(stats['sign_errors'], 0)
            self.assertLess(stats['mae_over_U'], .025)
            self.assertLess(stats['max_error_over_U'], .05)

    def test_translation_moves_liquid_and_uses_corrected_speed(self):
        row = fp.transport(self.kernel, 24)
        self.assertGreater(row['cut_sweeps'], 20)
        self.assertEqual(row['history_sign_errors']+row['corrected_sign_errors'], 0)
        self.assertLess(row['speed_transfer_error_m_s'], 1.e-14)
        self.assertLess(row['history_mae_over_U'], .02)
        self.assertLess(row['corrected_mae_over_U'], .02)
        self.assertLess(row['max_defect_m3'], 1.e-17)
        self.assertGreater(row['max_alpha_change_vs_static'], 1.e-4)

    def test_no_slip_shear_preserves_bias_and_reduces_it(self):
        row = fp.pinned(self.kernel, 24)
        self.assertEqual(row['exact_m_s'], 0.)
        self.assertAlmostEqual(row['x_average_m_s'], .0065)
        for field in ('proxy_mae_m_s', 'history_mae_m_s'):
            self.assertGreater(row[field], .003)
            self.assertLess(row['corrected_mae_m_s'], .1*row[field])
        self.assertLess(row['corrected_peak_m_s'], .0006)

    def test_feedback_reaches_momentum(self):
        for kind in ('plane', 'sphere'):
            row = fp.coupled(self.kernel, self.projection, kind)
            self.assertEqual(row['alpha_change'], 0.)
            self.assertGreater(row['velocity_response_m_s'], 1.e-6)
            self.assertLess(row['mass_relative'], 1.e-10)
            self.assertLess(row['continuity'], 1.e-11)
            self.assertLess(row['angle_constraint_deg'], 1.e-9)

    def test_elapsed_interval_and_wall_subtraction(self):
        wet, height, a = self.cap()
        b = fp.shifted(wet.grid, height, 'plane', -.0001)
        line, v = wet.measure(b, a, .01)
        _, slow = wet.measure(b, a, .02)
        np.testing.assert_array_equal(v, slow*2)
        with wet.from_history(b, a, .01, [.01, 0., 0.]):
            wet.curvature(a)
            np.testing.assert_allclose(wet._speed[line.cut_ids],
                                       v-.01*line.outward[:, 0], atol=1.e-14)
        with self.assertRaisesRegex(RuntimeError, 'Supply contact'):
            wet.curvature(a)

    def test_invalid_snapshots_and_missing_second_row(self):
        wet, _, a = self.cap()
        for dt in (0., -.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                wet.measure(a, a, dt)
        bad = a.copy()
        for value in (-.01, np.nan, 1.1, .1):
            bad[0, 0, 0] = value
            with self.assertRaises(ValueError):
                wet.measure(a, bad, .1)
        for bad in (a[:-1], np.zeros_like(a), np.where(wet.grid.partial, a, 0.)):
            with self.assertRaises(ValueError):
                wet.measure(a, bad, .1, two_rows=True)
        curved, _, b = self.cap('sphere')
        with self.assertRaisesRegex(ValueError, 'flat'):
            curved.measure(b, b, .1, two_rows=True)

    def test_unresolved_stencils_fail(self):
        for u in ([0., 1., 2., 3.], [-1., -1., 1., 1.], [-1., 0., 1.]):
            with self.assertRaises(ValueError):
                _quadratic(np.array(u), np.zeros(len(u)), np.ones(len(u)))
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            _quadratic(np.array([-1., 0., 0., 1.]), np.array([0., -1., 1., 0.]), np.ones(4))

    def test_unmatched_motion_and_context_cleanup(self):
        wet, height, a = self.cap()
        for cells, msg in ((.95, 'subcell'), (3., 'Unmatched')):
            b = fp.shifted(wet.grid, height, 'plane', cells*wet.grid.dx[0])
            with self.assertRaisesRegex(ValueError, msg):
                wet.measure(b, a, .01)
        with self.assertRaisesRegex(ValueError, 'outside'):
            with wet.from_history(a, a, .01):
                wet.curvature(b)
        with wet.motion(np.zeros(3)):
            wet.curvature(b)
        self.assertEqual(wet.last['max_speed_m_s'], 0.)
