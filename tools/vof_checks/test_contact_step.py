"""Small-displacement checks with independent volume and speed references."""
import unittest

import numpy as np

from . import contact_step as step


class ContactStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = step.PLIC('build/plic_002', 2)

    def test_ball_inside_one_cell_and_box_truncation(self):
        grid = step.GeometricVOF(self.kernel, (8, 8, 8), 1.)
        for center, radius, portion in (([4.5]*3, .1, 1.), ([4.]*3, 2., 1.),
                                        ([0.]*3, 3., 1./8), ([0., 4., 4.], 1., .5),
                                        ([-1., 3., 4.], 1., 0.)):
            a, info = step.sphere_fraction(grid, center, radius)
            expected = portion*(4.*np.pi/3.)*radius**3
            self.assertAlmostEqual(info['liquid_m3'], expected, places=12)
            self.assertTrue(np.all((0. <= a) & (a <= 1.)))
        full, _ = step.sphere_fraction(grid, [4.]*3, 30.)
        np.testing.assert_array_equal(full, 1.)

    def test_rotated_wall_and_complement(self):
        cases = step.oblique(self.kernel, .012741)
        self.assertEqual(len(cases), 5)
        for row in cases:
            self.assertNotIn('stopped', row)
            self.assertLess(row['relative_error'], 1.e-11)
            self.assertLess(row['complement_peak_cell_fraction'], 1.e-11)

    def test_near_vertex_rejection_is_visible(self):
        # A compiler may resolve a marginal node differently. Never count
        # a rejected grid as a solved cap or discard the input from the log.
        cases = step.oblique(self.kernel)
        self.assertEqual(len(cases), 5)
        for row in cases:
            if 'stopped' in row:
                self.assertEqual(row['theta_deg'], 90.)
                self.assertIn('PLIC geometric inversion', row['reason'])
                self.assertNotIn('measured_m3', row)
                self.assertLess(row['min_abs_level_m'], 1.e-16)
            else:
                self.assertLess(row['relative_error'], 1.e-11)

    def test_partial_cell_screen_and_bounds(self):
        for row in step.sliver_check(self.kernel):
            self.assertEqual(row['raw_failures'], row['resolved_pure'])
            self.assertGreater(row['guarded']['certified_pure_cuts'], 0)
            self.assertLess(row['guarded']['max_fraction_repair'], 1.e-9)
        g, _ = step.row_scan(self.kernel, .05)
        a, _ = step.sphere_fraction(g, step.ball_center('sphere', 0.), step.R)
        np.testing.assert_array_equal(a[~g.active], 0.)
        self.assertTrue(np.all(np.isfinite(a) & (a >= 0.) & (a <= 1.)))

    def test_disk_slices_and_speed_constraint(self):
        g, _ = step.support(self.kernel, 32, 'plane')
        row = step.motion_check(step.model(g), 'plane', .005, legacy=True)
        self.assertLess(row['max_slice_diff'], 1.e-10)
        self.assertLess(row['volume_relative'], 1.e-12)
        self.assertGreater(row['column32_mae_over_U'], .2)
        self.assertGreater(row['column32_limited_angles'], 0)
        self.assertEqual(row['boundary_limited_angles'], 0)
        self.assertLess(row['mae_over_U'], .01)
        self.assertLess(row['peak_over_U'], .02)

    def test_spherical_support_volume_against_lens(self):
        rows = step.curved_volume(self.kernel)
        self.assertEqual([row['n'] for row in rows], [24, 32, 48])
        self.assertTrue(all(0. < r['signed_relative'] < .002 for r in rows))
        self.assertLess(rows[-1]['signed_relative'], .4*rows[0]['signed_relative'])

    def test_residual_grid_position_bias(self):
        rows = []
        for offset in (0., -.05, .05):
            g, height = step.row_scan(self.kernel, offset)
            row = step.motion_check(step.model(g), 'sphere', .1, height=height)
            rows.append(row)
        centered = rows[0]
        self.assertGreater(centered['new_cells'], 20)
        self.assertGreater(centered['new_mae_over_U'], .1)
        self.assertGreater(centered['new_mae_over_U'], 3.*centered['retained_mae_over_U'])
        self.assertLess(centered['mae_over_U'], .1)
        self.assertTrue(all(r['mae_over_U'] < .02 for r in rows[1:]))

    def test_geometric_advection_reversal_and_finite_window_lag(self):
        result = step.reversal(self.kernel)
        rows = result['rows']
        instantaneous = [row for row in rows if row['window'] == 1]
        self.assertEqual(len(instantaneous), 24)
        self.assertTrue(all(row['mae_over_U'] < .01 for row in instantaneous))
        self.assertFalse(any(row['reversed'] or row['stalled'] for row in instantaneous))
        self.assertLess(result['max_volume_defect_m3'], 1.e-17)
        for span in (4, 8):
            first = next(row for row in rows if row['window'] == span and row['step'] == 13)
            self.assertEqual(first['reversed'], first['contacts'])

    def test_invalid_input(self):
        grid = step.GeometricVOF(self.kernel, (8, 8, 8), 1.)
        for radius in (0., -1., np.inf, np.nan, [1.]):
            with self.assertRaises(ValueError):
                step.sphere_fraction(grid, [2., 3., 4.], radius)
        for center in ([1., 1.], [np.inf, 2., 3.], [np.nan, 1., 1.]):
            with self.assertRaises(ValueError):
                step.sphere_fraction(grid, center, 1.)
