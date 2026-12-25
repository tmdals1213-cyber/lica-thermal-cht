"""Analytic corner volumes, aperture complementarity and transport guards."""
import os
import unittest

import numpy as np

from . import vertex_cut as vc
from lica_thermal.vof_vertex import prepare


class VertexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = os.environ.get('PLIC_BUILD', 'build/plic_002')
        cls.kernel = vc.PLIC(build, 2)
        cls.old = vc.FixedSteps(build, 2)

    def test_original_local_and_roundoff_are_distinct(self):
        row = vc.original(self.kernel)
        self.assertLess(abs(row['local_rebuilt']-.5), 2.e-12)
        self.assertLess(row['open_fraction'], 1.e-40)
        case = vc.paired(self.kernel, None, 'roundoff')
        self.assertNotIn('stop', case)
        for report in case['reports']:
            self.assertEqual(report['snapped_nodes']+report['exact_zero_nodes'], 1)
            self.assertLess(report['max_level_change'], 1.e-17)
        for cap in case['caps']:
            self.assertLess(abs(cap['relative_volume']), 1.e-11)
            self.assertLess(abs(cap['relative_perimeter']), .03)
            self.assertLess(abs(cap['relative_mean_curvature']), .1)
            self.assertLess(cap['angle_error_deg'], 1.e-9)
            self.assertGreater(cap['contact_count'], 40)

    def test_zero_and_signed_offsets(self):
        for amount in (0., -1.e-16, 1.e-16, -1.e-14, 1.e-14, -1.e-10, 1.e-10):
            row = vc.paired(self.kernel, amount, 'roundoff')
            self.assertLess(row['volume_complement'], 1.e-12)
            self.assertLess(row['aperture_complement'], 1.e-12)
            self.assertLess(row['max_normal_component_error'], 1.e-9)
            for report in row['reports']:
                self.assertEqual(report['snapped_nodes'], int(abs(amount) == 1.e-16))
        for amount in (0., -1.e-14, 1.e-14):
            row = vc.paired(self.kernel, amount, 'local')
            self.assertNotIn('stop', row)
            self.assertEqual(row['reports'][0]['snapped_nodes'], 0)

    def test_snapping_is_local_scale_invariant_and_nonmutating(self):
        field, _, _, _ = vc.geometry()
        saved = field.copy()
        for scale in (1.e-5, 1., -1., 1.e5):
            result, _ = prepare(field*scale, 'roundoff')
            self.assertEqual(int((result == 0.).sum()), 1)
            self.assertEqual(result[3, 12, 8], 0.)
        np.testing.assert_array_equal(saved, field)
        film = np.ones((5, 5, 5))
        film[2, 2, 2] = -1.e-18
        np.testing.assert_array_equal(prepare(film, 'roundoff')[0], film)
        film[2, 2, 1] = film[2, 2, 2] = 0.
        with self.assertRaisesRegex(ValueError, 'isolated'):
            prepare(film, 'roundoff')

    def test_default_and_alignment_guards(self):
        field, width, _, _ = vc.geometry()
        field[3, 12, 8] = 0.
        with self.assertRaisesRegex(ValueError, 'genuinely cut'):
            vc.embedded_grid(self.kernel, field, width)
        level = np.indices((4, 4, 4))[1]-1.
        for mode in ('strict', 'roundoff', 'local', 'unknown'):
            with self.assertRaises(ValueError):
                vc.embedded_grid(self.kernel, level, width, vertex_mode=mode)

    def test_analytic_corner_sweeps_and_offset_precision(self):
        for size in (1.e-4, 1.e-8, 1.e-12, 1.e-14, 1.e-16):
            row = vc.corners(self.kernel, size)
            self.assertEqual(row['cases'], 144)
            for name in ('volume', 'alpha', 'slab'):
                self.assertLess(row['peak'][name], 1.e-11)
        self.assertGreater(row['peak']['rounded_offset_rebuild'], .1)

    def test_thin_wedge_and_random_complements(self):
        for size in (1.e-8, 1.e-16, 1.e-24, 1.e-48):
            self.assertLess(vc.thin(self.kernel, size)['local_max_error'], 1.e-11)
        self.assertLess(vc.random_check(self.kernel)['max_complement_defect'], 1.e-10)

    def test_transport_preserves_local_liquid_and_swept_bounds(self):
        for size in (1.e-4, 1.e-8, 1.e-12, 1.e-14, 1.e-16):
            row = vc.circulation(self.kernel, size)
            self.assertEqual(row['cut_plic'], 4)
            self.assertAlmostEqual(row['courant'], .2)
            self.assertGreater(row['alpha_change'], .01)
            self.assertLess(row['peak_liquid_over_swept'], 1.+1.e-11)
            self.assertLess(row['local_defect_fraction'], 1.e-13)
            self.assertEqual(row['max_repair_m3'], 0.)

    def test_fixed_step_failure_is_retained(self):
        self.assertGreater(vc.control(self.old, 1.e-8)['peak_liquid_over_swept'], 1.e4)
        self.assertIn('stop', vc.control(self.old, 1.e-16))

    def test_invalid_or_unrepresentable_corner(self):
        kernel = vc.VertexPLIC(self.kernel)
        for bad in ([1., -1.], [1.e-170]+[-1.]*7, [float('nan')]+[-1.]*7):
            with self.assertRaises(ValueError):
                kernel.sweep([[1., 0., 0.]], [bad], [.5], [[.1, .1]], 0)
        with self.assertRaises(ValueError):
            kernel.sweep([[0., 0., 0.]], [[1.e-8]+[-1.]*7], [.5], [[.1, .1]], 0)
