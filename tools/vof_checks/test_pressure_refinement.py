"""Independent discrete pressure reference and strict film continuity guards."""
import os
import unittest

import numpy as np
from lica_thermal.vof_flow import ClosedTwoPhase
from . import film_thermal as ft
from .pressure_refinement import manufactured, reference


class PressureRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = ft.PLIC(os.environ.get('PLIC_BUILD', 'build/plic_002'), 2)
        cls.pr = ft.MovingMassProjection(os.environ.get('PRESSURE_BUILD', 'build/moving_mass_002'))
        cls.data = reference(cls.k, cls.pr)

    def test_known_pressure_and_loop(self):
        for row in self.data['manufactured']:
            with self.subTest(ratio=row['loop_ratio'], pressure=row['pressure_scale_Pa']):
                self.assertLess(row['pressure_error_over_span'], 2.e-11)
                self.assertLess(row['flux_error_over_predictor'], 5.e-14)
                self.assertLessEqual(row['relative'], 3.e-12)
                self.assertLess(row['local'], 1.e-12)
                if row['loop_ratio'] == 1.:
                    self.assertEqual(row['max_shift'], 0)
                else:
                    self.assertGreater(row['max_shift'], 0)

    def test_tiny_pressure_preserves_a_weak_loop(self):
        # Scale all physical data by 2**-60. Only the absolute scale changes.
        for a, b in zip(self.data['manufactured'][:3], self.data['manufactured'][3:]):
            np.testing.assert_allclose(a['peak_m3_s'], b['peak_m3_s']*2.**60, rtol=1.e-11, atol=0.)
        with self.assertRaisesRegex(RuntimeError, 'local continuity'):
            manufactured(self.k, self.pr, 2.**-18, False, 2.**-60)

    def test_zero_predictor_and_opt_in(self):
        g = ft.layers(self.k, 4, .25)[0]
        with self.assertRaises(ValueError):
            ClosedTwoPhase(g, None, ft.FLUID, [0]*3, scale_pressure_corrections='False')
        for kw in ({}, {'scale_pressure_corrections': True}):
            f = ClosedTwoPhase(g, None, ft.FLUID, [0]*3, **kw)
            u, p, rec = f.project(f.zeros(), f.dual(g.vol), 1.e-7)
            self.assertEqual(rec['passes'], 0)
            self.assertEqual('max_pressure_shift' in rec, bool(kw))
            self.assertFalse(np.any(p) or any(np.any(v) for v in u))

    def test_no_progress_still_rejected(self):
        class NoCorrection:
            calls = 0

            def project(self, edges, faces, dt, old, new, support, **kwargs):
                self.calls += 1
                return faces, np.zeros_like(old), dict(iterations=0, linear_residual=0.)

        native = NoCorrection()
        with self.assertRaisesRegex(RuntimeError, 'local continuity'):
            manufactured(self.k, native, 0.)
        self.assertEqual(native.calls, 3)

    def test_still_and_circulating_phase_balances(self):
        rows = [r for r in self.data['vented_probes'] if r['mode'] == 'scaled']
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row['state'], 'accepted')
            self.assertLessEqual(row['projection']['relative'], 3.e-12)
            self.assertLess(row['projection']['local'], 1.e-12)
            self.assertLess(row['transfer_kg'], 0.)
            self.assertLess(row['sensible_defect_J'], 1.e-16)
            self.assertLess(row['vapor_defect_kg'], 1.e-23)
            self.assertLess(row['volume_defect'], 1.e-10)

    def test_compare_original_and_isolated_paths(self):
        rows = self.data['vented_probes']
        for old, trial, new in zip(rows[::3], rows[1::3], rows[2::3]):
            for ref in (old, trial):
                self.assertEqual(new['solves'][0], ref['solves'][0])
                if ref['state'] == 'rejected':
                    self.assertEqual(ref['mode'], 'default')
                    self.assertFalse(ref['gas_loop'])
                    self.assertNotIn('transfer_kg', ref)
                    self.assertGreater(ref['projection']['relative'], 3.e-12)
                    self.assertLess(ref['solves'][-1]['rhs_norm_proxy'], 1.e-28)
                    self.assertEqual(ref['solves'][-1]['iterations'], 0)
                    self.assertGreater(new['solves'][-1]['iterations'], 0)
                else:
                    for key in ('transfer_kg', 'volume_defect', 'sensible_defect_J', 'vapor_defect_kg'):
                        self.assertEqual(new[key], ref[key])
                    for key in ('peak_m3_s', 'defect_m3_s', 'relative', 'local'):
                        self.assertEqual(new['projection'][key], ref['projection'][key])
