"""Prescribed line speed, inclined cuts, PLIC sweeps and short momentum checks."""
import os
import unittest

import numpy as np

from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import PLIC
from lica_thermal.vof_dynamic import DynamicWallAngle
from lica_thermal.vof_wetting import WallAngle
from . import dynamic_wetting as dw
from .wetting import drop, support


class DynamicWetting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = PLIC(os.environ.get('PLIC_BUILD', 'build/plic_002'), 2)
        pr = MovingMassProjection(os.environ.get('PRESSURE_BUILD', 'build/moving_mass_002'))
        cls.data = dw.reference(cls.kernel, pr)

    def cap(self, kind='plane'):
        g, h = support(self.kernel, 24, kind)
        return g, drop(g, h, kind, 90.)

    def test_relative_speed_and_limits_on_inclined_cuts(self):
        rows = self.data['oblique']
        self.assertEqual(len(rows), 8)
        self.assertEqual({r['expected_deg'] for r in rows}, {45., 60., 90., 120., 135.})
        for r in rows:
            self.assertGreater(r['contacts'], 0)
            self.assertLess(r['max_error_deg'], 1.e-10)

    def test_translated_and_rotated_footprints(self):
        rows = self.data['rings']
        self.assertEqual(len(rows), 6)
        for r in rows:
            self.assertGreater(r['contacts'], 40)
            self.assertEqual(r['wrong_sign'], 0)
            self.assertLess(r['signed_distance_error_m_s'], 1.e-9)
            self.assertLess(r['constraint_error_deg'], 1.e-10)
            self.assertGreater(r['static_mean_error_deg'], 18.)
            self.assertLess(r['mean_error_deg'], .65)
            self.assertLess(r['max_error_deg'], 2.)
            self.assertLess(r['min_deg'], 65.)
            self.assertGreater(r['max_deg'], 115.)

    def test_static_limit_preserves_cut_curvature(self):
        g, a = self.cap('sphere')
        fixed = WallAngle(g, 70.).curvature(a)
        speed = np.array([.02, .01, -.01])
        moving = dw.law(g, 70.)
        with moving.motion(speed, speed):
            equal = moving.curvature(a)
        capped = DynamicWallAngle(g, 70., speed_scale=.01, min_deg=70., max_deg=70.)
        with capped.motion(speed):
            pinned = capped.curvature(a)
        self.assertGreater(capped.last['limited_count'], 0)
        for expected, x, y in zip(fixed, equal, pinned):
            np.testing.assert_array_equal(expected, x)
            np.testing.assert_array_equal(expected, y)

    def test_common_frame_shift_and_frozen_input(self):
        g, a = self.cap('sphere')
        moving = dw.law(g)
        velocity = np.broadcast_to([.01, 0., 0.], g.shape+(3,)).copy()
        with moving.motion(velocity):
            velocity.fill(0.)
            first = moving.curvature(a)
        frame = np.array([.04, -.005, .012])
        with moving.motion(frame+[.01, 0., 0.], frame):
            shifted = moving.curvature(a)
        for x, y in zip(first, shifted):
            np.testing.assert_allclose(x, y, rtol=1.e-10, atol=1.e-8)

    def test_area_weighted_flux_and_actual_plic_transfer(self):
        g, a = self.cap()
        q = [np.zeros_like(ar) for ar in g.areas]
        # Constant x velocity near the line. The return path is one row up.
        # Close both ends outside the cap to make every cell divergence-free.
        q[0][2:-2, 4, :] = .01*g.areas[0][2:-2, 4, :]
        q[0][:, 5, :] = -q[0][:, 4, :]
        q[1][:, 5, :] = -np.diff(q[0][:, 4, :], axis=0)
        moving = dw.law(g)
        dt = 1.e-4
        baseline, _, _ = g.advance(a, q, dt, wetting=WallAngle(g, 90.))
        with moving.from_flux(q):
            adv, flux, log = g.advance(a, q, dt, wetting=moving)
        with moving.motion([.01, 0., 0.]):
            direct, direct_flux, _ = g.advance(a, q, dt, wetting=moving)
        with moving.from_flux(q, [.01, 0., 0.]):
            comoving, _, _ = g.advance(a, q, dt, wetting=moving)
        self.assertGreater(log['cut_plic'], 0)
        self.assertLess(abs(log['defect_m3']), 1.e-18)
        self.assertGreater(np.max(abs(adv-baseline)), 1.e-7)
        np.testing.assert_allclose(adv, direct, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(comoving, baseline, rtol=0., atol=1.e-12)
        for x, y in zip(flux, direct_flux):
            np.testing.assert_allclose(x, y, rtol=0., atol=1.e-22)

    def test_feedback_reaches_momentum_and_conserves_liquid(self):
        self.assertEqual(len(self.data['controls']), 6)
        for case in self.data['controls']:
            self.assertTrue(case['same_first_step'])
            self.assertGreater(case['final_alpha_difference'], 1.e-7)
            self.assertGreater(case['final_velocity_difference_m_s'], 1.e-6)
            for row in case['feedback']+case['static']:
                self.assertLess(row['constraint_error_deg'], 1.e-9)
                self.assertGreater(row['contact_count'], 20)
                self.assertLess(row['relative_mass'], 1.e-10)
                self.assertLess(row['continuity'], 1.e-11)
                self.assertLess(abs(row['liquid_defect_m3']), 1.e-17)
            last = case['feedback'][-1]
            if case['equilibrium_deg'] == 70.:
                self.assertGreater(last['min_target_deg'], 70.)
            if case['equilibrium_deg'] == 110.:
                self.assertLess(last['max_target_deg'], 110.)

    def test_zero_initial_motion_can_develop_numerical_drift(self):
        for case in self.data['controls']:
            if case['equilibrium_deg'] != 90.:
                continue
            initial, last = case['feedback'][0], case['feedback'][-1]
            self.assertEqual(initial['max_target_deg'], 90.)
            drift = max(90.-last['min_target_deg'], last['max_target_deg']-90.)
            self.assertLess(drift, 1.)

    def test_motion_scope_and_invalid_data(self):
        g, a = self.cap()
        for scale, low, high in ((0., 10., 130.), (np.nan, 10., 130.),
                                 (.02, 0., 120.), (.02, 40., 80.), (.02, 60., 180.)):
            with self.assertRaises(ValueError):
                DynamicWallAngle(g, 90., speed_scale=scale, min_deg=low, max_deg=high)
        moving = dw.law(g)
        for bad in ([1., 2.], [0., 0., np.nan], np.zeros(g.shape)):
            with self.assertRaises(ValueError), moving.motion(bad):
                self.fail('Invalid line velocity accepted')
        with self.assertRaisesRegex(RuntimeError, 'already set'):
            with moving.motion([0., 0., 0.]), moving.motion([0., 0., 0.]):
                self.fail('Nested motion accepted')
        with self.assertRaisesRegex(RuntimeError, 'Supply contact motion'):
            moving.curvature(a)
        with moving.motion([0., 0., 0.]):
            moving.curvature(a)
        with self.assertRaisesRegex(RuntimeError, 'Supply contact motion'):
            moving.curvature(a)
