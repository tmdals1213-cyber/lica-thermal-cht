"""Numerical controls for shear bias in the optional contact-speed estimator."""
import unittest

import numpy as np

from lica_thermal.vof_depth import _centroid, _intercept, _profiles
from . import wall_shear as ws


class WallShearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = ws.PLIC('build/plic_002', 2)
        cls.g, cls.height = ws.support(cls.kernel, 32, 'sphere')
        cls.b = ws.sphere_fraction(cls.g, ws.ball_center('sphere', 0.), ws.R)[0]
        cls.pinned = ws.twist(cls.g, cls.height, 0., .1, 48)

    def setUp(self):
        self.wet = ws.depth(self.g)
        self.methods = dict(paired=ws.paired(self.g), depth=self.wet)

    def test_no_shear_vertical_roots_and_volume(self):
        # At zero strain the inverse map is a rigidly rotated sphere.
        x = np.linspace(-.004, .004, 51)
        z = np.full_like(x, .002)
        distance = .1*self.g.dx[0]
        lo, hi = ws._intervals(x, z, distance, 0.)
        c = ws.ball_center('sphere', -distance)
        half = np.sqrt(ws.R**2-z**2-(x+.012-c[0])**2)
        cy = c[1]-ws.SURFACE+ws.RW
        np.testing.assert_allclose(lo, cy-half, rtol=0., atol=2.e-16)
        np.testing.assert_allclose(hi, cy+half, rtol=0., atol=2.e-16)
        raw = ws.controls(self.g, self.height, self.methods, self.b, 48)
        self.assertLess(raw['volume_l1_relative'], 3.e-5)
        self.assertLess(abs(np.sum(self.b*self.g.vol)/ws.cap_volume()-1.), .001)

    def test_plic_centroid_on_flat_cut_and_full_cells(self):
        grid, _ = ws.support(self.kernel, 24, 'plane')
        mask = np.zeros(grid.shape, dtype=bool)
        mask[4, 4:6, 7] = True
        field = np.zeros(grid.shape)
        field[mask] = [.31, .72]
        normal = np.tile([1., 0., 0.], (2, 1))
        sample = _centroid(grid, field, mask, normal)
        np.testing.assert_allclose(sample, [[.31, .675, .5], [.72, .5, .5]],
                                   atol=1.e-8, rtol=0.)

    def test_profile_intercept_and_rejections(self):
        u = np.tile(np.arange(-2., 3.), 2)
        y = np.repeat([.25, 1.25], 5)
        volume = np.linspace(.03, .2, 10)
        shift = .04+.02*u-.003*u*u+y*(.12+.01*u+.002*u*u)
        self.assertAlmostEqual(_intercept(u, y, shift, volume), .04, places=13)
        for x, d in ((u, y*0.), (abs(u), y), (u, y+1.)):
            with self.assertRaisesRegex(ValueError, 'Missing'):
                _intercept(x, d, shift, volume)
        with self.assertRaisesRegex(ValueError, 'Ill-conditioned'):
            _intercept(np.sign(u+.1), y, shift, volume)
        with self.assertRaisesRegex(ValueError, 'excessive'):
            _intercept(u, y, shift+.8, volume)

    def test_fixed_ring_under_shear(self):
        row = ws.compare(self.methods, self.pinned, self.b, 0., .1, 48)
        self.assertLess(abs(row['old_vs_current_volume_relative']), 1.e-5)
        self.assertGreater(row['paired']['mae_m_s'], .004)
        self.assertLess(row['depth']['mae_m_s'], .0001)
        self.assertLess(row['depth']['peak_m_s'], .0002)

    def test_rotation_superposed_on_shear(self):
        for direction in (1., -1.):
            travel = direction*ws.SPEED*ws.DT/self.g.dx[0]
            strain = direction*.1
            a = ws.twist(self.g, self.height, travel, strain, 32)
            row = ws.compare(self.methods, a, self.b, travel, strain, 32)
            self.assertEqual(row['depth']['wrong_sign_above_10pct'], 0)
            self.assertLess(row['depth']['mae_m_s'], .00025)
            self.assertGreater(row['paired']['mae_m_s'], .004)

    def test_inadequate_stencil_remains_a_failure(self):
        a = ws.twist(self.g, self.height, .3, .1, 48)
        row = ws.compare(self.methods, a, self.b, .3, .1, 48)
        self.assertIn('Ill-conditioned', row['depth']['stopped'])
        self.assertIn('mae_m_s', row['paired'])

    def test_zero_history_and_unsupported_inputs(self):
        line, speed = self.wet.measure(self.b, self.b, ws.DT)
        self.assertGreater(len(line.length), 0)
        np.testing.assert_array_equal(speed, 0.)
        with self.assertRaisesRegex(ValueError, 'shared interface'):
            _profiles(self.wet, self.b, np.zeros_like(self.b))
        with self.assertRaisesRegex(ValueError, 'two-row'):
            self.wet.measure(self.b, self.b, ws.DT, two_rows=True)
        with self.assertRaisesRegex(ValueError, '90 degrees'):
            other = ws.DepthFootprintAngle(self.g, 85., speed_scale=ws.SCALE,
                                           min_deg=45., max_deg=135.)
            other.measure(self.b, self.b, ws.DT)
        with self.assertRaisesRegex(ValueError, 'range'):
            ws.twist(self.g, self.height, .1, .13, 32)

    def test_planar_two_row_control(self):
        row = ws.planar(self.kernel)
        self.assertLess(row['depth']['mae_m_s'], .0003)
        self.assertLess(row['two_rows']['mae_m_s'], row['depth']['mae_m_s'])
        self.assertGreater(row['depth']['peak_m_s'], row['paired']['peak_m_s'])

    def test_pressure_and_momentum_feedback(self):
        result = ws.force_check(self.kernel)
        sample = result['depth']
        self.assertLess(sample['max_speed_transfer_error_m_s'], 1.e-13)
        self.assertLess(sample['max_angle_shift_deg'], 2.)
        self.assertLess(sample['velocity_change_m_s'], result['paired']['velocity_change_m_s'])
        self.assertLess(abs(sample['mass_relative']), 1.e-12)
        self.assertLess(sample['continuity'], 1.e-10)
        self.assertEqual(sample['alpha_change'], 0.)

    def test_history_in_plic_transport(self):
        g, height = ws.support(self.kernel, 24, 'plane')
        wet = ws.depth(g)
        a = ws.shifted(g, height, 'plane', 0., 64, shear=-.1)
        b = ws.shifted(g, height, 'plane', 0., 64)
        rate = [np.zeros_like(area) for area in g.areas]
        rate[0] = ws.SPEED*g.areas[0]
        with wet.from_history(a, b, ws.DT):
            moved, _, log = g.advance(b, rate, ws.DT, inflow=np.zeros((3, 2)), wetting=wet)
        self.assertIsNone(wet._relative)
        self.assertIsNone(wet._available)
        with wet.motion(np.zeros(3)):
            rest, _, _ = g.advance(b, rate, ws.DT, inflow=np.zeros((3, 2)), wetting=wet)
        self.assertGreater(log['cut_plic'], 0)
        self.assertLess(abs(log['defect_m3']), 1.e-16)
        self.assertGreater(abs(moved-rest).max(), 1.e-8)
