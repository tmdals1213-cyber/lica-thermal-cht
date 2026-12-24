"""Vapor transport near the transition from a mixed cell to a face."""
from dataclasses import replace
import os
import unittest

import numpy as np

from lica_thermal import vof_phase as vp
from lica_thermal.film_vapor import transfer_weight, vapor_paths
from . import film_thermal as ft
from .film_vapor import END, reference, slab_flux_ratio


class FilmVapor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = ft.PLIC(os.environ.get('PLIC_BUILD', 'build/plic_002'), 2)
        projection = ft.MovingMassProjection(os.environ.get('PRESSURE_BUILD', 'build/moving_mass_002'))
        cls.data = reference(cls.kernel, projection)

    def row(self, depth, steps, centroid=True, initial='uniform'):
        matches = [r for r in self.data['coupled'] if r['depth_over_dy'] == depth
                   and r['requested_steps'] == steps and r['centroid'] == centroid
                   and r['initial'] == initial]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]['state'], 'accepted')
        return matches[0]

    def test_lengths_full_area_and_blocked_liquid(self):
        g, a, _, _ = ft.layers(self.kernel, 4, .001)
        front = vp.FaceFront(g, a)
        area = np.zeros_like(a)
        area[:, 4, :] = g.dx[0]*g.dx[2]
        gap, face_gap, normal = vapor_paths(g, a, area, front)
        self.assertEqual(face_gap.size, 0)
        np.testing.assert_allclose(gap[:, 4, :]/g.dx[1], .0005, rtol=1.e-10, atol=0.)
        np.testing.assert_allclose(normal[:, 5, :]*g.dx[1]/area[:, 4, :], 2./1.001)
        self.assertFalse(normal[:, :5, :].any())
        np.testing.assert_allclose(normal[:, -1, :]*g.dx[1]/area[:, 4, :], 2.)
        area[:, 3, :] = area[:, 4, :]
        with self.assertRaisesRegex(ValueError, 'gas storage'):
            vapor_paths(g, a, area, front)

    def test_steady_diffusion_and_switching_limitation(self):
        self.assertEqual(len(self.data['steady']), 28)
        for r in self.data['steady']:
            self.assertLess(r['max_defect_kg'], 1.e-18)
            if r['centroid']:
                self.assertLess(abs(r['relative_error']), 1.e-7)
                if r['depth_over_dy'] in (4.000099, 8.000099):
                    # A gas pocket below the face receiver has no direct source.
                    self.assertGreater(r['max_gas_Y_error'], 5.e-5)
                else:
                    self.assertLess(r['max_gas_Y_error'], 1.e-12)
            elif r['depth_over_dy'] == 4.001:
                self.assertLess(r['relative_error'], -.99)

    def test_transient_reference_and_underresolution(self):
        fo = 2.5e-4
        self.assertAlmostEqual(slab_flux_ratio(fo), 2./np.sqrt(np.pi*fo), places=9)
        self.assertAlmostEqual(slab_flux_ratio(1.), 1.+1./3.-2.*np.exp(-np.pi**2)/np.pi**2)
        with self.assertRaises(ValueError):
            slab_flux_ratio(0.)
        self.assertEqual(len(self.data['transient']), 24)
        for off in (.001, .25):
            for time in (END, 1.e-5):
                rows = [r for r in self.data['transient'] if r['end_s'] == time and r['centroid']
                        and r['depth_over_dy'] in [n+off for n in (4, 16, 64)]]
                self.assertEqual(len(rows), 3)
                err = [abs(r['spatial_relative_error']) for r in rows]
                self.assertGreater(err[0], err[1])
                self.assertGreater(err[1], err[2])
                self.assertLess(err[2], .08 if time == END else .001)
                if time == END:
                    self.assertGreater(err[0], .5)
                for r in rows:
                    self.assertLess(r['max_defect_kg'], 1.e-23)
                    self.assertLess(r['implicit_time_over_steady'], r['exact_over_steady'])

    def test_same_end_time_and_switching_band(self):
        self.assertEqual(len(self.data['coupled']), 84)
        for enabled in (True, False):
            rows = [self.row(4.001, n, enabled) for n in (1, 2, 4, 8)]
            self.assertTrue(all(r['end_s'] == END for r in rows))
            self.assertAlmostEqual(rows[0]['gas_part'], .001)
            differences = abs(np.diff([r['mean_jump_W_m2'] for r in rows]))
            self.assertTrue(np.all(np.diff(differences) < 0.))
            lo = self.row(4.000099, 8, enabled)
            hi = self.row(4.000101, 8, enabled)
            self.assertEqual(lo['face_counts'], [9])
            self.assertEqual(hi['face_counts'], [0])
            change = abs(hi['mean_jump_W_m2']-lo['mean_jump_W_m2'])
            if enabled:
                self.assertGreater(change, .3)
                self.assertLess(change, .5)
            else:
                self.assertGreater(change, 9.)
        self.assertAlmostEqual(self.row(4.001, 1, False)['mean_jump_W_m2'], 1.34531, places=4)
        self.assertGreater(self.row(4.001, 8)['mean_jump_W_m2'], 11.)
        self.assertLess(self.row(4.001, 8, initial='linear')['mean_jump_W_m2'], 10.4)

    def test_local_replay_and_signed_transfer(self):
        self.assertEqual(len(self.data['controls']), 6)
        for r in self.data['coupled']+self.data['controls']:
            if r['state'] == 'rejected':
                self.assertNotIn('mean_jump_W_m2', r)
                self.assertLess(r['accepted_steps'], r['requested_steps'])
                if not r['fixed_weight_control']:
                    self.assertTrue(r['centroid'])
                    self.assertEqual(r['initial'], 'uniform')
                    self.assertIn((r['depth_over_dy'], r['requested_steps']),
                                  ((4.05, 4), (4.05, 8), (4.25, 8)))
                    self.assertIn('planar floor', r['reason'])
                continue
            self.assertEqual(r['accepted_steps'], r['requested_steps'])
            self.assertLess(r['sensible_defect_J'], 1.e-16)
            self.assertLess(r['latent_defect_J'], 1.e-16)
            self.assertLess(r['vapor_defect_kg'], 1.e-23)
            self.assertLess(r['liquid_defect_kg'], 1.e-23)
            self.assertLess(r['volume_defect'], 1.e-10)
            self.assertGreater(r['slope_scale_W_m2']*r['mean_jump_W_m2'], 0.)
            if r['centroid']:
                self.assertLess(r['column_heat_difference_J'], 1.e-16)
        self.assertGreater(self.row(4.000101, 8)['alpha_replay_defect_J'], 1.e-16)

    def test_relaxation_and_rejected_controls(self):
        r = np.array([1., -2.])
        self.assertEqual(transfer_weight(None, r), .25)
        self.assertAlmostEqual(transfer_weight((r, .25), .5*r), .5)
        for scale in (-100., .999, 1., 10.):
            w = transfer_weight((r, .25), scale*r)
            self.assertTrue(.01 <= w <= 1.)
        fixed = [r for r in self.data['controls'] if r['fixed_weight_control']]
        self.assertEqual(len(fixed), 3)
        self.assertTrue(all(r['state'] == 'rejected' for r in fixed))
        self.assertLessEqual(self.row(4.05, 2)['max_iterations'], 40)

    def test_option_requires_planar_heat_and_a_bool(self):
        s = vp.AirWater(ft.RESERVOIR, .8)
        self.assertFalse(s.flat_film_vapor)
        with self.assertRaisesRegex(ValueError, 'flat_film_jump'):
            replace(s, flat_film_vapor=True)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            replace(s, flat_film_conduction=True, flat_film_jump=True, flat_film_vapor=1)
        g, a, _, _ = ft.layers(self.kernel, 4, .25)
        a[0, 4, 0] -= .01
        with self.assertRaisesRegex(ValueError, 'planar floor'):
            vapor_paths(g, a, np.zeros_like(a), vp.FaceFront(g, a))
