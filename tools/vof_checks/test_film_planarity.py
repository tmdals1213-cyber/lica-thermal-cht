"""Lateral symmetry, wall response and the unmodified flat-film gate."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from lica_thermal.vof_film import FilmPlanarityError, flat_layer_depths
from . import film_planarity as fp
from . import film_thermal as ft
from . import film_vapor as fv


class FilmPlanarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel = ft.PLIC(os.environ.get('PLIC_BUILD', 'build/plic_002'), 2)
        cls.projection = ft.MovingMassProjection(os.environ.get('PRESSURE_BUILD', 'build/moving_mass_002'))
        cls.data = fp.reference(cls.kernel, cls.projection)

    def test_discrete_wall_reaction_and_normal_mode(self):
        modes = {tuple(r['slip_axes']): r for r in self.data['wall_modes']}
        self.assertEqual(set(modes), set(fp.SIDES))
        for axes, row in modes.items():
            self.assertLess(row['operator_relative_error'], 1.e-12)
            if axes == fp.SYMMETRY:
                self.assertLess(row['implicit_max_error_m_s'], 1.e-11)
                self.assertLess(row['projected_peak_m_s'], 1.e-11)
                self.assertLess(row['vertical_spread_m_s'], 1.e-11)
            else:
                self.assertGreater(row['vertical_spread_m_s'], .01)
                self.assertGreater(row['projected_peak_m_s'], .001)

    def test_signed_expansion_from_continuity(self):
        rows = self.data['gas_lifts']
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertEqual(r['source_row'], 5 if r['depth_over_dy'] == 4.999 else 4)
            self.assertLess(r['vent_m_s']*r['jump_W_m2'], 0.)
            self.assertLess(r['relative_error'], 1.e-11)

    def test_rejection_diagnostics_distinguish_support_from_height(self):
        g, a, _, _ = ft.layers(self.kernel, 4, 0.)
        before = a.copy()
        flat_layer_depths(g, a)
        np.testing.assert_array_equal(a, before)
        # The tiny trace changes occupancy while the height stays level.
        a[1, 4, 1] = 1.e-16
        with self.assertRaises(FilmPlanarityError) as caught:
            flat_layer_depths(g, a)
        info = caught.exception.diagnostics
        self.assertEqual(info['support_mismatches'], 1)
        self.assertLessEqual(info['level_span_m'], info['limit_m'])
        self.assertEqual(a[1, 4, 1], 1.e-16)
        g, a, _, _ = ft.layers(self.kernel, 4, .25)
        a[1, 4, 1] -= 1.e-8
        before = a.copy()
        with self.assertRaisesRegex(FilmPlanarityError, 'level liquid surface') as caught:
            flat_layer_depths(g, a)
        info = caught.exception.diagnostics
        self.assertEqual(info['support_mismatches'], 0)
        self.assertGreater(info['level_span_m'], info['limit_m'])
        np.testing.assert_array_equal(a, before)
        with self.assertRaisesRegex(ValueError, 'lateral'):
            fv.coupled(self.kernel, self.projection, .05, 1, True, slip_axes=(1,))

    def test_wall_rejections_are_preserved(self):
        rows = self.data['boundary_controls']
        self.assertEqual(len(rows), 12)
        no_slip = [r for r in rows if not r['slip_axes']]
        self.assertEqual(len(no_slip), 3)
        for r in no_slip:
            self.assertEqual(r['state'], 'rejected')
            self.assertNotIn('mean_jump_W_m2', r)
            self.assertEqual(len(r['trace']), r['failed_step'])
            trace = r['trace']
            self.assertLess(trace[0]['solenoidal_m_s'], 1.e-12)
            self.assertGreater(trace[1]['solenoidal_m_s'], 1.e-11)
            bad = trace[-1]['rejected_geometry']
            self.assertEqual(trace[-1]['advected'], bad)
            self.assertGreater(bad['level_span_m'], bad['limit_m'])
            self.assertEqual(bad['floor_span_m'], 0.)
            self.assertEqual(bad['wet_vent_cells']+bad['support_mismatches'], 0)
            for step in trace[:-1]:
                self.assertLessEqual(step['final']['level_span_m'], bad['limit_m'])

    def test_one_lateral_pair_is_insufficient(self):
        controls = self.data['boundary_controls']
        for axes in ([0], [2]):
            one = [r for r in controls if r['slip_axes'] == axes]
            self.assertEqual(len(one), 3)
            self.assertTrue(any(r['state'] == 'rejected' for r in one))
            for r in one:
                self.assertGreater(r['trace'][1]['solenoidal_m_s'], 1.e-11)

    def test_both_lateral_pairs_and_net_vent(self):
        s = ft.AirWater(ft.RESERVOIR, .8)
        for r in self.data['boundary_controls']:
            if tuple(r['slip_axes']) != fp.SYMMETRY:
                continue
            self.assertEqual(r['state'], 'accepted')
            self.assertEqual(len(r['trace']), r['requested_steps'])
            speed = np.mean([t['vent_m_s'] for t in r['trace']])
            expected = r['mean_jump_W_m2']*(1./ft.FLUID.rho_l-1./ft.FLUID.rho_g)/s.latent
            self.assertLess(abs(speed/expected-1.), 1.e-10)
            for step in r['trace']:
                self.assertLess(step['solenoidal_m_s'], 1.e-12)
                self.assertLessEqual(step['final']['level_span_m'], step['final']['limit_m'])

    def test_matching_inputs_and_balance_limits(self):
        old = json.loads(Path('evidence/film_vapor.json').read_bytes())
        def key(r):
            return r['depth_over_dy'], r['requested_steps'], r['initial'], r['slope_scale_W_m2']
        previous = {key(r): r for r in old['coupled'] if r['centroid']}
        now = self.data['symmetric']
        self.assertEqual(len(now), 42)
        self.assertEqual({key(r) for r in now}, set(previous))
        self.assertEqual(len(self.data['evaporation']), 3)
        for r in now+self.data['evaporation']+self.data['time_refinement']:
            self.assertEqual(tuple(r['slip_axes']), fp.SYMMETRY)
            self.assertTrue(r['centroid'])
            self.assertEqual(r['state'], 'accepted')
            self.assertEqual(r['end_s'], fv.END)
            self.assertGreater(r['mean_jump_W_m2']*r['slope_scale_W_m2'], 0.)
            self.assertLess(r['sensible_defect_J'], 1.e-16)
            self.assertLess(r['latent_defect_J'], 1.e-16)
            self.assertLess(r['vapor_defect_kg'], 1.e-23)
            self.assertLess(r['liquid_defect_kg'], 1.e-23)
            self.assertLess(r['column_heat_difference_J'], 1.e-16)
            self.assertLess(r['volume_defect'], 1.e-10)
        common = [r for r in now if previous[key(r)]['state'] == 'accepted']
        self.assertEqual(len(common), 39)
        for r in common:
            self.assertLess(abs(r['mean_jump_W_m2']-previous[key(r)]['mean_jump_W_m2']), 1.e-5)

    def test_time_refinement_is_separate_from_symmetry(self):
        for depth in (4.05, 4.25):
            series = [r for r in self.data['symmetric']+self.data['time_refinement']
                      if r['initial'] == 'uniform' and r['depth_over_dy'] == depth]
            self.assertEqual([r['requested_steps'] for r in series], [1, 2, 4, 8, 16, 32])
            diff = np.diff([r['mean_jump_W_m2'] for r in series])
            self.assertTrue(np.all(diff > 0.))
            self.assertTrue(np.all(np.diff(diff) < 0.))
            self.assertGreater(diff[-1], .02)
