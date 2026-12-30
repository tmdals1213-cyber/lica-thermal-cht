"""Entrance bounds, face conservation, independent checks and guards."""
import unittest
from unittest.mock import patch

import numpy as np

from lica_thermal.water_crossbound import BoundedHeat
from lica_thermal.water_crossmarch import MarchFailure, solve
from lica_thermal.water_crossmu import CrossMu
from .water_crossbound import (BoundedMu, CAP, FIRST, GRIDS, SHIFTS, TIN, VOLUME, WALL,
                               condensed, first_case, frozen, inputs, radial, section)


class CrossBoundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = section(GRIDS[0], .8, SHIFTS[1], True)
        cls.m = BoundedMu(cls.s)
        cls.t = np.full(cls.m.flow.n, TIN)
        cls.q, cls.raw, cls.out = frozen(cls.m)
        cls.u = cls.m.profile(cls.t)['velocity_m_s']

    def test_condensed_response_separates_diffusion(self):
        unit, diag = condensed(self.m, self.q)
        self.assertGreater(diag['inlet_diagonal_min'], 0.)
        self.assertGreater(diag['positive_offdiagonal_rows'], 0)
        self.assertLess(diag['min_inner_unit'], -.01)
        self.assertLess(diag['partition_error'], 1.e-11)
        np.testing.assert_allclose(TIN+50.*unit[:, 0], self.raw['outlet_K'], rtol=0., atol=1.e-10)
        np.testing.assert_array_equal(self.raw['transverse_mass_kg_s'], 0.)

    def test_diagonal_limit(self):
        unit, diag = condensed(self.m, self.q, diagonal=True)
        self.assertEqual(diag['positive_offdiagonal_rows'], 0)
        self.assertGreaterEqual(diag['min_wall_rhs'], 0.)
        self.assertGreaterEqual(unit.min(), -1.e-12)
        np.testing.assert_allclose(unit.sum(axis=1), 1., atol=1.e-12, rtol=0.)

    def test_local_assembly_and_two_sided_resistance(self):
        h = self.m.heat
        mask = np.zeros(h.flow.n, bool)
        np.testing.assert_allclose((h.mixed_gram(mask)-h.base.gram).data, 0., atol=1.e-13)
        a = h.mixed_gram(~mask)
        self.assertEqual(a.count_nonzero(), a.shape[0])
        np.testing.assert_allclose(a.diagonal(), abs(h.base.transform).T @ h.resistance.ravel())
        self.assertGreater(a.diagonal().min(), 0.)
        m = h.mixed_gram(self.out['correction']['mask'])
        np.testing.assert_allclose((m-m.T).data, 0., atol=1.e-12)
        v = np.linspace(-1., 1., m.shape[0])
        self.assertGreater(v @ (m @ v), 0.)

    def test_local_retry_without_clipping(self):
        raw, out = self.raw, self.out
        self.assertLess(raw['outlet_K'].min(), TIN-.5)
        self.assertGreaterEqual(out['outlet_K'].min(), TIN-1.e-9)
        self.assertLessEqual(out['outlet_K'].max(), WALL[0]+1.e-9)
        self.assertFalse(np.array_equal(np.maximum(raw['outlet_K'], TIN), out['outlet_K']))
        trace = out['correction']
        self.assertGreater(trace['passes'][0]['outside'], 0)
        self.assertEqual(trace['passes'][-1]['outside'], 0)
        self.assertLess(trace['area_fraction'], 1.)
        self.assertGreater(trace['volume_fraction'], 0.)
        self.assertTrue(trace['mask'][raw['outlet_K'] < TIN-1.e-9].all())

    def test_shared_edges_and_balance(self):
        e, f = self.out, self.m.flow
        q = e['outward_conduction_W']
        signed = np.bincount(f.cols, q.ravel()[f.slots])
        self.assertLess(abs(signed).max(), 1.e-13)
        residual = CAP*self.q*(e['outlet_K']-TIN)+q.sum(axis=1)
        self.assertLess(abs(residual).max(), 1.e-12)
        self.assertAlmostEqual(self.q.sum()/VOLUME, 1., places=12)
        self.assertAlmostEqual(CAP*(self.q @ (e['outlet_K']-TIN)), sum(e['wall_W'].values()), places=11)
        self.assertGreater(e['wall_W']['inner'], 0.)
        self.assertLess(e['wall_W']['outer'], 0.)

    def test_cooling_and_upper_bound(self):
        t = self.t+50.
        wall = [TIN, TIN+50.]
        e = self.m.heat.advance(self.u, self.u, FIRST, t, wall, np.zeros_like(t))
        self.assertGreater(e['correction']['passes'][0]['max_K'], t[0]+.5)
        self.assertLessEqual(e['outlet_K'].max(), t[0]+1.e-9)
        np.testing.assert_allclose(e['outlet_K']+self.out['outlet_K'], 2*TIN+50., atol=1.e-10, rtol=0.)
        self.assertAlmostEqual(e['wall_W']['inner'], -self.out['wall_W']['inner'], places=11)

    def test_reference_temperature_invariance(self):
        a = self.m.heat.advance(self.u, self.u, FIRST, self.t, WALL, np.zeros_like(self.t),
                                reference_K=344.)
        np.testing.assert_array_equal(a['correction']['mask'], self.out['correction']['mask'])
        np.testing.assert_allclose(a['outlet_K'], self.out['outlet_K'], atol=1.e-9, rtol=0.)

    def test_clean_step_is_identical(self):
        _, raw, safe = frozen(self.m, dx=FIRST*8)
        self.assertFalse(safe['correction']['mask'].any())
        self.assertEqual(raw['wall_W'], safe['wall_W'])
        np.testing.assert_array_equal(raw['outlet_K'], safe['outlet_K'])
        np.testing.assert_array_equal(raw['outward_conduction_W'], safe['outward_conduction_W'])

    def test_no_mutation(self):
        gram = self.m.heat.base.gram.copy()
        a = self.m.heat.advance(self.u, self.u, FIRST, self.t, WALL, np.zeros_like(self.t))
        a['correction']['mask'][:] = False
        self.assertEqual((gram-self.m.heat.base.gram).nnz, 0)
        _, raw, safe = frozen(self.m)
        np.testing.assert_array_equal(self.raw['outlet_K'], raw['outlet_K'])
        np.testing.assert_array_equal(self.out['correction']['mask'], safe['correction']['mask'])

    def test_coupled_redistribution(self):
        s = self.m.advance(FIRST, self.t, WALL)
        e = s['energy']
        self.assertTrue(e['correction']['mask'].any())
        self.assertGreater(abs(e['transverse_mass_kg_s']).sum(), 1.e-7)
        self.assertLess(max(e['energy_checks'].values()), 1.e-9)
        self.assertLess(max(e['mass_checks'].values()), 1.e-9)
        self.assertLess(s['history'][-1]['coupled_force'], 1.e-9)
        check = self.m.profile(e['outlet_K'])
        self.assertAlmostEqual(check['gradient_Pa_m']/s['outlet']['gradient_Pa_m'], 1., places=9)

    def test_march_previous_rejection_and_pressure(self):
        x, w = inputs(16)
        with self.assertRaisesRegex(MarchFailure, 'temperature bound'):
            solve(CrossMu(self.s), x, self.t, w)
        a = solve(self.m, x, self.t, w)
        ref = radial(.8, x, w)
        self.assertLess(abs(a['drop_Pa']/ref['drop_Pa']-1.), .08)
        self.assertLess(abs(a['gain_W']-ref['gain_W']), .5)
        self.assertLess(abs(a['imbalance_W']), 1.e-11)
        self.assertLess(max(s['interface_W'] for s in a['slabs']), 1.e-11)

    def test_refinement_both_wall_duties(self):
        ref = radial(.8, np.array([0., FIRST]), np.array([WALL]), frozen=True)
        coarse, medium = [first_case(n, .8, SHIFTS[1], ref) for n in GRIDS[:2]]
        for key in ('inner_error_W', 'outer_error_W', 'bulk_error_K'):
            self.assertLess(abs(medium['corrected'][key]), abs(coarse['corrected'][key]))
        self.assertLess(abs(medium['corrected']['inner_error_W']), .02)
        self.assertLess(abs(medium['corrected']['outer_error_W']), .0005)

    def test_full_diagonal_last_resort_does_not_mask_failure(self):
        with patch.object(type(self.m.heat.base), 'advance', return_value=self.raw):
            with self.assertRaisesRegex(RuntimeError, 'Unbounded diagonal'):
                self.m.heat.advance(self.u, self.u, FIRST, self.t, WALL, np.zeros_like(self.t))

    def test_invalid_or_unsupported(self):
        h = self.m.heat
        with self.assertRaises(ValueError):
            BoundedHeat(self.m)
        for mask in (self.t, self.t[:-1]>0.):
            with self.assertRaises(ValueError):
                h.mixed_gram(mask)
        for wall, src, scheme in [(WALL, self.t, 'backward'), (WALL, self.t*0., 'midpoint'),
                                  ([300., 400.], self.t*0., 'backward'),
                                  ([TIN], self.t*0., 'backward')]:
            with self.assertRaises(ValueError):
                h.advance(self.u, self.u, FIRST, self.t, wall, src, scheme=scheme)

    def test_existing_mass_and_iteration_guards(self):
        with self.assertRaises(ValueError):
            self.m.heat.advance(self.u, self.u*1.01, FIRST, self.t, WALL, np.zeros_like(self.t))
        with self.assertRaisesRegex(MarchFailure, 'iteration limit'):
            solve(self.m, [0., FIRST], self.t, [WALL], max_iter=1)


if __name__ == '__main__':
    unittest.main()
