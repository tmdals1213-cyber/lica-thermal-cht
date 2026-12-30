"""Local feedback, reference and negative tests on extruded annular cuts."""
import unittest

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_crossmu import CrossMu, FeedbackFailure
from .water_crossmu import (CAP, DX, MASS, SHIFTS, TIN, VOLUME, WALL, isothermal,
                            reference, sample, section)


class CrossMuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = section(16.37, .5, SHIFTS[1], True)
        cls.h = CrossMu(cls.s)
        cls.t = np.full(cls.h.flow.n, TIN)
        cls.result = cls.h.advance(DX, cls.t, WALL)

    def test_uniform_limit_and_pressure_scale(self):
        for temp in (TIN, 338.15):
            t = np.full_like(self.t, temp)
            out = self.h.advance(DX, t, [temp]*2)
            self.assertEqual(len(out['history']), 1)
            np.testing.assert_allclose(out['energy']['outlet_K'], t, rtol=0., atol=1.e-10)
            np.testing.assert_allclose(out['outlet']['velocity_m_s'], self.s.u, atol=1.e-12)
            self.assertLess(abs(out['outlet']['gradient_Pa_m']/isothermal(.5, temp)-1.), .005)
            self.assertLess(max(map(abs, out['energy']['wall_W'].values())), 1.e-11)

    def test_measure_weighted_stiffness(self):
        h = self.h
        K = h._matrix(np.ones_like(self.t))
        error = K-self.s.K/WATER['k_W_mK']
        self.assertLess(abs(error.data).max()/abs(K.data).max(), 1.e-13)
        mu = h._viscosity(self.result['energy']['outlet_K'], None)
        u = self.result['outlet']['velocity_m_s']
        local = np.einsum('ti,tij,tj->t', u[self.s.tri], h.local, u[self.s.tri])
        self.assertAlmostEqual((mu @ local)/(u @ (h._matrix(mu) @ u)), 1., places=11)

    def test_mass_no_slip_and_drag(self):
        for key in ('inlet', 'outlet'):
            out = self.result[key]
            q = self.h.flow.axial(out['velocity_m_s'])[0]
            self.assertAlmostEqual(q.sum()*WATER['rho_kg_m3']/MASS, 1., places=12)
            for _, nodes in self.s.walls.values():
                np.testing.assert_array_equal(out['velocity_m_s'][nodes], 0.)
            self.assertAlmostEqual(sum(out['drag_fraction'].values()), 1., places=10)
            self.assertLess(max(out['defects'].values()), 1.e-9)

    def test_conservative_each_iteration(self):
        r = self.result
        for row in r['history']:
            self.assertLess(max(*row['mass'].values(), *row['heat'].values(), row['momentum']), 1.e-9)
            self.assertLess(abs(row['imbalance_W']), 1.e-11)
        e = r['energy']
        q = self.h.flow.axial(r['outlet']['velocity_m_s'])[0]
        self.assertAlmostEqual(CAP*(q @ (e['outlet_K']-TIN)), sum(e['wall_W'].values()), places=10)
        self.assertGreater(abs(e['transverse_mass_kg_s']).sum(), 1.e-6)
        self.assertGreater(e['wall_W']['inner'], 0.)
        self.assertLess(e['wall_W']['outer'], 0.)

    def test_returned_temperature_closes_momentum(self):
        state = self.result['outlet']
        check = self.h.profile(self.result['energy']['outlet_K'])
        np.testing.assert_allclose(state['mu_Pa_s'], check['mu_Pa_s'], rtol=1.e-10, atol=0.)
        self.assertAlmostEqual(check['gradient_Pa_m']/state['gradient_Pa_m'], 1., places=9)
        np.testing.assert_allclose(check['velocity_m_s'], state['velocity_m_s'], atol=1.e-11, rtol=0.)
        self.assertLess(self.result['history'][-1]['coupled_force'], 1.e-9)

    def test_freeze_keeps_velocity_and_changes_duty(self):
        a = self.h.advance(DX, self.t, WALL, freeze_K=TIN)
        self.assertEqual(len(a['history']), 1)
        np.testing.assert_array_equal(a['energy']['transverse_mass_kg_s'], 0.)
        np.testing.assert_array_equal(a['inlet']['velocity_m_s'], a['outlet']['velocity_m_s'])
        self.assertGreater(a['outlet']['gradient_Pa_m'], self.result['outlet']['gradient_Pa_m'])
        self.assertGreater(self.result['energy']['outlet_W']-a['energy']['outlet_W'], .15)

    def test_cooling_reverses_drive_change(self):
        r = self.h.advance(DX, self.t+40., [TIN, TIN+40.])
        self.assertGreater(r['outlet']['gradient_Pa_m'], r['inlet']['gradient_Pa_m'])
        self.assertLess(sum(r['energy']['wall_W'].values()), 0.)

    def test_relaxation(self):
        slow = self.h.advance(DX, self.t, WALL, relax=.5)
        self.assertGreater(len(slow['history']), len(self.result['history']))
        np.testing.assert_allclose(slow['energy']['outlet_K'], self.result['energy']['outlet_K'],
                                   rtol=0., atol=1.e-8)
        self.assertAlmostEqual(slow['outlet']['gradient_Pa_m']/self.result['outlet']['gradient_Pa_m'],
                               1., places=9)

    def test_stagnation_is_not_convergence(self):
        with self.assertRaises(FeedbackFailure) as caught:
            self.h.advance(DX, self.t, WALL, relax=1.e-14, max_iter=2)
        rows = caught.exception.history
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[-1]['raw_step_K'], 10.)
        self.assertGreater(rows[-1]['coupled_force'], .01)
        self.assertLess(max(rows[-1]['heat'].values()), 1.e-9)

    def test_radial_pressure_and_ring_refinement(self):
        for ratio in (.5, .8):
            frozen = reference(ratio, frozen=True)
            self.assertLess(abs(frozen['gradient_Pa_m']/isothermal(ratio)-1.), 1.e-10)
            a, b = reference(ratio, 512), reference(ratio, 1024)
            self.assertLess(abs(b['bulk_K']-a['bulk_K']), .001)
            self.assertLess(abs(b['gradient_Pa_m']/a['gradient_Pa_m']-1.), 1.e-5)
            self.assertLess(abs(b['imbalance_W']), 1.e-8)
            self.assertAlmostEqual(b['gain_W'], (b['bulk_K']-TIN)*CAP*VOLUME, places=10)

    def test_radial_reference_both_gaps(self):
        for ratio in (.5, .8):
            ref = reference(ratio)
            a = sample(32.37, ratio, SHIFTS[1])
            self.assertLess(abs(a['local']['gradient_Pa_m']/ref['gradient_Pa_m']-1.), .01)
            self.assertLess(abs(a['local']['bulk_K']-ref['bulk_K']), .25)
            for key in ('inner_W', 'outer_W'):
                self.assertLess(abs(a['local'][key]-ref[key]), .08)
            ctrl = reference(ratio, frozen=True)
            self.assertLess(abs(a['frozen']['gain_W']-ctrl['gain_W']), .04)

    def test_no_aliasing_with_original_fields(self):
        t, u, k = self.t.copy(), self.s.u.copy(), self.s.K.data.copy()
        self.h.advance(DX, t, WALL, relax=.75)
        np.testing.assert_array_equal(t, self.t)
        np.testing.assert_array_equal(u, self.s.u)
        np.testing.assert_array_equal(k, self.s.K.data)

    def test_invalid_inputs(self):
        for kw in (dict(relax=0.), dict(relax=1.1), dict(relax=np.nan), dict(max_iter=0),
                   dict(max_iter=2.5), dict(freeze_K=[TIN]), dict(freeze_K=500.)):
            with self.assertRaises(ValueError):
                self.h.advance(DX, self.t, WALL, **kw)
        for t in (self.t[:-1], self.t+100., self.t*np.nan):
            with self.assertRaises(ValueError):
                self.h.profile(t)
        with self.assertRaises(ValueError):
            self.h.advance(0., self.t, WALL)
        with self.assertRaises(ValueError):
            self.h.advance(DX, self.t, [250., TIN])

    def test_cut_rejections(self):
        with self.assertRaises(ValueError):
            CrossMu(section(16.37, .5, SHIFTS[1], False))
        for n, ratio in ((12., .8), (16.00000001, .5), (16.000001, .5)):
            self.assertIn('rejected', sample(n, ratio, SHIFTS[0]))


if __name__ == '__main__':
    unittest.main()
