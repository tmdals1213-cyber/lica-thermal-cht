"""Planar wet-layer geometry, flux balance and vented solution feedback."""
import unittest
import numpy as np

from lica_thermal.coating import SolutionLaw, SolutionPhaseChange, SolutionState, transport_solute
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import PLIC
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof_phase import AirWater, ThermoState
from .film_diffusion import AMPLITUDE, D, DEPTH, MEAN, RHO, slab, trial
from .film_reference import layer
from .wetting import FLUID, SIGMA


class FilmDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = PLIC('build/plic_002', 2)
        cls.pr = MovingMassProjection('build/moving_mass_002')
        cls.law = SolutionLaw(D, 0., .8, flat_film_diffusion=True)

    def advance(self, g, a, fraction, dt=.05, law=None):
        mass = g.vol*RHO*a*fraction
        flux = [np.zeros_like(ar) for ar in g.areas]
        return transport_solute(g, RHO, a, a, mass, flux, dt, law or self.law)

    def test_two_layer_resistance(self):
        g, a, _ = slab(self.k, 1, .25)
        initial = np.zeros_like(a)
        initial[:, 1:3, :] = np.array([.3, .1])[None, :, None]
        mass, w, row = self.advance(g, a, initial)
        # Independent two-compartment BE solution with centroid separation H/2.
        lower, upper = .75*DEPTH, .25*DEPTH
        difference = .2/(1 + .05*D/(.5*DEPTH)*(1/lower+1/upper))
        np.testing.assert_allclose(w[:, 1, :], .25+.25*difference, rtol=1.e-13)
        np.testing.assert_allclose(w[:, 2, :], .25-.75*difference, rtol=1.e-13)
        self.assertFalse(mass[a == 0].any())
        self.assertAlmostEqual(row['film_largest_depth_fraction'], .75)
        self.assertTrue(row['film_depth_gradient_available'])

    def test_unchanged_aligned_operator(self):
        g, a, mode = slab(self.k, 8, 0.)
        original, _, log = self.advance(g, a, MEAN+AMPLITUDE*mode, law=SolutionLaw(D, 0., .8))
        new, _, _ = self.advance(g, a, MEAN+AMPLITUDE*mode)
        np.testing.assert_allclose(original, new, rtol=1.e-13)
        self.assertNotIn('film_liquid_layers', log)

    def test_one_layer_cannot_represent_gradient(self):
        case = trial(self.k, .5, .25, 3, True)
        self.assertEqual(case['wet_layers'], 1)
        self.assertEqual(case['projected_variance_fraction'], 0.)
        self.assertIsNone(case['matched_BE_L2'])
        self.assertEqual(case['piecewise_constant_L2'], 1.)
        self.assertGreater(case['top_minus_surface'], .06)

    def test_shift_symmetry_and_refinement(self):
        a, b, c = [trial(self.k, n, shift, 24, True)
                   for n, shift in ((8, .25), (8, .75), (16, .25))]
        self.assertAlmostEqual(a['matched_BE_L2'], b['matched_BE_L2'], places=11)
        self.assertLess(a['matched_BE_L2'], .008)
        self.assertLess(c['matched_BE_L2'], .25*a['matched_BE_L2'])
        for case in (a, b, c):
            self.assertLess(case['peak_relative_mass_defect'], 1.e-10)
            self.assertGreater(case['piecewise_constant_L2'], case['transient_cell_L2'])

    def test_time_against_discrete_eigenmode(self):
        coarse, fine = [trial(self.k, 8, 0., s, True) for s in (6, 12)]
        ratio = coarse['time_only_L2']/fine['time_only_L2']
        self.assertTrue(1.9 < ratio < 2.1)

    def test_sharp_planar_restriction(self):
        with self.assertRaises(ValueError):
            SolutionLaw(D, 0., .8, flat_film_diffusion='off')
        g, a, _, _ = layer(self.k, 8)
        with self.assertRaisesRegex(ValueError, 'planar floor'):
            self.advance(g, a, MEAN)
        g, a, _ = slab(self.k, 4, .25)
        a[0, 5, 0] -= .01
        with self.assertRaisesRegex(ValueError, 'level liquid'):
            self.advance(g, a, MEAN)
        a[:, 5, :] = .25
        a[:, 4, :] = .9
        with self.assertRaisesRegex(ValueError, 'sharp liquid'):
            self.advance(g, a, MEAN)

    def test_vented_evaporation_path(self):
        g, a, mode = slab(self.k, 4, .25)
        flow = ClosedTwoPhase(g, self.pr, FLUID, [0, 0, 0], sigma=SIGMA, wetting=WettedFilm(g))
        pc = SolutionPhaseChange(flow, AirWater(298.15, .8), self.law)
        state = ThermoState(a, flow.zeros(), flow.zeros(), np.full_like(a, 298.15),
                            np.full_like(a, pc.inlet))
        s = SolutionState.from_thermal(state, flow, np.broadcast_to(MEAN+AMPLITUDE*mode, g.shape))
        b, _, log = pc.advance(s, 1.e-7, step=0)
        self.assertLess(log['transfer_kg'], 0.)
        self.assertEqual(log['film_liquid_layers'], 5)
        self.assertTrue(log['film_depth_gradient_available'])
        self.assertLess(abs(b.solute_kg.sum()/s.solute_kg.sum()-1), 1.e-10)
        self.assertLess(abs(log['energy_defect_J']), 1.e-12)
