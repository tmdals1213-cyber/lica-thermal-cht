"""Small regression tests, runnable via python -m unittest tools.species_checks.test_species."""
import unittest
import numpy as np

from lica_thermal.species import (FixedTransport, Wall, diffusion_links,
                                 moving_species_step)
from lica_thermal.wet_surface import saturation_pa, vapor_fraction
from .wet_annulus import wet_benchmark


def duct(n, regions=1):
    shape = (regions, n, 1, 1)
    m = np.ones(shape)/n
    c = np.zeros(shape+(3,))
    c[:, :, 0, 0, 0] = (np.arange(n)+.5)/n
    areas = [np.ones((regions, n+1, 1, 1)), np.zeros((regions, n, 2, 1)),
             np.zeros((regions, n, 1, 2))]
    q = [np.zeros_like(a) for a in areas]
    bc = np.zeros((regions, 3, 2))
    return m, c, areas, q, bc


def pulse_error(n):
    m, c, a, q, bc = duct(n)
    speed, diff, dt, width = .4, .003, .5/n, .045
    q[0].fill(speed)
    links = diffusion_links(m, c, a, diff)
    stepper = FixedTransport(m, q, a, links, dt)
    def analytic(t):
        variance = width**2+2*diff*t
        return .1*width/np.sqrt(variance)*np.exp(-(c[..., 0]-.3-speed*t)**2/(2*variance))
    y = analytic(0.)
    for _ in range(n):
        y, _, _ = stepper.step(y, bc)
    # Gaussian tails at both ends are negligible on this time interval.
    return float(np.sum(abs(y-analytic(.5)))/np.sum(analytic(.5)))


class SpeciesTests(unittest.TestCase):
    def test_reference_and_shared_background_cells(self):
        m, c, a, q, bc = duct(9, regions=2)
        q[0][0], q[0][1] = .2, -.3
        links = diffusion_links(m, c, a, .001)
        bc[0, 0, 0] = .05
        y = np.zeros_like(m)
        y[0, 3:5] = .03
        dt = .07
        fixed = FixedTransport(m, q, a, links, dt)
        for _ in range(4):
            ref, audit = moving_species_step(y, m, m, [f*dt for f in q], dt,
                                             inflow=bc, exchange=links)
            y, _, r = fixed.step(y, bc)
            np.testing.assert_allclose(y, ref, atol=1.e-15, rtol=2.e-12)
            self.assertEqual(y[1].max(), 0.)
            self.assertLess(abs(audit['defect_kg']), 1.e-14)
            self.assertLess(abs(r['defect_kg_s']).max(), 1.e-13)

    def test_reject_cross_region_diffusion(self):
        m, c, a, q, bc = duct(3, regions=2)
        with self.assertRaisesRegex(ValueError, "separating wall"):
            FixedTransport(m, q, a, ([0], [3], [1.e-4]), .1)

    def test_uncover_and_empty(self):
        m, c, a, q, bc = duct(2)
        old = np.array([1., 0.]).reshape(m.shape)
        new = old[:, ::-1].copy()
        q[0][:, 1] = 1.
        y, r = moving_species_step(np.where(old > 0, .04, np.nan), old, new, q, .2, inflow=bc)
        self.assertEqual((r['opened'], r['emptied']), (1, 1))
        self.assertTrue(np.isnan(y[0, 0, 0, 0]))
        self.assertAlmostEqual(float(y[0, 1, 0, 0]), .04)
        self.assertLess(abs(r['defect_kg']), 1.e-14)

    def test_face_reversal_preserves_exchange(self):
        m, c, a, q, bc = duct(2)
        q[0][:, 1] = .1
        y, r = moving_species_step(np.array([.02, 0]).reshape(m.shape), m, m,
                                    [(f, f) for f in q], .2, inflow=bc)
        self.assertGreater(y[0, 1, 0, 0], 0.)
        self.assertAlmostEqual(float(y.sum()), .02)
        self.assertLess(abs(r['defect_kg']), 1.e-14)

    def test_reject_gcl_closed_face_and_missing_return_bc(self):
        m, c, a, q, bc = duct(8)
        links = diffusion_links(m, c, a, .01)
        q[0][:, 2] = .01
        with self.assertRaisesRegex(ValueError, "mass balance"):
            FixedTransport(m, q, a, links, .1)
        q[0][:] = -.03
        stepper = FixedTransport(m, q, a, links, .1)
        bc[0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "inflow"):
            stepper.step(m*0, bc)
        q[1][:] = .01
        with self.assertRaisesRegex(ValueError, "closed face"):
            FixedTransport(m, q, a, links, .1)

    def test_variable_diffusivity_and_steady_nullspace(self):
        m, c, a, q, bc = duct(2)
        _, _, k = links = diffusion_links(m, c, a, np.array([.03, .06]).reshape(m.shape))
        self.assertAlmostEqual(k[0], .08)
        with self.assertRaisesRegex(ValueError, "Unanchored"):
            FixedTransport(m, q, a, links, None)

    def test_single_wet_cell(self):
        m, c, a, q, bc = duct(1)
        links = diffusion_links(m, c, a, 0.)
        fixed = FixedTransport(m, q, a, links, .5, wall=Wall([0], [.2], [.01]))
        for val in [0., .01, .02]:
            y, flux, r = fixed.step(np.full_like(m, val), bc)
            target = (val+.5*.2*.01)/(1+.5*.2)
            self.assertAlmostEqual(float(y.item()), target)
            self.assertAlmostEqual(float(flux[0]), (val-target)/.5)
            self.assertAlmostEqual(float(r['defect_kg_s'][0]), 0.)

    def test_liquid_saturation(self):
        self.assertAlmostEqual(float(saturation_pa(273.16)), 611.657, delta=.005)
        self.assertAlmostEqual(float(saturation_pa(298.15)), 3169.8, delta=.2)
        self.assertEqual(float(vapor_fraction(300., 0.)), 0.)
        with self.assertRaises(ValueError):
            vapor_fraction(373.15, 1., 50000.)
        with self.assertRaises(ValueError):
            vapor_fraction(273., 1.)

    def test_transport_refinement(self):
        e1, e2, e3 = (pulse_error(n) for n in [40, 80, 160])
        self.assertLess(e3, .7*e2)
        self.assertLess(e2, .7*e1)

    def test_wet_cylinders(self):
        r = wet_benchmark(48)
        self.assertLess(r['rate_relative_error'], .02)
        self.assertLess(r['relative_mass_imbalance'], 1.e-10)
