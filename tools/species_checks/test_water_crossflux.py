"""Hydraulic, scalar, symmetry and rejection checks for the optional RT0 recovery."""
import unittest

import numpy as np

from lica_thermal.water_annulus import _walls
from lica_thermal.water_crossflux import CrossFlux, solve
from .water_annulus import section, SHIFTS
from .water_crossflux import (LENGTH, WALL, OUTER, VOLUME, _apertures, compare, continuous_loss,
                              reference, walls)


class CrossFluxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = section(32.37, .5, SHIFTS[1], True)
        cls.p = CrossFlux(cls.s)
        cls.x = [0., LENGTH]
        cls.result = solve(cls.s, cls.x, WALL)
        cls.slab = cls.result['slabs'][0]
        cls.u0, cls.u1 = [v['velocity_m_s'] for v in cls.result['stations']]

    def test_analytical_isothermal_limit(self):
        a, b = .5*OUTER, OUTER
        r = np.linspace(a, b, 121)
        _, F = reference(.5, walls(.5), r)
        coeff = (b*b-a*a)/np.log(b/a)

        def primitive(x):
            return .5*b*b*x*x-.25*x**4-coeff*x*x*(.5*np.log(b/x)+.25)

        exact = (primitive(r)-primitive(a))/(primitive(b)-primitive(a))
        np.testing.assert_allclose(F, exact, atol=1.e-13, rtol=1.e-12)

    def test_reference_quadrature_and_sign(self):
        radius = np.linspace(.8*OUTER, OUTER, 128)
        _, f0 = reference(.8, WALL[0], radius)
        _, f1 = reference(.8, WALL[1], radius)
        np.testing.assert_allclose(f0, reference(.8, WALL[0], radius, 6)[1], atol=1.e-10)
        np.testing.assert_allclose((f0-f1)[[0, -1]], 0., atol=1.e-12)
        self.assertGreater((f0-f1)[1:-1].min(), 0.)
        self.assertAlmostEqual(continuous_loss(.8, 12)/continuous_loss(.8), 1., delta=1.e-6)

    def test_circular_aperture_quadrature(self):
        s = section(16.37, .8, SHIFTS[1], True)

        def integral(order):
            r, w = _apertures(s, order)
            f = [reference(.8, side, r)[1] for side in WALL]
            return VOLUME*np.sum(w*(f[0]-f[1]), axis=1)

        a, b = integral(6), integral(12)
        self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b), 2.e-6)

    def test_triangle_divergence_and_no_wall_flux(self):
        b = self.s.bore
        q0, _ = self.p.axial(self.u0)
        q1, _ = self.p.axial(self.u1)
        out = self.slab['triangle_outward_m3_s']
        self.assertLess(abs(q1-q0+out.sum(axis=1)).sum()/VOLUME, 1.e-12)
        _, _, _, edge = _walls(b, .75*OUTER, True)
        self.assertFalse(out[b.owners, (edge+2) % 3].any())
        # Each internal edge contributes opposite signed volume in both triangles.
        self.assertFalse(np.bincount(self.p.cols, out.ravel()[self.p.slots]).any())

    def test_cartesian_divergence_and_dry_faces(self):
        b = self.s.bore
        x0, x1 = self.slab['axial_m3_s']
        y, z = self.slab['transverse_m3_s']
        for axial in (x0, x1):
            self.assertAlmostEqual(axial.sum()/VOLUME, 1., delta=1.e-12)
        for j, q in enumerate((y, z), 1):
            self.assertFalse(q[b.g.faces[j][b.phase, 0] == 0.].any())
        self.assertGreater(abs(x1-x0).sum()/VOLUME, .2)
        corrected = x1-x0+np.diff(y, axis=0)+np.diff(z, axis=1)
        self.assertLess(abs(corrected).sum()/VOLUME, 1.e-12)
        self.assertLess(self.slab['defects']['local'], 1.e-10)

    def test_reverse_and_spacing(self):
        reverse = self.p.between(self.u1, self.u0, LENGTH)
        longer = self.p.between(self.u0, self.u1, 2.*LENGTH)
        q = self.slab['triangle_outward_m3_s']
        np.testing.assert_allclose(reverse['triangle_outward_m3_s'], -q, atol=1.e-21)
        np.testing.assert_allclose(longer['triangle_outward_m3_s'], q, atol=1.e-21)
        np.testing.assert_allclose(2.*longer['velocity_yz_m_s'], self.slab['velocity_yz_m_s'])

    def test_identical_and_frozen_profiles(self):
        same = self.p.between(self.u0, self.u0, LENGTH)
        self.assertFalse(same['triangle_outward_m3_s'].any())
        fixed = solve(self.s, self.x, WALL, freeze_K=323.15)
        self.assertFalse(fixed['slabs'][0]['velocity_yz_m_s'].any())

    def test_different_uniform_viscosities_rescale_pressure_only(self):
        r = solve(self.s, self.x, ((353.15, 353.15), (293.15, 293.15)))
        a, b = r['stations']
        self.assertGreater(b['gradient_Pa_m']/a['gradient_Pa_m'], 2.)
        self.assertLess(r['slabs'][0]['uncorrected_L1'], 1.e-11)

    def test_uniform_scalar(self):
        inlet = np.full_like(self.s.bore.area, .7)
        result = solve(self.s, [0., .01, LENGTH], [WALL[0], walls(.25), WALL[1]], tracer=inlet)
        np.testing.assert_allclose(result['tracer_out'][self.p.wet], .7, atol=1.e-10, rtol=0.)
        self.assertFalse(result['tracer_out'][~self.p.wet].any())

    def test_bounded_scalar_and_mass(self):
        inlet = np.random.default_rng(17).random(self.p.wet.shape)
        out = self.p.advect(self.slab, inlet)
        x0, x1 = self.slab['axial_m3_s']
        self.assertGreaterEqual(out[self.p.wet].min(), inlet[self.p.wet].min()-1.e-10)
        self.assertLessEqual(out.max(), inlet.max()+1.e-10)
        self.assertLess(abs((out*x1).sum()-(inlet*x0).sum())/VOLUME, 1.e-12)

    def test_transverse_refinement(self):
        loss = continuous_loss(.5)
        a, b = [compare(n, .5, SHIFTS[1], 2, loss) for n in (16.37, 32.37)]
        for key in ('relative_velocity_L2', 'relative_aperture_L2', 'relative_swirl_L2',
                    'scalar_rms'):
            self.assertLess(b[key], a[key])
        self.assertLess(b['relative_aperture_L2'], .01)
        self.assertLess(b['relative_velocity_L2'], .12)
        self.assertLess(b['scalar_rms'], .03)

    def test_narrow_gap_axial_refinement(self):
        loss = continuous_loss(.8)
        a, b = [compare(32.37, .8, SHIFTS[1], k, loss) for k in (1, 8)]
        self.assertLess(abs(b['relative_drop']), abs(a['relative_drop'])/10.)
        self.assertLess(abs(b['relative_drop_matched']), .001)
        self.assertLess(b['relative_aperture_L2'], .05)
        self.assertLess(b['scalar_rms'], a['scalar_rms'])

    def test_no_silent_mass_repair(self):
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            self.p.between(self.u0, self.u1*1.001, LENGTH)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            self.p.between(-self.u0, self.u1, LENGTH)
        slip = self.u0.copy()
        slip[self.s.walls['outer'][1]] = .001
        with self.assertRaisesRegex(ValueError, 'no-slip'):
            self.p.between(slip, self.u1, LENGTH)

    def test_input_guards(self):
        with self.assertRaises(ValueError):
            CrossFlux(section(16.37, .5, SHIFTS[0], False))
        for x, temp in [([0.], WALL), ([1., 0.], WALL), ([0., np.nan], WALL),
                        (self.x, WALL[0]), (self.x, WALL+100.)]:
            with self.assertRaises(ValueError):
                solve(self.s, x, temp)
        for dx in (0., -1., np.inf):
            with self.assertRaises(ValueError):
                self.p.between(self.u0, self.u1, dx)
        with self.assertRaises(ValueError):
            self.p.advect(self.slab, np.zeros(2))
