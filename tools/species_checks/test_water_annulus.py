"""Independent annulus references and consistency checks on the two cut spaces."""
import unittest

import numpy as np

from lica_thermal.water_annulus import AnnularSection, _M2
from .water_annulus import (DELTA, GRIDS, MASS, MU, OUTER, RATIOS, SHIFTS, WALLS,
                            WATER, compare, reference, section)


class Annulus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [section(GRIDS[1], .5, SHIFTS[1], order) for order in (False, True)]

    def test_quadratic_mass_and_patch(self):
        # Integrate six basis products independently on a reference triangle.
        x, w = np.polynomial.legendre.leggauss(5)
        x = (x+1.)/2.
        a, b = np.meshgrid(x, x, indexing='ij')
        bary = np.column_stack([a.ravel(), ((1.-a)*b).ravel(), ((1.-a)*(1.-b)).ravel()])
        N = np.column_stack([bary*(2.*bary-1.), 4.*bary*np.roll(bary, -1, axis=1)])
        weights = (np.outer(w, w)*(1.-a)/2.).ravel()
        np.testing.assert_allclose(N.T @ (weights[:, None]*N), _M2, atol=1.e-15)
        s = self.models[1]
        y, z = ((s.points-s.bore.g.origin)/OUTER).T
        v = y**2+2.*y*z-3.*z**2
        # For each wall segment the associated edge midpoint is among its P2 nodes.
        elem = s.tri[s.bore.owners]
        pair = s.points[elem[:, 3:]]
        at_wall = np.isin(elem[:, 3:], np.concatenate([s.walls[k][1] for k in WALLS]))
        self.assertTrue(np.all(at_wall.sum(axis=1) == 1))
        y, z = ((pair[at_wall]-s.bore.g.origin)/OUTER).T
        exact = np.column_stack([2.*y+2.*z, 2.*y-6.*z])
        np.testing.assert_allclose(s._normal(v)*OUTER, (exact*s.bore.inward).sum(axis=1),
                                   rtol=1.e-10, atol=1.e-10)

    def test_identical_geometry_and_no_slip(self):
        p1, p2 = self.models
        np.testing.assert_array_equal(p1.bore.tri, p2.tri[:, :3])
        np.testing.assert_array_equal(p1.bore.area, p2.bore.area)
        for s in self.models:
            for _, ids in s.walls.values():
                self.assertTrue(np.all(s.u[ids] == 0.))
            self.assertEqual(sum(mask.sum() for mask, _ in s.walls.values()), len(s.bore.ds))

    def test_mass_flux_every_aperture(self):
        for s in self.models:
            q, y, z = s.flux
            self.assertFalse(y.any() or z.any())
            np.testing.assert_array_equal(q[0], q[1])
            self.assertTrue(np.all(q[0][s.bore.area > 0.] > 0.))
            self.assertTrue(np.all(q[0][s.bore.area == 0.] == 0.))
            self.assertAlmostEqual(q[0].sum()*WATER['rho_kg_m3']/MASS, 1., places=12)
            self.assertAlmostEqual(s.mix.sum(), 1., places=12)

    def test_wall_force_and_pressure_work(self):
        for s in self.models:
            walls = s.solve(active='inner', wall_minus_bulk_K=DELTA)['walls']
            force = sum(w['force_N_m'] for w in walls.values())
            drive = s.momentum['gradient_Pa_m']
            self.assertAlmostEqual(force/(drive*s.bore.area.sum()), 1., places=10)
            power = MU*(s.u @ (s.K @ s.u))/WATER['k_W_mK']
            self.assertAlmostEqual(power*WATER['rho_kg_m3']/(drive*MASS), 1., places=10)

    def test_heating_cooling_and_insulated_wall(self):
        for s in self.models:
            for name, insulated in (WALLS, WALLS[::-1]):
                heat, cool = [s.solve(active=name, wall_minus_bulk_K=t) for t in (DELTA, -DELTA)]
                self.assertAlmostEqual(heat['duty_W_m'], -cool['duty_W_m'], places=11)
                self.assertAlmostEqual(heat['Nu'], cool['Nu'], places=11)
                for r, t in ((heat, DELTA), (cool, -DELTA)):
                    q = MASS*WATER['cp_J_kgK']*r['slope_K_m']
                    self.assertAlmostEqual(r['walls'][name]['heat_W_m']/q, 1., places=10)
                    self.assertLess(abs(r['walls'][insulated]['heat_W_m']/q), 1.e-10)
                    self.assertAlmostEqual(r['walls'][name]['mean_flux_W_m2']/t,
                                           r['h_W_m2K'], places=7)
                    self.assertAlmostEqual(s.mix @ r['wall_minus_local_K'], t, places=11)

    def test_rate_scaling(self):
        a = self.models[1]
        b = section(GRIDS[1], .5, SHIFTS[1], True, mass=1.6*MASS)
        self.assertAlmostEqual(b.momentum['gradient_Pa_m']/a.momentum['gradient_Pa_m'],
                               1.6, places=10)
        r, t = [s.solve(active='inner', wall_minus_bulk_K=DELTA) for s in (a, b)]
        self.assertAlmostEqual(r['Nu'], t['Nu'], places=10)
        self.assertAlmostEqual(r['slope_K_m']/t['slope_K_m'], 1.6, places=10)

    def test_independent_analytic_flow_and_quadrature(self):
        for ratio in RATIOS:
            a, b = ratio*OUTER, OUTER
            r = reference(ratio)
            G = r['gradient_Pa_m']
            x, w = np.polynomial.legendre.leggauss(48)
            radius = a+.5*(b-a)*(1.+x)
            profile = b*b-radius**2-(b*b-a*a)*np.log(b/radius)/np.log(b/a)
            volume = np.pi*(b-a)*G/(4.*MU)*np.dot(w, radius*profile)
            self.assertAlmostEqual(volume*WATER['rho_kg_m3']/MASS, 1., places=11)
            for name in WALLS:
                self.assertAlmostEqual(r['walls'][name]['Nu'],
                                       reference(ratio, 24)['walls'][name]['Nu'], places=10)

    def test_refinement_and_translations(self):
        for ratio in RATIOS:
            for shift in SHIFTS:
                a, b, c = [compare(n, ratio, shift, True) for n in GRIDS]
                self.assertLess(abs(c['pressure_error']), .00035)
                self.assertLess(abs(c['pressure_error']), .35*abs(b['pressure_error']))
                self.assertLess(abs(b['pressure_error']), .35*abs(a['pressure_error']))
                for name in WALLS:
                    w = c['walls'][name]
                    self.assertLess(abs(w['mean_shear_error']), .0003)
                    self.assertLess(abs(w['Nu_error']), .0003)
                    self.assertLess(abs(w['duty_error']), .0005)
                    self.assertLess(w['flux_gradient_error']['rms'], .012)
                    self.assertLess(w['shear_gradient_error']['rms'], .012)

    def test_narrow_gap_and_order(self):
        for shift in SHIFTS:
            a, b = [compare(GRIDS[1], .8, shift, quad) for quad in (False, True)]
            self.assertGreater(a['pressure_error'], .10)
            self.assertLess(abs(b['pressure_error']), .0008)
            self.assertEqual(a['triangles'], b['triangles'])
            self.assertGreater(b['unknowns_including_walls'], a['unknowns_including_walls'])
            for name in WALLS:
                self.assertLess(abs(b['walls'][name]['Nu_error']), .0005)
                self.assertGreater(abs(a['walls'][name]['Nu_error']), .015)

    def test_balance_does_not_guarantee_local_accuracy(self):
        r = compare(GRIDS[0], .8, SHIFTS[1], True)
        self.assertGreater(r['pressure_error'], .03)
        self.assertLess(r['momentum_defects']['mass'], 1.e-10)
        for name in WALLS:
            self.assertGreater(r['walls'][name]['flux_gradient_error']['peak'], .3)
            self.assertLess(r['walls'][name]['thermal_defects']['heat'], 1.e-10)

    def test_underresolved_and_degenerate_geometry(self):
        with self.assertRaisesRegex(ValueError, 'diagonal'):
            section(12., .8, SHIFTS[0], True)
        with self.assertRaisesRegex(ValueError, 'cut triangle'):
            section(16.00000001, .5, SHIFTS[0], True)

    def test_temperature_overshoot_on_a_sliver(self):
        # Roundoff can also trip the force guard first on another sparse backend.
        with self.assertRaisesRegex(RuntimeError, 'overshoot|Imbalanced quadratic momentum'):
            s = section(16.00001, .5, SHIFTS[0], True)
            s.solve(active='outer', wall_minus_bulk_K=DELTA)
        clean = section(16.001, .5, SHIFTS[0], True)
        r = clean.solve(active='outer', wall_minus_bulk_K=DELTA)
        self.assertGreaterEqual(np.min(r['wall_minus_local_K']), 0.)

    def test_invalid_inputs(self):
        kwargs = dict(inner_m=.0005, outer_m=OUTER, spacing_m=.0001, mass_kg_s=MASS)
        for change in (dict(outer_m=.0005), dict(inner_m=0.), dict(spacing_m=-.1),
                       dict(shift_cells=(.6, 0.)), dict(quadratic='yes'), dict(mass_kg_s=-MASS)):
            with self.assertRaises(ValueError):
                AnnularSection(**{**kwargs, **change})
        for name, d in (('both', 2.), ('inner', 0.), ('outer', np.nan)):
            with self.assertRaises(ValueError):
                self.models[1].solve(active=name, wall_minus_bulk_K=d)
