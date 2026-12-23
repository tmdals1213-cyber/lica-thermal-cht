"""Geometry and short feedback checks for continuously wetted columns."""
import unittest
import numpy as np

from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.vof_film import WettedFilm
from lica_thermal.vof_wetting import embedded_grid
from .film_reference import couple, layer, ripple, static


class FilmChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = PLIC('build/plic_002', 2)
        cls.pr = MovingMassProjection('build/moving_mass_002')

    def test_flat_surface_over_curved_wall(self):
        s = static(self.k, self.pr, 16)
        self.assertEqual(s['contacts'], 0)
        self.assertEqual(s['vertical_normal_error'], 0.)
        self.assertLess(s['height_error_m'], 1.e-15)
        self.assertLess(s['relative_area_error'], 1.e-8)
        self.assertEqual(s['max_alpha_change'], 0.)
        self.assertLess(s['peak_velocity_m_s'], 1.e-12)

    def test_cosine_derivatives(self):
        coarse, fine = [ripple(self.k, n) for n in (12, 24)]
        for field in ('slope_relative_l2', 'curvature_relative_l2'):
            self.assertLess(fine[field], .27*coarse[field])
        self.assertLess(fine['curvature_relative_l2'], .012)
        self.assertGreater(fine['clearance_m'], 0.)

    def test_unequal_spacing_and_aligned_front(self):
        g = GeometricVOF(self.k, (6, 5, 9), [.002, .001, .0007])
        a = np.zeros(g.shape)
        a[:, :2, :] = 1.
        wall = WettedFilm(g)
        h, _, _, _ = wall.geometry(a)
        np.testing.assert_allclose(h, .002, atol=1.e-16)
        for d, face in enumerate(wall.curvature(a)):
            self.assertEqual(face.shape, np.diff(a, axis=d).shape)
            self.assertFalse(face.any())

    def test_mixed_mask_and_face_average(self):
        g, a, _, _ = layer(self.k, 12, .00006)
        film = WettedFilm(g)
        _, x, z, c = film.geometry(a)
        d = np.full(g.shape+(3,), 7.)
        mixed = np.zeros(g.shape, dtype=bool)
        mixed[1, 2, 4] = True
        self.assertFalse(film.orient(a, d, mixed).any())
        np.testing.assert_array_equal(d[~mixed], 7.)
        np.testing.assert_allclose(d[1, 2, 4]/g.dx, [-x[1, 4], 1., -z[1, 4]])
        fx, fy, fz = film.curvature(a)
        np.testing.assert_allclose(fx[:, 2, :], .5*(c[1:]+c[:-1]))
        np.testing.assert_allclose(fy[:, 2, :], c)
        np.testing.assert_allclose(fz[:, 2, :], .5*(c[:, 1:]+c[:, :-1]))

    def test_dry_column_and_floor_crossing(self):
        g, a, _, _ = layer(self.k, 12)
        film = WettedFilm(g)
        a[0, 2, 0] = 0.
        with self.assertRaisesRegex(ValueError, 'Dry column'):
            film.curvature(a)
        a[0, 2, 0] = .0001
        with self.assertRaisesRegex(ValueError, 'intersects'):
            film.curvature(a)

    def test_reject_pocket_overflow_and_bad_fraction(self):
        g, a, _, _ = layer(self.k, 12)
        film = WettedFilm(g)
        a[0, 4, 0] = .1
        with self.assertRaisesRegex(ValueError, 'Disconnected'):
            film.curvature(a)
        a[0, -1, 0] = .3
        with self.assertRaisesRegex(ValueError, 'gas layer'):
            film.curvature(a)
        a[0, 2, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'volume fractions'):
            film.curvature(a)

    def test_reject_non_height_level_convention(self):
        i, j, _ = np.indices((8, 7, 6))
        g = embedded_grid(self.k, 2.e-3*(j-1.5-.01*i), .001)
        with self.assertRaisesRegex(ValueError, 'nodal levels'):
            WettedFilm(g)

    def test_evaporation_spin_and_marangoni(self):
        plus, minus = [couple(self.k, self.pr, w) for w in (20., -20.)]
        for case in (plus, minus):
            self.assertLess(case['transfer_to_liquid_kg'], 0.)
            self.assertLess(case['tangent_x_N'], 0.)
            self.assertGreater(case['cut_plic'], 0)
            self.assertLess(case['peak_energy_defect_J'], 1.e-10)
            self.assertLess(case['solute_error_kg'], 1.e-17)
            self.assertLess(case['relative_mass_error'], 1.e-6)
            self.assertGreater(case['incomplete_gradients'], 0)
        self.assertGreater(plus['torque_Nm'], 0.)
        self.assertAlmostEqual(plus['torque_Nm'] / minus['torque_Nm'], -1., places=6)
