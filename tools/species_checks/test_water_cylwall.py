"""Conservation, independent limits and rejected inputs for cylindrical CHT."""
import unittest

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from lica_thermal.water_cylwall import solve
from .water_cylwall import CASES, GRIDS, R, RATES, SHIFTS, compare, inputs, reference


class CylindricalWall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kw = inputs(GRIDS[0], SHIFTS[1])
        cls.base = solve(**cls.kw)
        cls.ref = reference(CASES['hot_inside'])
        cls.fine = solve(**inputs(GRIDS[-1], SHIFTS[1]))

    def test_log_resistance_and_both_temperatures(self):
        walls = self.fine['interfaces']
        self.assertAlmostEqual(self.fine['heat_W_m']/self.ref['heat_W_m'], 1., delta=.001)
        np.testing.assert_allclose([wall['temperature_K'] for wall in walls],
                                   self.ref['interface_K'], rtol=0., atol=.02)
        np.testing.assert_allclose([wall['flux_W_m2'] for wall in walls],
                                   self.ref['flux_W_m2'], rtol=.001)

    def test_separate_pressure_gradients_and_wall_shear(self):
        diff = compare(self.fine, self.ref)['relative_errors_except_K']
        for name in ('drop_100mm_Pa', 'shear_Pa'):
            self.assertLess(np.max(np.abs(diff[name])), .0015)

    def test_same_heat_different_flux(self):
        q = self.base['heat_W_m']
        a, b = self.base['interfaces']
        self.assertGreater(a['flux_W_m2'], b['flux_W_m2'])
        for wall in (a, b):
            self.assertAlmostEqual(wall['outward_left_W_m']/q, 1., delta=1.e-10)
            self.assertAlmostEqual(wall['outward_right_W_m']/q, -1., delta=1.e-10)
            self.assertAlmostEqual(wall['flux_W_m2']*wall['perimeter_m']/q, 1., delta=1.e-10)
        self.assertLess(max(self.base['defects'].values()), 1.e-9)

    def test_flux_jump_and_grid(self):
        coarse = compare(self.base, self.ref)
        fine = compare(self.fine, self.ref)
        for key in ('relative_rms_jump', 'relative_rms_one_sided'):
            self.assertLess(np.max(fine[key]), np.max(coarse[key]))
            self.assertLess(np.max(fine[key]), .02)
        for key in ('heat_W_m', 'interface_K', 'drop_100mm_Pa'):
            self.assertLess(np.max(np.abs(fine['relative_errors_except_K'][key])),
                            np.max(np.abs(coarse['relative_errors_except_K'][key])))

    def test_facewise_mass_no_transverse_transport(self):
        for mass, flow in zip(RATES, self.base['flows']):
            x, y, z = flow['volume_flux_m3_s']
            np.testing.assert_array_equal(x[0], x[-1])
            self.assertAlmostEqual(x[0].sum()*WATER['rho_kg_m3']/mass, 1., delta=1.e-12)
            self.assertTrue(np.all(x >= 0.) and not y.any() and not z.any())
            self.assertLess(max(flow['defects'].values()), 1.e-9)

    def test_one_mass_perturbation(self):
        other = solve(**dict(self.kw, mass_kg_s=(RATES[0], 1.5*RATES[1])))
        self.assertAlmostEqual(other['heat_W_m'], self.base['heat_W_m'], delta=1.e-9)
        for i, scale in enumerate((1., 1.5)):
            a, b = self.base['flows'][i], other['flows'][i]
            self.assertAlmostEqual(b['gradient_Pa_m']/a['gradient_Pa_m'], scale, delta=1.e-11)
            np.testing.assert_allclose(b['velocity_m_s'], scale*a['velocity_m_s'], atol=1.e-13)

    def test_reversed_heat(self):
        rev = solve(**dict(self.kw, inner_K=293.15, outer_K=353.15))
        self.assertAlmostEqual(rev['heat_W_m'], -self.base['heat_W_m'], delta=1.e-9)
        for a, b in zip(self.base['interfaces'], rev['interfaces']):
            self.assertAlmostEqual(a['temperature_K']+b['temperature_K'], 646.3)
            np.testing.assert_allclose(a['midpoint_radial_flux_W_m2'],
                                       -b['midpoint_radial_flux_W_m2'])
        e = compare(rev, reference(CASES['hot_outside']))['relative_errors_except_K']
        self.assertLess(np.max(np.abs(e['drop_100mm_Pa'])), .006)

    def test_isothermal_and_fixed_viscosity(self):
        iso = solve(**dict(self.kw, inner_K=323.15, outer_K=323.15))
        fixed = solve(**dict(self.kw, freeze_K=323.15))
        self.assertEqual(iso['heat_W_m'], 0.)
        self.assertGreater(iso['conductance_W_mK'], 0.)
        for wall in iso['interfaces']:
            self.assertEqual(wall['flux_W_m2'], 0.)
            self.assertFalse(wall['midpoint_radial_flux_W_m2'].any())
        for f, g in zip(iso['flows'], fixed['flows']):
            self.assertAlmostEqual(f['gradient_Pa_m']/g['gradient_Pa_m'], 1., delta=1.e-10)
        self.assertAlmostEqual(fixed['heat_W_m'], self.base['heat_W_m'])
        self.assertGreater(fixed['flows'][0]['gradient_Pa_m'], self.base['flows'][0]['gradient_Pa_m'])
        self.assertLess(fixed['flows'][1]['gradient_Pa_m'], self.base['flows'][1]['gradient_Pa_m'])

    def test_resistive_layer(self):
        low = solve(**dict(self.kw, solid_k_W_mK=.3))
        ref = reference(CASES['resistive'])
        self.assertLess(low['heat_W_m'], self.base['heat_W_m'])
        self.assertAlmostEqual(low['heat_W_m']/ref['heat_W_m'], 1., delta=.004)
        e = compare(low, ref)['relative_errors_except_K']
        self.assertLess(np.max(np.abs(e['drop_100mm_Pa'])), .005)

    def test_uniform_conductivity_limit(self):
        kw = WATER['k_W_mK']
        one = solve(**dict(self.kw, solid_k_W_mK=kw))
        gain = 2.*np.pi*kw/np.log(R[-1]/R[0])
        self.assertAlmostEqual(one['conductance_W_mK']/gain, 1., delta=.004)
        for r, wall in zip(R[1:3], one['interfaces']):
            T = 353.15-60.*np.log(r/R[0])/np.log(R[-1]/R[0])
            self.assertAlmostEqual(wall['temperature_K'], T, delta=.08)

    def test_half_cell_shift(self):
        result = solve(**dict(self.kw, shift_cells=SHIFTS[-1]))
        self.assertAlmostEqual(result['heat_W_m']/self.ref['heat_W_m'], 1., delta=.004)
        self.assertLess(max(result['defects'].values()), 1.e-9)

    def test_unresolved_or_nonmatching(self):
        with self.assertRaisesRegex(ValueError, 'diagonal'):
            solve(**inputs(12.))
        with self.assertRaisesRegex(ValueError, 'Nonmatching'):
            solve(**inputs(20.))

    def test_input_guards(self):
        for bad in [dict(radii_m=R[::-1]), dict(radii_m=R[:3]), dict(shift_cells=(.6, 0.)),
                    dict(mass_kg_s=(0., .0001)), dict(mass_kg_s=(np.nan, .0001)),
                    dict(spacing_m=-1.), dict(solid_k_W_mK=0.), dict(solid_k_W_mK=np.inf),
                    dict(inner_K=200.), dict(outer_K=400.), dict(freeze_K=400.)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                solve(**dict(self.kw, **bad))
