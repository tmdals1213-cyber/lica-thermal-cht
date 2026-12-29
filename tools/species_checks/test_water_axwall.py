"""Axial energy, fixed-flow and pressure-feedback regressions."""
import unittest

import numpy as np

from lica_thermal.gyroid_exchanger import WATER
from .water_axwall import (FREEZE, GRIDS, INLET, LENGTH, RATES, SHIFTS, make, reference,
                           solve, summary)


class AxialConductionWall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = make()
        cls.ref = reference()
        cls.target = cls.ref['drop_Pa']
        cls.run96 = solve(cls.s, 96)
        cls.control = solve(cls.s, 96, target=cls.target)

    def test_radial_refinement(self):
        half = reference(count=80)
        self.assertAlmostEqual(half['heat_W']/self.ref['heat_W'], 1., delta=5.e-6)
        np.testing.assert_allclose(self.ref['outlet_K'], half['outlet_K'], rtol=0., atol=.0002)
        np.testing.assert_allclose(self.ref['drop_Pa'], reference(order=64)['drop_Pa'],
                                   rtol=2.e-8)

    def test_both_enthalpies_and_interface_reactions(self):
        r = self.run96
        enthalpy = (r['bulk_K']-INLET)*r['mass_kg_s']*WATER['cp_J_kgK']
        np.testing.assert_allclose(enthalpy.sum(axis=1), 0., atol=1.e-10)
        np.testing.assert_allclose(np.diff(enthalpy, axis=0)*[-1., 1.],
                                   r['interface_W_m']*LENGTH/96, rtol=1.e-9, atol=1.e-11)
        np.testing.assert_allclose(enthalpy[-1]*[-1., 1.], r['wall_heat_W'], rtol=1.e-10)
        self.assertLess(max(r['defects'].values()), 1.e-9)
        self.assertTrue(np.all(r['interface_W_m'] > 0.))
        self.assertGreater(r['interface_W_m'][0, 0], r['interface_W_m'][-1, 0])

    def test_aperture_flux_and_velocity_weights(self):
        r = self.control
        for j, section in enumerate(self.s.streams):
            x, y, z = r['volume_flux_m3_s'][j]
            mass = r['mass_kg_s'][j]
            np.testing.assert_array_equal(x[0], x[-1])
            self.assertFalse(y.any() or z.any())
            self.assertAlmostEqual(x[0].sum()*WATER['rho_kg_m3']/mass, 1., delta=1.e-12)
            u = r['velocity_m_s'][j]
            integral = section.bore.weight @ u[section.tri[:, 3:]].mean(axis=1)
            self.assertAlmostEqual(integral*WATER['rho_kg_m3']/mass, 1., delta=1.e-12)
            for _, nodes in section.walls.values():
                self.assertFalse(u[nodes].any())
            temp = r['outlet_K'][r['outlet_ids'][j]]
            self.assertAlmostEqual(section.mix @ temp, r['bulk_K'][-1, j], delta=1.e-10)

    def test_shared_trace_and_insulated_solution(self):
        r = self.run96
        self.assertGreaterEqual(r['outlet_K'].min(), min(INLET))
        self.assertLessEqual(r['outlet_K'].max(), max(INLET))
        for j, side in enumerate(('inner', 'outer')):
            ids = r['solid_ids'][self.s.solid.walls[side][1]]
            np.testing.assert_array_equal(np.intersect1d(r['solid_ids'], r['outlet_ids'][j]),
                                          np.sort(ids))
        self.assertEqual(len(np.intersect1d(*r['outlet_ids'])), 0)

    def test_matched_march_and_axial_refinement(self):
        ref = reference(steps=96)
        self.assertAlmostEqual(self.run96['heat_W']/ref['heat_W'], 1., delta=.001)
        np.testing.assert_allclose(self.run96['drop_Pa'], ref['drop_Pa'], rtol=.005)
        coarse = solve(self.s, 24)
        self.assertLess(abs(self.run96['heat_W']-self.ref['heat_W']),
                        abs(coarse['heat_W']-self.ref['heat_W'])*.4)

    def test_transverse_refinement(self):
        ref = reference(steps=96)
        fine = solve(make(GRIDS[1]), 96)
        np.testing.assert_allclose(fine['bulk_K'][-1], ref['outlet_K'], rtol=0., atol=.015)
        for key in ('drop_Pa', 'heat_W'):
            e1 = np.max(abs(np.asarray(self.run96[key])/ref[key]-1.))
            e2 = np.max(abs(np.asarray(fine[key])/ref[key]-1.))
            self.assertLess(e2, e1*.6)

    def test_separate_bulk_viscosities(self):
        r = self.run96
        self.assertTrue(np.all(np.diff(r['mu_Pa_s'][:, 0]) > 0.))
        self.assertTrue(np.all(np.diff(r['mu_Pa_s'][:, 1]) < 0.))
        fixed = solve(self.s, 96, freeze=FREEZE)
        np.testing.assert_allclose(fixed['bulk_K'], r['bulk_K'], rtol=1.e-12)
        self.assertGreater(fixed['drop_Pa'][0], r['drop_Pa'][0])
        self.assertLess(fixed['drop_Pa'][1], r['drop_Pa'][1])

    def test_pressure_feedback(self):
        r = self.control
        np.testing.assert_allclose(r['drop_Pa'], self.target, rtol=1.e-9)
        np.testing.assert_allclose(r['mass_kg_s'], RATES, rtol=.009, atol=0.)
        self.assertAlmostEqual(r['heat_W']/self.ref['heat_W'], 1., delta=.003)
        self.assertGreater(len(r['history']), 1)
        self.assertLess(summary(r, self.ref)['worst_balance_defect'], 1.e-9)

    def test_same_pressure_frozen_control(self):
        ref = reference(target=self.target, freeze=FREEZE)
        r = solve(self.s, 96, target=self.target, freeze=FREEZE)
        self.assertEqual(len(r['history']), 1)
        np.testing.assert_allclose(r['mass_kg_s'], ref['mass_kg_s'], rtol=.005, atol=0.)
        self.assertAlmostEqual(r['heat_W']/ref['heat_W'], 1., delta=.005)
        self.assertLess(r['mass_kg_s'][0], self.control['mass_kg_s'][0])
        self.assertGreater(r['mass_kg_s'][1], self.control['mass_kg_s'][1])

    def test_reversed_and_zero_temperature_difference(self):
        rev = solve(self.s, 96, inlet=INLET[::-1])
        self.assertAlmostEqual(rev['heat_W'], -self.run96['heat_W'])
        np.testing.assert_allclose(rev['bulk_K']+self.run96['bulk_K'], sum(INLET))
        iso = solve(self.s, 24, inlet=(330., 330.))
        self.assertEqual(iso['heat_W'], 0.)
        self.assertFalse(iso['interface_W_m'].any())
        self.assertTrue((iso['outlet_K'] == 330.).all())

    def test_more_resistive_sleeve(self):
        r = solve(make(solid=.3), 96)
        ref = reference(steps=96, solid=.3)
        self.assertLess(r['heat_W'], self.run96['heat_W'])
        self.assertAlmostEqual(r['heat_W']/ref['heat_W'], 1., delta=.003)

    def test_pressure_nonconvergence(self):
        with self.assertRaisesRegex(RuntimeError, 'Pressure feedback failed'):
            solve(self.s, 48, target=self.target, limit=1)

    def test_nodal_overshoot_on_coarse_section(self):
        with self.assertRaisesRegex(RuntimeError, 'Nodal temperature outside inlet range'):
            solve(self.s, 192)
        self.assertLessEqual(solve(make(GRIDS[1]), 192)['nodal_excursion_K'], 1.e-9)

    def test_geometry_and_control_guards(self):
        for kw in (dict(n=12.), dict(n=20.), dict(shift=(.51, 0.)), dict(solid=-1.)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                make(**kw)
        case = dict(length_m=LENGTH, steps=12, inlet_K=INLET, mass_kg_s=RATES)
        for bad in [dict(mass_kg_s=None), dict(drop_Pa=self.target), dict(steps=0),
                    dict(length_m=0.), dict(freeze_K=400.), dict(inlet_K=(270., 290.)),
                    dict(mass_kg_s=(.1, 0.)), dict(inlet_K=(np.nan, 310.)),
                    dict(mass_kg_s=None, drop_Pa=(-1., 1.)), dict(max_iterations=0)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.s.solve(**dict(case, **bad))
