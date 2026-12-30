"""Conservation, independent reference, quadrature and failure tests."""
import unittest
from unittest.mock import patch

import numpy as np

from .water_crossmarch import (CAP, DX, GRIDS, SHIFTS, TIN, VOLUME, WALL, CrossMu,
                               MarchFailure, entrance, inputs, radial, sample, section, solve)
from .water_crossmu import isothermal, reference


class CrossMarchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CrossMu(section(GRIDS[0], .5, SHIFTS[1], True))
        cls.inlet = np.full(cls.model.flow.n, TIN)
        cls.x, cls.walls = inputs(4)
        cls.main = solve(cls.model, cls.x, cls.inlet, cls.walls)

    def test_uniform_isothermal_limit(self):
        t = np.full_like(self.inlet, 328.15)
        r = solve(self.model, self.x, t, self.walls*0.+t[0])
        np.testing.assert_allclose(r['outlet_K'], t, atol=1.e-10, rtol=0.)
        self.assertLess(abs(r['drop_Pa']/(DX*isothermal(.5, t[0]))-1.), .005)
        for key in ('right_Pa', 'end_gradient_Pa'):
            self.assertAlmostEqual(r[key], r['drop_Pa'], places=10)
        self.assertLess(abs(r['gain_W']), 1.e-12)

    def test_single_step_identity(self):
        a = self.model.advance(DX, self.inlet, WALL)
        b = solve(self.model, [0., DX], self.inlet, [WALL])
        np.testing.assert_array_equal(a['energy']['outlet_K'], b['outlet_K'])
        self.assertEqual(a['energy']['wall_W'], b['wall_W'])
        self.assertEqual(a['outlet']['gradient_Pa_m'], b['gradients_Pa_m'][-1])

    def test_exact_interface_in_heat_equation(self):
        original = self.model.heat.advance
        calls = []
        def capture(u, v, dx, temp, *args, **kwargs):
            out = original(u, v, dx, temp, *args, **kwargs)
            calls.append((u.copy(), v.copy(), temp.copy(), out['outlet_K'].copy()))
            return out
        with patch.object(self.model.heat, 'advance', side_effect=capture):
            r = solve(self.model, self.x[:3], self.inlet, self.walls[:2])
        first = r['slabs'][0]['iterations']-1
        np.testing.assert_array_equal(calls[first][1], calls[-1][0])
        np.testing.assert_array_equal(calls[first][3], calls[-1][2])
        self.assertLess(r['slabs'][1]['interface_W'], 1.e-12)

    def test_integrated_heat_and_mass(self):
        a = self.main
        for row in a['slabs']:
            self.assertLess(max(row['max_mass'], row['max_heat'], row['coupled_force']), 1.e-9)
            self.assertLess(abs(row['imbalance_W']), 1.e-12)
            self.assertLess(row['interface_W'], 1.e-12)
            self.assertLess(row['relative_mu'], 1.e-10)
        for k in ('inner', 'outer'):
            self.assertAlmostEqual(a['wall_W'][k], sum(t['wall_W'][k] for t in a['slabs']))
        q = self.model.flow.axial(a['outlet']['velocity_m_s'])[0]
        self.assertAlmostEqual(float(q.sum()/VOLUME), 1., places=12)
        self.assertAlmostEqual(CAP*(q @ (a['outlet_K']-TIN)), sum(a['wall_W'].values()), places=10)

    def test_nonuniform_pressure_integration(self):
        x = np.array([0., .12, .33, .61, 1.])*DX
        a = solve(self.model, x, self.inlet, self.walls)
        p = a['gradients_Pa_m']
        self.assertAlmostEqual(a['drop_Pa'], np.trapezoid(p, x), places=11)
        self.assertAlmostEqual(a['right_Pa'], sum(dx*g for dx, g in zip(np.diff(x), p[1:])))
        self.assertGreater(a['drop_Pa'], a['right_Pa'])
        self.assertGreater(a['right_Pa'], a['end_gradient_Pa'])

    def test_frozen_control(self):
        a = solve(self.model, self.x, self.inlet, self.walls, freeze_K=TIN)
        np.testing.assert_allclose(a['gradients_Pa_m'], a['gradients_Pa_m'][0], rtol=1.e-13)
        self.assertGreater(a['drop_Pa'], self.main['drop_Pa'])
        self.assertLess(a['gain_W'], self.main['gain_W'])
        self.assertTrue(all(r['iterations']==1 for r in a['slabs']))

    def test_cooling_and_nonzero_inlet_enthalpy(self):
        t = self.inlet+45.
        a = solve(self.model, self.x, t, np.tile([TIN, TIN+45.], (4, 1)))
        self.assertLess(a['gain_W'], 0.)
        self.assertGreater(a['gradients_Pa_m'][-1], a['gradients_Pa_m'][0])
        self.assertAlmostEqual(a['gain_W'], CAP*VOLUME*(a['outlet_bulk_K']-t[0]), places=10)

    def test_reference_reproduces_one_slab(self):
        for ratio in (.5, .8):
            a = radial(ratio, *inputs(1))
            b = reference(ratio, 512)
            for k in ('bulk_K', 'inner_W', 'outer_W', 'gain_W'):
                self.assertAlmostEqual(a[k], b[k], places=8)
            self.assertAlmostEqual(a['end_gradient_Pa'], DX*b['gradient_Pa_m'], places=8)

    def test_reference_axial_refinement(self):
        for ratio in (.5, .8):
            p = [radial(ratio, *inputs(k), rings=256) for k in (2, 8, 32, 128)]
            for key in ('drop_Pa','bulk_K'):
                errors = [abs(row[key]-p[-1][key]) for row in p[:-1]]
                self.assertGreater(errors[0], errors[1])
                self.assertGreater(errors[1], errors[2])
            self.assertLess(abs(p[-1]['imbalance_W']), 1.e-8)

    def test_refining_section_at_fixed_axial_spacing(self):
        for ratio in (.5, .8):
            ref = radial(ratio, *inputs(4))
            coarse, medium = [sample(CrossMu(section(n, ratio, SHIFTS[1], True)), 4)
                              for n in GRIDS[:2]]
            for key in ('drop_Pa', 'bulk_K', 'inner_W', 'gain_W'):
                self.assertLess(abs(medium[key]-ref[key]), abs(coarse[key]-ref[key]))
            self.assertLess(abs(medium['drop_Pa']/ref['drop_Pa']-1.), .015)
            self.assertLess(abs(medium['bulk_K']-ref['bulk_K']), .30)

    def test_entrance_undershoot_is_not_clipped(self):
        invalid = sample(self.model, 16)
        self.assertEqual(invalid['slab'], 1)
        self.assertIn('temperature bound', invalid['rejected'])
        self.assertGreater(invalid['diagnostics']['undershoot_K'], .02)
        self.assertLess(abs(invalid['diagnostics']['imbalance_W']), 1.e-12)
        self.assertNotIn('gain_W', invalid)

    def test_frozen_viscosity_also_has_an_entrance_limit(self):
        medium = CrossMu(section(GRIDS[1], .5, SHIFTS[1], True))
        for frozen in (True, False):
            a = entrance(self.model, frozen=frozen)
            b = entrance(medium, frozen=frozen)
            self.assertGreater(a['outside_flow_fraction'], .1)
            self.assertGreater(a['cold_deficit_W'], .001)
            self.assertLess(abs(a['imbalance_W']), 1.e-12)
            self.assertEqual(b['outside_count'], 0)

    def test_late_failure_reports_station(self):
        wall = self.walls.copy()
        wall[0] = TIN
        with self.assertRaises(MarchFailure) as ex:
            solve(self.model, self.x, self.inlet, wall, max_iter=1)
        self.assertEqual(ex.exception.slab, 2)
        self.assertEqual(ex.exception.diagnostics['iterations'], 1)
        self.assertGreater(ex.exception.diagnostics['last']['raw_step_K'], 1.)

    def test_input_contract_and_no_mutation(self):
        for edges, wall, t in [([0., 0.], [WALL], self.inlet),
                               ([0., 1., .5], self.walls[:2], self.inlet),
                               ([0., np.inf], [WALL], self.inlet),
                               (self.x, self.walls[1:], self.inlet),
                               (self.x, self.walls, self.inlet[:-1]),
                               (self.x, self.walls+200., self.inlet)]:
            with self.assertRaises(ValueError):
                solve(self.model, edges, t, wall)
        np.testing.assert_array_equal(self.inlet, TIN)
        np.testing.assert_array_equal(self.walls, inputs(4)[1])

    def test_detect_bad_interface_rate(self):
        original = self.model.heat.advance
        def bad_rate(*args, **kwargs):
            e = original(*args, **kwargs)
            e['inlet_W'] += .01
            return e
        with patch.object(self.model.heat, 'advance', side_effect=bad_rate):
            with self.assertRaisesRegex(MarchFailure, 'Handoff'):
                solve(self.model, self.x, self.inlet, self.walls)


if __name__ == '__main__':
    unittest.main()
