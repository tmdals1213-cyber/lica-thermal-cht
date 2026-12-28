"""Checks for the optional pressure-controlled counterflow reduction."""
import unittest
import numpy as np

from lica_thermal.transient_mass import TransientMassProjection
from lica_thermal.water_cht import WaterLaw
from lica_thermal.water_counterflow import pressure_pair
from .water_counterflow import CASES, D, DP, GRIDS, INLET, L, analytic, inputs, reference


class Counterflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = TransientMassProjection('build/transient_mass_001')
        cls.refs = {k: reference(k) for k in CASES}
        cls.fine = {k: pressure_pair(cls.op, cells=128, **inputs(k)) for k in CASES}

    def solve(self, case='mid', **kwargs):
        return pressure_pair(self.op, **{**inputs(case), 'cells': 32, **kwargs})

    def test_constant_properties_and_capacity_ratio_one(self):
        for equal, tol in ((True, 1.e-11), (False, 1.1e-6)):
            r = analytic(self.op, equal)
            np.testing.assert_allclose(r['flow_kg_s'], r['exact_flow_kg_s'], rtol=1.e-11, atol=0.)
            self.assertLess(abs(r['heat_error_rel']), tol)

    def test_uncoupled_and_equal_inlets(self):
        for opts in (dict(UA_W_K=0.), dict(inlet_K=(320., 320.))):
            r = self.solve(**opts)
            self.assertEqual(r['heat_W'], 0.)
            temp = opts.get('inlet_K', INLET)
            prop = WaterLaw().properties(temp)
            m = DP*np.pi*D**4*prop['rho_kg_m3']/(128.*L*prop['mu_Pa_s'])
            for i, s in enumerate(('hot', 'cold')):
                self.assertAlmostEqual(r[s]['flow_kg_s']/m[i], 1., places=11)
                np.testing.assert_allclose(r[s]['temperature_K'], temp[i])

    def test_pressure_mass_and_volume_on_each_side(self):
        for k, r in self.fine.items():
            for i, side in enumerate(('hot', 'cold')):
                s = r[side]
                self.assertLess(abs(s['inlet_Pa']/DP[i]-1.), 1.e-10)
                self.assertLess(abs((s['friction_Pa']+s['acceleration_Pa'])/DP[i]-1.), 1.e-9)
                self.assertLess(s['momentum_residual'], 1.e-9)
                np.testing.assert_allclose(s['mass_kg_s'], s['flow_kg_s'], rtol=1.e-10, atol=0.)
                rho = CASES[k][1] or WaterLaw().properties(s['temperature_K'])['rho_kg_m3']
                np.testing.assert_allclose(rho*s['volume_m3_s'], s['mass_kg_s'],
                                           rtol=1.e-12, atol=0.)
                if CASES[k][1]:
                    self.assertEqual(s['acceleration_Pa'], 0.)
                else:
                    self.assertGreater((2*i-1)*s['acceleration_Pa'], 0.)

    def test_shared_heat_at_every_cell(self):
        law = WaterLaw()
        for k, r in self.fine.items():
            h, c = r['hot'], r['cold']
            th, tc = h['temperature_K'], c['temperature_K']
            gap = th-tc[::-1]
            # Opposite-end outlet crossover is consistent with positive local transfer.
            self.assertGreater(tc[-1], th[-1])
            self.assertGreater(min(gap), 0.)
            q = CASES[k][0]*(gap[1:]+gap[:-1])/(2.*(len(gap)-1))
            loss = -np.diff(h['mass_kg_s']*law.enthalpy(th, INLET[0]))
            gain = np.diff(c['mass_kg_s']*law.enthalpy(tc, INLET[1]))[::-1]
            for flux in (loss, gain, r['duty_cells_W']):
                np.testing.assert_allclose(flux, q, rtol=0., atol=1.e-12)
                self.assertAlmostEqual(flux.sum(), r['heat_W'], places=11)

    def test_independent_bvp_and_grid_refinement(self):
        for case, ref in self.refs.items():
            errors = []
            for n in GRIDS:
                r = self.fine[case] if n == 128 else self.solve(case, cells=n)
                errors.append(abs(r['heat_W']/ref['heat_W']-1.))
            self.assertTrue(np.all(np.array(errors[1:]) < .3*np.array(errors[:-1])))
            self.assertLess(errors[-1], 2.e-5)
            for i, side in enumerate(('hot', 'cold')):
                self.assertLess(abs(r[side]['flow_kg_s']/ref['flow_kg_s'][i]-1.), 2.1e-5)
                self.assertLess(abs(r[side]['temperature_K'][-1]-ref['outlet_K'][i]), 1.e-4)

    def test_fixed_pressure_and_fixed_rate_trends(self):
        mid, high = self.fine['mid'], self.fine['high']
        self.assertLess(high['heat_W'], .97*mid['heat_W'])
        for side in ('hot', 'cold'):
            self.assertLess(high[side]['flow_kg_s'], mid[side]['flow_kg_s'])
        constrained = reference('high', prescribed=self.refs['mid']['flow_kg_s'])
        self.assertGreater(constrained['heat_W'], 1.04*mid['heat_W'])
        self.assertGreater(constrained['pressure_Pa'][0], DP[0])
        replay = self.solve('high', cells=128, pressure_drop_Pa=constrained['pressure_Pa'])
        self.assertLess(abs(replay['heat_W']/constrained['heat_W']-1.), 8.e-6)
        for i, side in enumerate(('hot', 'cold')):
            self.assertLess(abs(replay[side]['flow_kg_s']/constrained['flow_kg_s'][i]-1.), 8.e-6)

    def test_viscosity_feedback_at_fixed_density(self):
        mid, high = self.fine['mid_fixed'], self.fine['high_fixed']
        self.assertLess(high['heat_W'], .97*mid['heat_W'])
        self.assertGreater(mid['hot']['flow_kg_s'], self.fine['mid']['hot']['flow_kg_s'])
        a, b = [reference(k, freeze_mu=True) for k in ('mid_fixed', 'high_fixed')]
        np.testing.assert_allclose(a['flow_kg_s'], b['flow_kg_s'], rtol=1.e-10, atol=0.)
        self.assertGreater(b['heat_W'], a['heat_W'])

    def test_pseudo_step_invariance(self):
        a, b = [self.solve('high', pseudo_s=dt) for dt in (.0002, .004)]
        self.assertAlmostEqual(a['heat_W'], b['heat_W'], places=11)
        for s in ('hot', 'cold'):
            np.testing.assert_allclose(a[s]['pressure_Pa'], b[s]['pressure_Pa'],
                                       rtol=1.e-9, atol=1.e-10)

    def test_coarse_reversal_and_table_exit(self):
        with self.assertRaisesRegex(RuntimeError, 'temperature reversal'):
            self.solve('high', cells=4)
        with self.assertRaisesRegex(ValueError, 'outside liquid table'):
            self.solve('high', cells=2)

    def test_stale_heat_and_pressure_iterations(self):
        with self.assertRaisesRegex(RuntimeError, 'Heat exchange residual'):
            self.solve('high', max_thermal=1)
        with self.assertRaisesRegex(RuntimeError, 'evaluation limit'):
            self.solve('high', max_evaluations=1)

    def test_corrupt_cold_projection(self):
        op = self.op

        class Corrupt:
            def __init__(self, bias):
                self.calls = 0
                self.bias = bias

            def project(self, *args, **kwargs):
                mass, p, info = op.project(*args, **kwargs)
                self.calls += 1
                if self.calls == 2:
                    if self.bias:
                        p[0] += .01
                    else:
                        mass[0][-1] *= 1.001
                return mass, p, info

        for bias, text in ((True, 'momentum'), (False, 'mass imbalance')):
            with self.assertRaisesRegex(RuntimeError, text):
                pressure_pair(Corrupt(bias), cells=32, **inputs('mid'))

    def test_invalid_controls(self):
        for kwargs in (dict(pressure_drop_Pa=(135., 0.)), dict(UA_W_K=-.1),
                       dict(inlet_K=(295., 355.)), dict(inlet_K=(380., 295.)),
                       dict(pressure_drop_Pa=(155.,)), dict(fixed_rho=-1.),
                       dict(cells=1), dict(pseudo_s=0.), dict(diameter_m=np.nan),
                       dict(length_m=0.), dict(max_thermal=0), dict(max_evaluations=0)):
            with self.assertRaises(ValueError):
                self.solve(**kwargs)
