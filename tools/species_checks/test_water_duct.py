"""Pressure checks on small full-cell ducts, independent of the licensed build."""
import unittest

import numpy as np

from lica_thermal.water_duct import NativeDuctStage, ProjectedDuct, solve_ducts
from . import water_duct as ref
from .water_energy import constant


class DuctTests(unittest.TestCase):
    def test_sine_reference_vs_square_series(self):
        self.assertLess(abs(ref.galerk_grad(128, False)/ref.gradient()-1.), 3.e-7)
        self.assertLess(abs(ref.galerk_grad(128)/ref.galerk_grad(192)-1.), 3.e-7)

    def test_pressure_and_drag_refinement(self):
        for varying in (False, True):
            cases = [ref.duct_case(n, varying) for n in (6, 12, 24)]
            for name in ('pressure_error', 'drag_error'):
                for a, b in zip(cases, cases[1:]):
                    self.assertLess(b[name], .29*a[name])
                self.assertLess(cases[-1][name], .007)
            for r in cases:
                self.assertLess(r['transverse_over_bulk'], 1.e-9)
                self.assertLess(max(r['checks']['defects'].values()), 1.e-8)
                self.assertLess(r['checks']['max_wall_interpolation_residual_m_s'], 1.e-10)
                np.testing.assert_allclose(r['mass_per_slice_kg_s'], ref.RATE, atol=0., rtol=1.e-10)

    def test_simultaneous_pressure_and_velocity(self):
        r = ref.simultaneous()
        self.assertGreater(r['cross_flow_over_bulk'], .01)
        self.assertLess(r['pressure_error_over_drop'], 1.e-9)
        self.assertLess(r['speed_error_over_bulk'], 1.e-9)
        self.assertLess(r['mass_defect'], 1.e-11)

    def test_independent_increment_and_wall_asymmetry(self):
        d = ProjectedDuct(ref.Squares(5, 7), 1, ref.RATE)
        mu = ref.water_field(d.shape)
        a = d.solve(mu, scale=.1)
        b = d.solve(mu, scale=.4)
        np.testing.assert_allclose(d.op.pack(a[0]), d.op.pack(b[0]), atol=1.e-9*d.op.inlet_speed)
        np.testing.assert_allclose(a[2], b[2], atol=1.e-10)
        lo, hi, near, far = a[3]['wall_drag_N']
        self.assertGreater(lo, hi)
        self.assertLess(abs(near/far-1.), 1.e-9)

    def test_rate_and_viscosity_scale_pressure(self):
        g = ref.Squares(4, 5)
        a, b = (ProjectedDuct(g, 1, ref.RATE*f) for f in (1., 2.))
        mu = ref.water_field(a.shape)
        v, _, p, _ = a.solve(mu)
        w, _, q, _ = b.solve(mu*1.5)
        np.testing.assert_allclose(b.op.pack(w), 2.*a.op.pack(v), atol=1.e-12)
        np.testing.assert_allclose(q, 3.*p, atol=1.e-12)

    def test_reject_corrupt_aperture_and_bad_properties(self):
        g = ref.Squares(4, 5)
        d = ProjectedDuct(g, 1, ref.RATE)
        for mu in [np.ones((2, 3)), np.zeros(d.shape), np.full(d.shape, np.nan)]:
            with self.assertRaises(ValueError):
                d.solve(mu)
        g.faces[0][1, 1, 1, 1] = 0.
        with self.assertRaisesRegex(ValueError, 'Apertures'):
            ProjectedDuct(g, 1, ref.RATE)

    def test_reject_partial_cell_and_short_budget(self):
        cases = ref.failures()
        self.assertIn('Cartesian', cases['partial_cell'])
        self.assertIn('coupling limit', cases['outer_limit'])


class TwoDuctTests(unittest.TestCase):
    def test_cold_frame_reflection(self):
        g = ref.Squares(4, 5, twin=True)
        d = ProjectedDuct(g, 2, ref.RATE)
        cells = np.broadcast_to(np.arange(5)[:, None, None], g.shape)
        np.testing.assert_array_equal(d.local(cells)[:, 0, 0], np.arange(4, -1, -1))
        with self.assertRaises(ValueError):
            d.local(cells[0])

    def test_constant_law_one_outer_step(self):
        g = ref.Squares(4, 6, twin=True)
        T, f, r = solve_ducts(g, ref.HOT, ref.COLD, ref.RATES, law=constant())
        self.assertEqual(len(r['coupling_history']), 1)
        self.assertTrue(np.isfinite(T[g.volume > 0.]).all())
        ratio = f[0][3]['inlet_constraint_pressure_Pa']/f[1][3]['inlet_constraint_pressure_Pa']
        self.assertAlmostEqual(ratio, ref.RATES[0]/ref.RATES[1], places=8)

    def test_feedback_uses_local_water_fields_and_same_flux(self):
        g = ref.Squares(4, 7, twin=True)
        T, flows, report = solve_ducts(g, ref.HOT, ref.COLD, ref.RATES)
        history = report['coupling_history']
        self.assertTrue(report['momentum_feedback'])
        self.assertFalse(report['density_feedback'])
        self.assertLess(max(history[-1]['mu_change'], history[-1]['refreshed_momentum']), 1.e-8)
        self.assertGreater(history[-1]['drops_Pa'][0], history[0]['drops_Pa'][0])
        self.assertLess(history[-1]['drops_Pa'][1], history[0]['drops_Pa'][1])
        for h in history:
            self.assertLess(h['mass_defect'], 1.e-9)
            self.assertLess(h['thermal_residual'], 1.e-10)
            self.assertLess(max(h['heat_defect'], h['interface_defect']), 1.e-7)
        for p, (velocity, flux, pressure, audit) in enumerate(flows, 1):
            duct = ProjectedDuct(g, p, ref.RATES[p-1])
            op = duct.op
            # Recompute every pressure force using the final physical temperature.
            mu = ref.WaterLaw().properties(duct.local(T[p]))['mu_Pa_s']
            force = duct.stiffness(mu) @ op.pack(velocity)[op.free]
            dp = audit['inlet_constraint_pressure_Pa']
            force_p = op.B.T @ np.r_[pressure.ravel(order='F')[op.pressure_active], dp]
            self.assertLess(abs(force-force_p).max()/abs(force).max(), 1.e-8)
            np.testing.assert_allclose(op.F @ op.pack(velocity), op.pack(flux), atol=1.e-23)
            np.testing.assert_allclose(flux[0].sum(axis=(1, 2))*op.rho, ref.RATES[p-1],
                                       atol=0., rtol=1.e-10)


class DummyStage:
    def call(self, command, *args):
        if command != 'stage':
            return command
        return [q+.001 for q in args[2]], .0001


class NativeAdapterTests(unittest.TestCase):
    def test_ghost_impulses_and_port_area(self):
        d = ProjectedDuct(ref.Squares(4, 5), 1, ref.RATE)
        op = d.op
        stage = NativeDuctStage(DummyStage(), d, ref.MU)
        u = [np.zeros_like(q) for q in op.g.areas]
        v, dt = stage.call('stage', .001, 1, u)
        self.assertEqual(dt, .0001)
        self.assertEqual(stage.call('reset'), 'reset')
        np.testing.assert_array_equal(op.pack(v)[op.ghost_rows], 0.)
        np.testing.assert_array_equal(op.pack(u), 0.)
        self.assertEqual(v[0][0, 1, 1], .0005)
        self.assertEqual(v[0][-1, 1, 1], .0005)
        self.assertEqual(v[0][1, 1, 1], .001)

    def test_explicit_stress_difference_at_frozen_field(self):
        d = ProjectedDuct(ref.Squares(4, 5), 1, ref.RATE)
        op = d.op
        mu = np.full(d.shape, ref.MU)
        u = d.solve(mu)[0]
        raw = DummyStage()
        first, _ = NativeDuctStage(raw, d, ref.MU).call('stage', .001, 1, u)
        same, _ = NativeDuctStage(raw, d, ref.MU, mu).call('stage', .001, 1, u)
        np.testing.assert_array_equal(op.pack(first), op.pack(same))
        other, dt = NativeDuctStage(raw, d, ref.MU, 2.*mu).call('stage', .001, 1, u)
        expected = -(d.stiffness(mu) @ op.pack(u)[op.free])*dt/(op.rho*op.g.h**3)
        np.testing.assert_allclose((op.pack(other)-op.pack(first))[op.free], expected, atol=1.e-18)
