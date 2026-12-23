"""Bounded nonvolatile transport and coupled LICA regression tests."""
import unittest
import numpy as np
from lica_thermal.coating import (
    SolutionLaw, SolutionState, SolutionPhaseChange, dry_equivalent_m,
    mass_fraction, transport_solute)
from lica_thermal.vof_phase import AirWater, ThermoState, VentedPhaseChange, PhaseStepLimit
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof import GeometricVOF
from lica_thermal.vof_rotor import SpinningWall
from lica_thermal.phase_interval import advance_interval
from lica_thermal.rheology import CarreauYasuda
from .phase_exchange import duct
from .wetting import FLUID, WallAngle, PLIC, MovingMassProjection, support, SURFACE


PASSIVE = SolutionLaw(0., 0., .6)


def state(flow, pc, fill, temperature=298.15, fraction=.1):
    g = flow.grid
    a = g.active * np.clip(fill - np.indices(g.shape)[1], 0., 1.)
    s = ThermoState(a, flow.zeros(), flow.zeros(),
                    np.where(a > 0, temperature, 298.15), np.full_like(a, pc.inlet))
    return SolutionState.from_thermal(s, flow, fraction)


def spinning(kernel, projection, law, rheology=None):
    g, _ = support(kernel, 12, 'plane')
    rotor = SpinningWall(WallAngle(g, 90.), [.012, SURFACE, .012], [0, 1, 0], 20.)
    flow = ClosedTwoPhase(g, projection, FLUID, [0, 0, 0], rotor=rotor,
                          max_vof_substeps=8, rheology=rheology)
    pc = SolutionPhaseChange(flow, AirWater(298.15, .4), law)
    return pc, state(flow, pc, 4.5)


class CoatingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = PLIC('build/plic_002', 2)
        cls.pr = MovingMassProjection('build/moving_mass_002')
        cls.box = GeometricVOF(cls.k, (4, 4, 4), .001)

    def test_exact_uniform_evaporation_and_dilution(self):
        g = self.box
        a = np.full(g.shape, .5)
        m = g.vol * 1000 * a * .2
        for b in (.25, .8):
            s, w, _ = transport_solute(g, 1000, a, np.full_like(a, b), m,
                [np.zeros_like(A) for A in g.areas], .01, PASSIVE)
            np.testing.assert_allclose(w, .1 / b, rtol=1.e-14)
            np.testing.assert_allclose(s, m, rtol=1.e-14)

    def test_liquid_sweeps_transport_only_the_liquid_inventory(self):
        g = self.box
        f = ClosedTwoPhase(g, self.pr, FLUID, [0, 0, 0], max_vof_substeps=4)
        q = f.zeros()
        q[0][1, 0, 0] = q[1][1, 1, 0] = g.box
        q[0][1, 1, 0] = q[1][0, 1, 0] = -g.box
        a = (np.indices(g.shape)[0] == 0).astype(float)
        b, liquid, log = f.transport(a, q, .75, 0)
        self.assertEqual(log['vof_substeps'], 3)
        m = a * 1000 * g.vol * .14
        s, w, audit = transport_solute(g, 1000, a, b, m, liquid, .75, PASSIVE)
        np.testing.assert_allclose(w[b > 0], .14, rtol=1.e-11)
        self.assertGreater(s[1, 0, 0], 0)
        self.assertTrue(np.all(s[b == 0] == 0))
        self.assertLess(abs(audit['solute_defect_kg']), 1.e-19)

    def test_sharp_front_moves_entire_nonvolatile_inventory(self):
        g = self.box
        a = np.zeros(g.shape)
        a[:2, 0, 0] = [.25, .5]
        b = np.zeros_like(a)
        b[1, 0, 0] = .75
        m = np.zeros_like(a)
        m[:2, 0, 0] = np.array([.25*.2, .5*.05]) * 1000 * g.box
        flux = [np.zeros_like(A) for A in g.areas]
        flux[0][1, 0, 0] = .25 * g.box
        s, w, _ = transport_solute(g, 1000, a, b, m, flux, .1, PASSIVE)
        self.assertEqual(s[0, 0, 0], 0.)
        self.assertAlmostEqual(w[1, 0, 0], .1, 14)
        self.assertAlmostEqual(s[1, 0, 0] / m.sum(), 1., 14)
        # Same vanishing donor but no outgoing liquid cannot export solute.
        flux[0].fill(0.)
        with self.assertRaisesRegex(PhaseStepLimit, 'exhausted'):
            transport_solute(g, 1000, a, b, m, flux, .1, PASSIVE)

    def test_two_cell_diffusion_and_no_leak_to_gas(self):
        g = self.box
        a = np.zeros(g.shape)
        a[:2, 0, 0] = 1.
        m = np.zeros_like(a)
        m[0, 0, 0] = .2 * 1000 * g.box
        D, dt = 1.e-6, .25
        c = D * dt / g.dx[0]**2
        s, w, _ = transport_solute(g, 1000, a, a, m,
            [np.zeros_like(A) for A in g.areas], dt, SolutionLaw(D, 0., .5))
        np.testing.assert_allclose(w[:2, 0, 0],
            [.1 + .1 / (1 + 2*c), .1 - .1 / (1 + 2*c)], rtol=1.e-13)
        self.assertTrue(np.all(s[a == 0] == 0))

    def test_column_reconstruction(self):
        g = duct(self.k, 8)
        m = .15 * 1000 * g.vol
        h = dry_equivalent_m(m, g.dx, 1200.)
        self.assertEqual(h.shape, (8, 8))
        self.assertAlmostEqual(h.sum() * g.dx[0] * g.dx[2] * 1200 / m.sum(), 1., 13)
        with self.assertRaises(ValueError):
            dry_equivalent_m(m, g.dx, 0.)

    def test_bad_inputs_and_exhaustion(self):
        g = self.box
        a = np.ones(g.shape)
        m = .2 * 1000 * g.vol
        faces = [np.zeros_like(A) for A in g.areas]
        for args in ((-1., 0., .7), (1., np.nan, .7), (0., 0., 1.01)):
            with self.assertRaises(ValueError):
                SolutionLaw(*args)
        with self.assertRaises(PhaseStepLimit):
            transport_solute(g, 1000, a, a * .25, m, faces, .01, PASSIVE)
        with self.assertRaises(ValueError):
            mass_fraction(m, np.zeros_like(m))
        faces[1][:, -1] = 1.e-16
        with self.assertRaisesRegex(ValueError, 'closed face'):
            transport_solute(g, 1000, a, a, m, faces, .01, PASSIVE)

    def test_face_and_plic_evaporation_and_condensation(self):
        g = duct(self.k, 8)
        for fill in (3., 3.35):
            for T, rh, sign in ((298.15, .4, -1), (282., .8, 1)):
                with self.subTest(fill=fill, temperature=T):
                    f = ClosedTwoPhase(g, self.pr, FLUID, [0, 0, 0])
                    pc = SolutionPhaseChange(f, AirWater(298.15, rh), PASSIVE)
                    start = state(f, pc, fill, T)
                    end, _, log = pc.advance(start, .0002, step=0)
                    self.assertGreater(sign * log['transfer_kg'], 0)
                    self.assertEqual(log['face_count'] > 0, fill == 3.)
                    np.testing.assert_allclose(end.solute_kg, start.solute_kg, rtol=1.e-13)
                    old = (start.alpha * g.vol).sum()
                    new = (end.alpha * g.vol).sum()
                    self.assertGreater(sign * (.1 - .1 * old / new), 0)
                    self.assertLess(abs(log['solvent_defect_kg']), 1.e-17)

    def test_zero_solute_reproduces_baseline(self):
        pc, start = spinning(self.k, self.pr, SolutionLaw(1.e-9, 8., .6))
        start.solute_kg.fill(0.)
        base = VentedPhaseChange(pc.flow, pc.prop)
        a, pa, _ = base.advance(start, .00005, step=0)
        b, pb, log = pc.advance(start, .00005, step=0)
        for v, w in zip([a.alpha, a.temperature, a.vapor, pa, *a.velocity()],
                        [b.alpha, b.temperature, b.vapor, pb, *b.velocity()]):
            np.testing.assert_array_equal(v, w)
        self.assertEqual(log['solute_kg'], 0.)

    def test_viscosity_feedback_into_rotor_and_momentum(self):
        for law in (None, CarreauYasuda(.003, .001, .01, .8)):
            pc, start = spinning(self.k, self.pr, SolutionLaw(0., 4., .6), law)
            passive = SolutionPhaseChange(pc.flow, pc.prop, PASSIVE)
            a, _, r0 = passive.advance(start, .00005, step=0)
            b, _, r = pc.advance(start, .00005, step=0)
            self.assertGreater(r['peak_viscosity_multiplier'], np.exp(.4))
            self.assertGreater(r['rotor_torque_Nm'], r0['rotor_torque_Nm'])
            self.assertGreater(max(np.max(abs(x-y)) for x, y in
                                   zip(a.velocity(), b.velocity())), 1.e-10)
            self.assertIs(pc.flow.rheology, law)
            np.testing.assert_array_equal(a.solute_kg, b.solute_kg)

    def test_matched_initial_viscosity_distinguishes_evaporation_from_dilution(self):
        g = duct(self.k, 8)
        f = ClosedTwoPhase(g, self.pr, FLUID, [0, 0, 0])
        law = SolutionLaw(0., 4., .6, reference_mass_fraction=.1)
        for T, rh, sign in ((298.15, 1., 0), (298.15, .4, 1), (282., .8, -1)):
            pc = SolutionPhaseChange(f, AirWater(298.15, rh), law)
            start = state(f, pc, 3.35, T)
            _, _, r = pc.advance(start, .0002, step=0)
            hi = r['peak_viscosity_multiplier']
            lo = r['min_viscosity_multiplier']
            if not sign:
                self.assertAlmostEqual(hi, 1., 13)
                self.assertAlmostEqual(lo, 1., 13)
            elif sign > 0:
                self.assertGreater(hi, 1. + 1.e-9)
                self.assertAlmostEqual(lo, 1., 13)
            else:
                self.assertLess(lo, 1. - 1.e-9)
                self.assertAlmostEqual(hi, 1., 13)

    def test_matched_wall_feedback_requires_phase_transfer(self):
        # Co-locate the interface and wall in one cut cell. This exercises
        # feedback in one step, not a resolved boundary-layer prediction.
        for rh in (1., .4):
            torque = []
            for slope in (0., 4.):
                law = SolutionLaw(1.e-9, slope, .6, reference_mass_fraction=.1)
                base, _ = spinning(self.k, self.pr, law)
                pc = SolutionPhaseChange(base.flow, AirWater(298.15, rh), law)
                initial = state(pc.flow, pc, 2.5)
                _, _, row = pc.advance(initial, 5.e-5, step=0)
                torque.append(row['rotor_torque_Nm'])
            ratio = torque[1] / torque[0]
            if rh == 1.:
                self.assertAlmostEqual(ratio, 1., 12)
            else:
                self.assertLess(row['transfer_kg'], 0.)
                self.assertGreater(ratio, 1. + 1.e-10)
                self.assertLess(ratio, row['peak_viscosity_multiplier'] + 1.e-12)

    def test_retry_isolation(self):
        pc, start = spinning(self.k, self.pr, SolutionLaw(0., 1., .1))
        old = start.solute_kg.copy()
        with self.assertRaises(PhaseStepLimit):
            pc.advance_limited(start, .00005, step=0, max_retries=1)
        np.testing.assert_array_equal(start.solute_kg, old)
        self.assertIsNone(pc.flow.rheology)

    def test_accepted_interval_and_restart(self):
        pc, z = spinning(self.k, self.pr, SolutionLaw(1.e-9, 4., .6))
        dt = 5.e-5
        end, _, ledger = advance_interval(pc, z, 3*dt, step=0, ceiling_s=dt)
        first, _, part = advance_interval(pc, z, dt, step=0, ceiling_s=dt)
        rest, _, _ = advance_interval(pc, first, 2*dt,
            step=part['next_step'], ceiling_s=dt)
        np.testing.assert_allclose(end.solute_kg, rest.solute_kg, rtol=1.e-12, atol=1.e-23)
        np.testing.assert_allclose(end.alpha, rest.alpha, rtol=1.e-12, atol=1.e-14)
        self.assertLess(abs(end.solute_kg.sum()/z.solute_kg.sum()-1.), 1.e-12)
        self.assertLess(abs(ledger['water_kg']), 1.e-16)
        self.assertLess(abs(ledger['energy_J']), 1.e-9)


if __name__ == '__main__':
    unittest.main()
