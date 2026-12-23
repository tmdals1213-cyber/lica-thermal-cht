"""Independent limits for optional ideal solvent activity in a cut tube."""
import unittest
import numpy as np
from lica_thermal.phase_balance import local_balance
from lica_thermal.coating import SolutionLaw, SolutionPhaseChange, SolutionState
from lica_thermal.vof_phase import AirWater, ThermoState
from lica_thermal.vof_flow import ClosedTwoPhase
from .phase_exchange import duct, FLUID, PLIC, MovingMassProjection


def exchange(flow, fill, rh, ratio, fraction=.25):
    law = SolutionLaw(0., 0., .7, solute_to_solvent_molar_mass_ratio=ratio)
    pc = SolutionPhaseChange(flow, AirWater(298.15, rh), law)
    g = flow.grid
    a = g.active * np.clip(fill - np.indices(g.shape)[1], 0., 1.)
    initial = ThermoState(a, flow.zeros(), flow.zeros(), np.full_like(a, 298.15),
                          np.full_like(a, pc.inlet))
    old = SolutionState.from_thermal(initial, flow, fraction)
    new, _, row = pc.advance(old, 2.e-4, step=0)
    audit = local_balance(pc, old, new, 2.e-4, step=0)
    return new, row, audit


class ActivityChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        k = PLIC('build/plic_002', 2)
        cls.flow = ClosedTwoPhase(duct(k, 8), MovingMassProjection('build/moving_mass_002'),
                                  FLUID, [0, 0, 0])

    def test_conversion_and_invalid_ratio(self):
        # Nine moles of solvent and one of solute with threefold molar mass.
        law = SolutionLaw(0., 0., .7, solute_to_solvent_molar_mass_ratio=3.)
        np.testing.assert_allclose(law.ideal_activity([0., .25, .5, 1.]), [1., .9, .75, 0.])
        for ratio in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                SolutionLaw(0., 0., .7, solute_to_solvent_molar_mass_ratio=ratio)

    def test_zero_solute_is_pure_water(self):
        for fill in (3., 3.35):
            x, _, _ = exchange(self.flow, fill, .4, None, 0.)
            y, _, _ = exchange(self.flow, fill, .4, 3., 0.)
            for a, b in [(x.alpha, y.alpha), (x.vapor, y.vapor),
                         (x.temperature, y.temperature), *zip(x.velocity(), y.velocity())]:
                np.testing.assert_array_equal(a, b)

    def test_equilibrium_and_transfer_reversal(self):
        for fill in (3., 3.35):
            for rh, sign in ((.85, -1), (.90, 0), (.95, 1)):
                with self.subTest(fill=fill, rh=rh):
                    _, r, audit = exchange(self.flow, fill, rh, 3.)
                    self.assertEqual(r['face_count'] > 0, fill == 3.)
                    self.assertAlmostEqual(r['min_solvent_activity'], .90, 13)
                    if sign:
                        self.assertGreater(sign * r['transfer_kg'], 1.e-15)
                    else:
                        self.assertLess(abs(r['transfer_kg']), 1.e-21)
                    for key in ('vapor_kg', 'liquid_kg', 'mixture_kg'):
                        self.assertLess(np.max(np.abs(audit[key])), 1.e-17)
                    self.assertLess(np.max(abs(audit['sensible_J'])), 1.e-11)
                    self.assertLess(abs(r['solute_defect_kg']), 1.e-17)
                    self.assertLess(abs(r['solvent_defect_kg']), 1.e-17)
            # Same 95% reservoir, pure-water equilibrium retained by default.
            _, plain, _ = exchange(self.flow, fill, .95, None)
            self.assertLess(plain['transfer_kg'], 0.)
            self.assertNotIn('min_solvent_activity', plain)

    def test_activity_follows_liquid_motion(self):
        f = self.flow
        g = f.grid
        pc = SolutionPhaseChange(f, AirWater(298.15, .4), SolutionLaw(0., 0., .7, 0., 3.))
        a = np.zeros(g.shape)
        a[3, 2:4, 3] = [.25, .5]
        init = ThermoState(a, f.zeros(), f.zeros(), np.full_like(a, 298.15),
                           np.full_like(a, pc.inlet))
        w = np.zeros_like(a)
        w[3, 2, 3] = .6
        z = SolutionState.from_thermal(init, f, w)
        initial = z.solute_kg.copy()
        fl = f.zeros()
        fl[1][3, 3, 3] = .25 * g.vol[3, 2, 3]
        adv = a.copy()
        adv[3, 2:4, 3] = [0., .75]
        activity = pc.solvent_activity(z, adv, fl, 1.e-4)
        # The receiver now contains .20 mass fraction, hence x_solvent=12/13.
        self.assertAlmostEqual(activity[3, 3, 3], 12./13., 13)
        np.testing.assert_array_equal(z.solute_kg, initial)


if __name__ == '__main__':
    unittest.main()
