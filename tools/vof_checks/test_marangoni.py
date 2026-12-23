"""Force references and short coupled VOF checks, no process calibration."""
import unittest
import numpy as np

from lica_thermal.coating import SolutionLaw, SolutionPhaseChange, SolutionState
from lica_thermal.marangoni import SurfaceLaw, resolve
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.vof import GeometricVOF, PLIC
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof_phase import AirWater, PhaseStepLimit, ThermoState, VentedPhaseChange
from lica_thermal.vof_surface import capillary_limit
from .marangoni_reference import LAW, planar, sphere_case
from .wetting import FLUID, SIGMA, WallAngle, drop, support


class InterfaceStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = PLIC('build/plic_002', 2)
        cls.pr = MovingMassProjection('build/moving_mass_002')

    def setUp(self):
        self.grid = GeometricVOF(self.k, (10, 8, 6), .001)
        self.flow = ClosedTwoPhase(self.grid, self.pr, FLUID, [0, 0, 0], sigma=SIGMA)
        self.x, self.y, _ = np.indices(self.grid.shape)
        self.a = np.clip(4.4 - self.y, 0., 1.)
        self.t = 298.15 + .1*self.x

    def load(self, law=LAW, w=None, t=None, dt=1.e-5):
        return resolve(self.flow, self.a, self.t if t is None else t, w, law, dt)

    def test_aligned_and_mixed_areas(self):
        for fill in (4., 4.4):
            self.assertLess(planar(self.k, self.pr, fill)['relative_error'], 1.e-8)

    def test_normal_gradient_and_dry_cells(self):
        t = np.where(self.a > 0., 298.15 + .1*self.y, np.nan)
        load = self.load(t=t)
        self.assertLess(load.stats['marangoni_tangent_peak_Pa'], 1.e-12)
        self.assertAlmostEqual(load.face_sigma[1][4, 4, 2], SIGMA - .45e-4, places=14)

    def test_solute_cancellation_and_reversal(self):
        w = .1 + .001*self.x
        zero = self.load(SurfaceLaw(298.15, -1.e-4, .01, .1), w)
        self.assertLess(zero.stats['marangoni_tangent_peak_Pa'], 1.e-12)
        other = self.load(SurfaceLaw(298.15, 0., .01, .1), w)
        np.testing.assert_allclose(other.stats['marangoni_force_N'],
                                   [6.e-7, 0., 0.], rtol=1.e-8, atol=1.e-18)

    def test_no_open_face(self):
        self.flow.free[0][:] = False
        load = self.load()
        self.assertFalse(load.tangent_N[0].any())
        np.testing.assert_allclose(load.stats['marangoni_held_N'],
                                   [-6.e-7, 0., 0.], rtol=1.e-8, atol=1.e-18)

    def test_reject_unphysical_input(self):
        with self.assertRaises(ValueError):
            SurfaceLaw(298., np.nan)
        with self.assertRaises(ValueError):
            self.load(SurfaceLaw(298., 0., .01))
        with self.assertRaises(ValueError):
            self.load(SurfaceLaw(298.15, -1.))
        with self.assertRaises(ValueError):
            self.load(t=-self.t)
        with self.assertRaisesRegex(ValueError, 'extrapolated'):
            self.load(SurfaceLaw(298.15, -SIGMA/.425), t=298.15 + .1*self.y)

    def test_local_capillary_limit(self):
        with self.assertRaises(PhaseStepLimit):
            self.load(SurfaceLaw(298.15, SIGMA), dt=.95*capillary_limit(self.grid, FLUID, SIGMA))

    def test_spherical_force_balance(self):
        result = sphere_case(self.k, self.pr, 32)
        self.assertLess(result['relative_net_force'], result['wet_center_relative_net_force'])

    def coupled(self, law, solution=False):
        g, height = support(self.k, 20, 'sphere')
        f = ClosedTwoPhase(g, self.pr, FLUID, [0, 0, 0], sigma=SIGMA,
                           wetting=WallAngle(g, 90.), max_vof_substeps=16)
        a = drop(g, height, 'sphere', 90.)
        prop = AirWater(298.15, .4)
        if solution:
            pc = SolutionPhaseChange(f, prop, SolutionLaw(0., 0., .6, reference_mass_fraction=.1),
                                     surface_law=law)
        else:
            pc = VentedPhaseChange(f, prop, surface_law=law)
        i = np.indices(g.shape)[0]
        s = ThermoState(a, f.zeros(), f.zeros(), 298.15 + i*.1, np.full_like(a, pc.inlet))
        if solution:
            s = SolutionState.from_thermal(s, f, .1 + i*.001)
        b, p, record = pc.advance(s, 1.e-5, step=0)
        self.assertLess(abs(record['energy_defect_J']), 1.e-10)
        self.assertLess(record['volume_source_residual'], 1.e-10)
        if law is not None:
            self.assertLess(record['marangoni_spread_error_N'], 1.e-17)
            self.assertLess(record['marangoni_normal_error_Pa'], 1.e-12)
        return b, p, record

    def test_disabled_law_preserves_projection(self):
        b, p, base = self.coupled(None)
        c, q, _ = self.coupled(SurfaceLaw(298.15, 0.))
        self.assertNotIn('marangoni_force_N', base)
        for x, y in zip([p, *b.velocity()], [q, *c.velocity()]):
            np.testing.assert_array_equal(x, y)

    def test_curved_support_thermal_and_solutal_feedback(self):
        for solute, law in ((False, LAW), (True, SurfaceLaw(298.15, 0., -.01, .1))):
            b, _, _ = self.coupled(None, solute)
            c, _, log = self.coupled(law, solute)
            self.assertLess(log['marangoni_force_N'][0], -1.e-7)
            self.assertGreater(np.max(abs(b.velocity()[0] - c.velocity()[0])), 1.e-10)
            np.testing.assert_array_equal(b.alpha, c.alpha)
            if solute:
                self.assertLess(abs(log['solute_defect_kg']), 1.e-17)
                np.testing.assert_array_equal(b.solute_kg, c.solute_kg)
