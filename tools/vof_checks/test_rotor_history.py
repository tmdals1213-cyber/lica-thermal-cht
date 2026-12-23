"""Same-duration checks on the existing liquid-filled 38 x 38 x 3 rotor."""
import json
from pathlib import Path
import unittest
import numpy as np
from .impeller import rig, PLIC, MovingMassProjection
from lica_thermal.rotor_history import rotor_history

T=.0002
COUNTS=(1,2,4,8,16,32)
SHARES=(0.,.5,1.)


def fixture():
    return rig(PLIC('build/plic_002',2),MovingMassProjection('build/moving_mass_002'),3.)


class RotorHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        flow=fixture()
        cls.study={str(b):[rotor_history(flow,T,n,0.,2.,early_share=b) for n in COUNTS]
                   for b in SHARES}
        cls.controls={name:rotor_history(flow,T,4,a,b,early_share=early)
            for name,a,b,early in [('negative',0.,-2.,0.),('rest',0.,0.,0.),
                ('braking',2.,0.,0.),('constant',3.,3.,0.),('constant_half',3.,3.,.5)]}
        cls.cases=sum(cls.study.values(),[])+list(cls.controls.values())

    def test_fixed_endpoint_and_previous_startup(self):
        path=Path('evidence/regression_fixtures.json')
        old=json.loads(path.read_text(encoding='utf8'))['rig']['ramp']
        first=self.study['0.0'][0]
        for key,prev in [('shaft_J','shaft_W'),('mechanical_gap_J','mechanical_gap_W'),
                         ('change_lab_J','lab_kinetic_rate_W'),('split_J','split_power_W'),
                         ('torque_gap_Nms','surface_torque_gap_Nm')]:
            np.testing.assert_allclose(first[key],old[prev]*T,rtol=1.e-9,atol=2.e-21)
        for rows in self.study.values():
            for r in rows:
                self.assertAlmostEqual(r['dt_s']*len(r['history']),T,18)
                self.assertAlmostEqual(r['angle_rad'],T,18)
                self.assertEqual(r['history'][-1]['omega_end'],2.)

    def test_face_energy_and_momentum(self):
        for r in self.cases:
            for name,x in r['max_errors'].items():
                self.assertLess(x,2.e-9,(r['steps'],r['early_share'],name,x))
            for row in r['history']:
                self.assertGreaterEqual(min(row['loss_W'].values()),0.)
                self.assertLess(row['continuity'],1.e-10)
            actual=sum(s['dKE_lab_W'] for s in r['history'])*r['dt_s']
            self.assertLess(abs(actual-r['change_lab_J']),1.e-20)
            self.assertLess(abs(r['predicted_gap_J']-r['mechanical_gap_J']),1.e-18)

    def test_surface_vs_free_moment(self):
        for r in self.cases:
            terms=r['torque_correction_Nms']
            expected=sum(terms.values())-r['patch_impulse_Nms']['pressure_outer']
            self.assertLess(abs(expected-r['torque_gap_Nms']),1.e-18)
            stress=r['stress_moments_Nms']
            self.assertLess(abs(sum(stress.values())-terms['viscous']),1.e-20)
            self.assertLess(abs(stress['complete']),1.e-22)
        last=self.study['0.0'][-1]
        self.assertGreater(last['stress_moments_Nms']['normal_blocked'],0.)
        self.assertGreater(last['stress_moments_Nms']['shear_blocked'],0.)

    def test_advection_is_active_after_startup(self):
        for rows in self.study.values():
            for r in rows:
                start=r['history'][0]
                self.assertEqual(start['loss_W']['donor'],0.)
                self.assertEqual(start['torque_Nm']['advection'],0.)
                if r['steps']>1:
                    self.assertGreater(r['loss_J']['donor'],0.)
                    self.assertGreater(abs(r['torque_correction_Nms']['advection']),1.e-14)

    def test_relative_rest_braking_and_reversal(self):
        plus=self.study['0.0'][2]
        minus=self.controls['negative']
        self.assertEqual(0.,self.controls['rest']['change_lab_J'])
        self.assertLess(self.controls['braking']['shaft_J'],0.)
        for key,sign in [('shaft_J',1),('change_lab_J',1),('change_lab_Nms',-1)]:
            np.testing.assert_allclose(plus[key],sign*minus[key],rtol=1.e-9,atol=1.e-18)
        for key in ('change_lab_J','shaft_J','change_lab_Nms'):
            self.assertEqual(self.controls['constant'][key],self.controls['constant_half'][key])

    def test_splitting_changes_shaft_work_less_on_refinement(self):
        spread=[np.ptp([rows[j]['shaft_J'] for rows in self.study.values()])
                for j in range(len(COUNTS))]
        self.assertGreater(spread[0],0.)
        self.assertTrue(all(a>b for a,b in zip(spread,spread[1:])))
        self.assertLess(spread[-1]/self.study['0.0'][-1]['shaft_J'],.001)

    def test_failed_step_restores_original_objects(self):
        flow=fixture()
        original=flow.stress
        frame=flow.rotating_frame
        with self.assertRaises(ValueError):
            rotor_history(flow,T,0,0.,2.)
        with self.assertRaises(ValueError):
            rotor_history(flow,T,2,0.,2.,early_share=-.1)
        with self.assertRaisesRegex(ValueError,'angular increment'):
            rotor_history(flow,T,1,0.,1000.,early_share=.5)
        self.assertIs(flow.stress,original)
        self.assertIs(flow.rotating_frame,frame)


if __name__=='__main__':
    unittest.main()
