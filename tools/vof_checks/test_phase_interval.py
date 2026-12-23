from lica_thermal.phase_interval import advance_interval
from tools.vof_checks.test_junction_band import prepare,trial,fixture,initial_state
from lica_thermal.phase_balance import local_balance
import numpy as np


def fixture_case(obj,kind,rh,fr):
    pc,a=prepare(obj,trial(),kind,'liquid',0.,rh=rh)
    ix=(1 if rh==.8 else 0,2,1)
    a[ix]=1.-fr if rh==.8 else fr
    z=initial_state(pc,a,282. if rh==.8 else 298.15,298.15)
    return pc,z,ix


def exercise(obj,kind,rh,fr,limit,ceiling=1.6e-4):
    pc,z,ix=fixture_case(obj,kind,rh,fr)
    key='liquid_index' if rh==.8 else 'gas_index'
    idx=np.ravel_multi_index(ix,pc.g.shape)
    scale=pc.g.vol[ix]*pc.fluid.rho_l
    energy=np.zeros_like(pc.g.vol)
    energy[1,1,1]=.003
    trace=[]
    # Independently check how many faces drew on this cell, using accepted
    # temperature and composition. The advected state defines its capacity.
    content=lambda a:float((1.-a[ix] if rh==.8 else a[ix])*scale)
    def observe(old,new,i,r):
        dt=r['accepted_dt_s']
        adv,_,_=pc.flow.transport(old.alpha,pc.flow.flux(old.solenoidal),dt,i)
        x=local_balance(pc,old,new,dt,step=i,operators=trial(),external_W=energy)
        dm=x['face_transfer_kg'][x[key]==idx]
        if not len(dm) or np.any(dm*(1. if rh==.8 else -1.)<=0.):
            raise AssertionError('Unexpected transfer sign or lost face')
        before=content(adv)
        demand=float(abs(dm).sum())
        after=content(new.alpha)
        if x['cell_transfer_kg'][ix]!=0.:
            raise AssertionError('Expected a near-pure cell without a PLIC source')
        trace.append(dict(step=i,dt_s=dt,retries=r['phase_retries'],faces=len(dm),
            available_kg=before,requested_kg=demand,remaining_kg=after,
            excess_kg=max(0.,demand-before),
            capacity_error_kg=after-max(0.,before-demand),
            expansion_fraction=r['max_lift_courant'],
            worst_water_cell_kg=float(np.max(abs(x['liquid_kg']+x['vapor_kg']))),
            worst_sensible_cell_J=float(np.max(abs(x['sensible_J'])))))
    end,pressure,ledger=advance_interval(pc,z,.00016,step=0,ceiling_s=ceiling,external_W=energy,
        max_expansion_fraction=limit,observe=observe)
    return dict(kind=kind,rh=rh,fraction=fr,limit=limit,ceiling_s=ceiling,
                ledger=ledger,trace=trace)

import unittest
class ExhaustionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=fixture()

    def test_step_replay_keeps_original_index(self):
        pc,z,_=fixture_case(self.obj,'ridge',.3,1.e-7)
        a,p,log=advance_interval(pc,z,.00016,step=7,max_expansion_fraction=5.e-5)
        self.assertGreater(log['retries'],0)
        self.assertEqual(log['next_step'],7+log['accepted_steps'])
        self.assertAlmostEqual(log['duration_s'],.00016,16)
        b=z
        for i,dt in enumerate(log['dt_s'],7):
            b,q,_=pc.advance(b,dt,step=i)
        for x,y in zip([a.alpha,a.temperature,a.vapor,p,*a.velocity()],
                       [b.alpha,b.temperature,b.vapor,q,*b.velocity()]):
            np.testing.assert_array_equal(x,y)

    def test_partition_remainder_and_bad_limits(self):
        pc,z,_=fixture_case(self.obj,'step',.8,1.e-7)
        _,_,r=advance_interval(pc,z,.00016,step=0,ceiling_s=6.e-5)
        np.testing.assert_allclose(r['dt_s'],[6.e-5,6.e-5,4.e-5],rtol=1.e-12)
        for t in (0.,-1.,float('nan')):
            with self.assertRaises(ValueError):advance_interval(pc,z,t,step=0)
        with self.assertRaises(RuntimeError):
            advance_interval(pc,z,.00016,step=0,ceiling_s=1.e-5,max_steps=1)

    def test_shared_void_and_film_exhaustion(self):
        for rh,count in ((.8,3),(.3,2)):
            r=exercise(self.obj,'ridge',rh,1.e-9,5.e-5)
            x=r['trace'][0]
            self.assertEqual(x['faces'],count)
            self.assertGreater(x['requested_kg'],x['available_kg'])
            self.assertLess(x['remaining_kg'],1.e-22)
            self.assertLess(abs(r['ledger']['energy_J']),1.e-11)
            self.assertLess(abs(r['ledger']['water_kg']),1.e-17)
            self.assertLess(abs(r['ledger']['latent_defect_J']),1.e-17)

    def test_exhaustion_and_partial_draw(self):
        partial=exercise(self.obj,'step',.3,4.e-7,5.e-5)
        depleted=exercise(self.obj,'step',.3,1.e-7,5.e-5)
        self.assertTrue(all(x['remaining_kg']>1.e-14 for x in partial['trace']))
        self.assertGreater(depleted['trace'][0]['remaining_kg'],1.e-14)
        self.assertLess(depleted['trace'][-1]['remaining_kg'],1.e-22)
