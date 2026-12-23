"""Energy initialization and interface-source checks on existing small grids."""
import json
import unittest
import numpy as np
from lica_thermal.vof_phase import AirWater,VentedPhaseChange
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.phase_initial import sensible_temperature,initial_state
from .phase_exchange import duct
from .phase_initial_probe import fixture,setup,FLUID,run,PRIOR


class PhaseInitialization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=fixture()

    def test_phase_endpoints_and_cell_energy(self):
        a=np.array([0.,1.e-15,1.e-4,.1,.5,.85,1.-1.e-15,1.])
        tl=np.linspace(280.,320.,len(a))
        tg=np.linspace(310.,275.,len(a))
        s=AirWater(298.15,.8)
        t=sensible_temperature(a,tl,tg,FLUID,s)
        self.assertEqual(t[0],tg[0])
        self.assertEqual(t[-1],tl[-1])
        self.assertTrue(np.all((t>=np.minimum(tl,tg))&(t<=np.maximum(tl,tg))))
        l=a*FLUID.rho_l*s.cp_l
        g=(1.-a)*FLUID.rho_g*s.cp_g
        for ref in (0.,s.reference_K,300.):
            np.testing.assert_allclose((l+g)*(t-ref),l*(tl-ref)+g*(tg-ref),
                                       rtol=1.e-13,atol=1.5e-7)

    def test_no_aliasing_and_zero_flow(self):
        pc,a=setup(self.obj,None,'gas',.10,282.,.8)
        y=np.full_like(a,pc.inlet)
        z=initial_state(pc,a,282.,298.15,vapor=y)
        self.assertTrue(all(not np.any(q) for q in z.velocity()))
        self.assertFalse(np.shares_memory(z.solenoidal[0],z.expansion[0]))
        a.fill(0.)
        y.fill(0.)
        self.assertEqual(z.alpha[0,3,0],.1)
        self.assertEqual(z.vapor[0,3,0],pc.inlet)
        self.assertAlmostEqual(z.temperature[0,3,0],
            282.+16.15*904.5/(418000.+904.5),12)

    def test_reject_invalid_data_and_occupied_vent(self):
        pc,a=setup(self.obj,None,'gas',.01,282.,.8)
        for temp in (np.nan,-1.,np.ones((3,1,1))*282.):
            with self.assertRaises(ValueError):
                initial_state(pc,a,temp,298.15)
        for v in (-.001,1.001,np.nan):
            with self.assertRaises(ValueError):
                initial_state(pc,a,282.,298.15,vapor=v)
        for q in (-1.e-8,1.001,np.nan):
            bad=a.copy()
            bad[0,0,0]=q
            with self.assertRaises(ValueError):
                initial_state(pc,bad,282.,298.15)
        a[:,-1,:]=1.
        with self.assertRaisesRegex(ValueError,'vent'):
            initial_state(pc,a,282.,298.15)

    def test_existing_immersed_grid_and_unmodified_solver(self):
        g=duct(self.obj.k,8)
        flow=ClosedTwoPhase(g,self.obj.pr,FLUID,[0.,0.,0.],max_vof_substeps=8)
        pc=VentedPhaseChange(flow,AirWater(298.15,.8))
        a=g.active*np.clip(3.45-np.indices(g.shape)[1],0.,1.)
        self.assertTrue(g.partial.any())
        with self.assertRaisesRegex(ValueError,'open cells'):
            initial_state(pc,np.where(g.active,a,.2),282.,298.15)
        z=initial_state(pc,a,282.,298.15)
        vol=g.vol
        self.assertGreater(float(vol[g.partial&(a>0.)&(a<1.)].sum()),0.)
        target=vol*(a*FLUID.rho_l*pc.prop.cp_l*(282.-273.15)
               +(1-a)*FLUID.rho_g*pc.prop.cp_g*(298.15-273.15))
        cap=vol*(a*FLUID.rho_l*pc.prop.cp_l+(1-a)*FLUID.rho_g*pc.prop.cp_g)
        np.testing.assert_allclose(cap*(z.temperature-273.15),target,rtol=5.e-14,atol=1.e-17)
        after,_,r=pc.advance(z,.0001,step=0)
        self.assertGreater(r['transfer_kg'],0.)
        self.assertLess(abs(r['energy_defect_J']),1.e-11)
        self.assertLess(abs(r['liquid_defect_kg']),1.e-17)
        np.testing.assert_array_equal(z.alpha,a)
        self.assertTrue(np.isfinite(after.temperature).all())

    def test_replay_saved_sign_reversal_then_prescribe_cold_liquid(self):
        old=json.loads((PRIOR/'regression_fixtures.json').read_text(encoding='utf8'))['sign_sensitivity']
        for x in old:
            if x['side']!='gas' or x['frac'] not in (.06,.10):
                continue
            before=run(self.obj,legacy=True,frac=x['frac'])
            after=run(self.obj,frac=x['frac'])
            np.testing.assert_allclose(before['flux_kg_m2_s'],x['flux'],rtol=1.e-10)
            self.assertAlmostEqual(before['initial_sensible_error_J'],
                                   9.e-9*x['frac']*FLUID.rho_l*4180.*16.15,13)
            self.assertLess(abs(after['initial_sensible_error_J']),1.e-14)
            self.assertGreater(after['flux_kg_m2_s'],0.)
            self.assertEqual(before['flux_kg_m2_s']<0.,x['frac']==.10)

    def test_saturation_and_evaporation(self):
        for side in ('liquid','gas'):
            for rh in (.3,1.):
                r=run(self.obj,side=side,liquid_K=298.15,rh=rh,steps=4,duration=.0002)
                if rh==1.:
                    self.assertLess(abs(r['flux_kg_m2_s']),1.e-13)
                else:
                    self.assertLess(max(r['individual_flux_kg_m2_s']),0.)
                self.assertLess(abs(r['water_kg']),1.e-17)
                self.assertLess(abs(r['energy_J']),1.e-11)

    def test_initialization_and_interface_blending_are_independent(self):
        for side in ('gas','liquid'):
            for upper in ('projection_only',.125):
                x,y=[run(self.obj,side=side,frac=f,upper=upper)
                     for f in (.00009999,.00010001)]
                diff=abs(y['flux_kg_m2_s']/x['flux_kg_m2_s']-1.)
                if upper=='projection_only':
                    self.assertGreater(diff,.5)
                else:
                    self.assertLess(diff,1.e-5)
                self.assertLess(max(abs(r['initial_sensible_error_J']) for r in (x,y)),1.e-14)


if __name__=='__main__':
    unittest.main()
