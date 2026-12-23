"""Targeted tests for the wet physical timestep and the phase-change handoff."""
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.optimize import brentq
from lica_thermal.moving_wet import MovingWet, verify_checkpoint
from lica_thermal.moving_energy import phase_enthalpy_step
from lica_thermal.wet_surface import vapor_fraction
from lica_thermal.phase_change import advance_flat_front,phase_transfer


class WetTests(unittest.TestCase):
    def pair(self, solid_T):
        """A sealed gas cell shares one wet facet with an insulated solid."""
        shape=(1,1,1)
        geo=SimpleNamespace(shape=shape,names=['fluid','wall'],widths=[np.array([.001])]*3)
        config=dict(initial_RH=.60,inlet_RH=.60,pressure_Pa=101325.,D_m2_s=2.5e-5,
                    Sc_t=.7,hfg_J_kg=2.45e6,wet_solids=['wall'])
        a=1.e-6
        rho = np.full(shape,1.18)
        v = np.full((2,1,1,1),1.e-9)
        mass=v*np.array([1.18,2700.])[:,None,None,None]
        cp=np.array([1005.,900.])
        state=dict(volume_m3=v,fluid_face_area_m2=[])
        tr=[]
        for d in range(3):
            face=list(shape)
            face[d]+=1
            state['fluid_face_area_m2'].append(np.zeros(face))
            tr.append(np.zeros((2,*face)))
        gs,gf=.001,.0001
        graph=dict(fluid_walls=dict(cell=np.array([0]),solid_node=np.array([1]),
                   solid_phase=np.array([1]),area_m2=np.array([a]),distance_m=np.array([.0005]),
                   G_s_W_K=np.array([gs]),G_f_W_K=np.array([gf])))
        t=np.array([300.,solid_T]).reshape(v.shape)
        dt=.001
        cfg=MovingWet(config,geo,v[0]>0,300.)
        cfg.begin(state,graph,np.zeros(shape))
        guess=t.copy()
        for _ in range(20):
            power=cfg.trial(guess,mass,mass,tr,rho,dt)
            tc,h=phase_enthalpy_step(t,mass,mass,tr,cp,dt,exchange=(np.array([0]),
                 np.array([1]),np.array([gs*gf/(gs+gf)])),power_W=power)
            result=cfg.evaluate(tc)
            if cfg.accepted(result) and np.max(abs(tc-guess))<1.e-11:
                break
            guess=tc
        else:
            self.fail('Wet scalar / energy coupling did not converge')
        # Independent direct balance: eliminate both transient cell temperatures
        # and vapor storage from the three equations, leaving a root in Tw.
        y0=float(cfg.y.item())
        g=np.array([gf,gs])
        cap=mass.ravel()*cp
        k=float(rho.item())*config['D_m2_s']*a/.0005
        def flux(w):
            return k*(y0-vapor_fraction(w,1.))/(1+dt*k/mass.flat[0])
        def temperatures(w):
            return (cap*t.ravel()+dt*g*w)/(cap+dt*g)
        root=brentq(lambda w:np.sum(g*(w-temperatures(w)))-config['hfg_J_kg']*flux(w),
                    280.,318.)
        np.testing.assert_allclose(tc.ravel(),temperatures(root),rtol=0,atol=1.e-10)
        self.assertAlmostEqual(float(cfg.tw[0]),root,delta=1.e-10)
        self.assertAlmostEqual(result['to_liquid_kg_s'],flux(root),delta=1.e-20)
        self.assertLess(abs(h['energy_defect_J']),1.e-13)
        # No cumulative advancement during nonlinear iterations.
        self.assertEqual(float(cfg.y.item()),y0)
        self.assertEqual(cfg.cond+cfg.evap,0.)
        return result

    def test_warm_surface(self):
        self.assertLess(self.pair(304.)['latent_W'],0.)

    def test_cold_surface(self):
        self.assertGreater(self.pair(285.)['latent_W'],0.)

    def test_interface_budget(self):
        rate=np.array([1.e-5,-3.e-5])
        r=phase_transfer(rate,.01,997.,1.18,2.45e6)
        np.testing.assert_array_equal(r.liquid_kg,-r.gas_kg)
        self.assertLess(r.expansion_m3[0],0.)
        self.assertGreater(r.expansion_m3[1],0.)
        self.assertLess(r.latent_J[1],0.)
        with self.assertRaises(ValueError):
            advance_flat_front([0.,.01],.005,np.array([[1.e-9]]),r)

    def test_checkpoint_rejection(self):
        state=dict(vapor_Y=np.array([.02]),wet_time_s=.1,net_condensed_kg=1.,
                   gross_condensed_kg=2.,gross_evaporated_kg=1.)
        mask=np.array([True])
        verify_checkpoint(state,mask,.1,True)
        for values in [dict(wet_time_s=.2),dict(net_condensed_kg=-1.),dict(vapor_Y=np.array([np.nan]))]:
            with self.assertRaises(ValueError):
                verify_checkpoint(dict(state,**values),mask,.1,True)
        with self.assertRaises(ValueError):
            verify_checkpoint(state,mask,.1,False)
