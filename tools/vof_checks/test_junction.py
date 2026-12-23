"""Junction perturbations of the 3 x 6 x 3 phase initialization fixture."""
import numpy as np
import unittest
from .stage_junction import original,candidate
from .phase_initial_probe import setup,fixture,initial_state
from lica_thermal.vof import div


def rig(obj,kind,t,rh):
    pc,a=setup(obj,None,'gas',0.,t,rh)
    a[0,2,:]=0.
    if kind=='ridge':a[2,2,:]=0.
    elif kind!='step':raise ValueError(kind)
    return pc,a


def history(obj,module,kind,t,rh,steps):
    pc,a=rig(obj,kind,t,rh)
    pc=module.VentedPhaseChange(pc.flow,pc.prop)
    z=initial_state(pc,a,t,298.15)
    h=pc.g.vol
    f=pc.fluid
    prop=pc.prop
    def stores(x):
        l=h*f.rho_l*x.alpha
        g=h*f.rho_g*(1-x.alpha)
        return l,g*x.vapor,(l*prop.cp_l+g*prop.cp_g)*(x.temperature-prop.reference_K)
    l0,v0,e0=stores(z)
    area=(12 if kind=='step' else 15)*1.e-6
    duration=.00016
    dt=duration/steps
    heat=out=dm=0.
    areas=[]
    rates=[]
    for i in range(steps):
        try:z,p,r=pc.advance(z,dt,step=i)
        except ValueError as exc:
            if module is original and str(exc)=='No connected resolved interface':
                return dict(error=str(exc),failed_step=i+1,area_ratio=areas)
            raise
        heat+=r['sensible_out_J']
        out+=r['vapor_out_kg']
        dm+=r['transfer_kg']
        areas.append(r['area_m2']/area)
        rates.append(r['transfer_kg']/(dt*area))
        if not (0.<=z.alpha.min()<=z.alpha.max()<=1. and 0.<=z.vapor.min()<=z.vapor.max()<=1.):
            raise RuntimeError('Unbounded phase field')
    l1,v1,e1=stores(z)
    vapor=float(np.sum(v1-v0)+out)
    return dict(steps=steps,area_ratio=areas,rates_kg_m2_s=rates,
                flux_kg_m2_s=dm/(area*duration),water_kg=float(np.sum(l1-l0)+vapor),
                liq_kg=float(np.sum(l1-l0)-dm),energy_J=float(np.sum(e1-e0)+heat+prop.latent*vapor))


class JunctionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=fixture()
        cls.test_module=candidate()

    def test_shared_wet_and_void_volumes(self):
        pc,a=rig(self.obj,'ridge',282.,.8)
        for evaporate in (True,False):
            # Middle column has three incident faces. One film of volume V
            # must supply V in total, not V for each incident face.
            b=1.-a if evaporate else a.copy()
            b[1,2,1]=2.e-5 if evaporate else 1.-2.e-5
            face=self.test_module.FaceFront(pc.g,b)
            idx=np.ravel_multi_index((1,2,1),b.shape)
            group=(face.r if evaporate else face.l)==idx
            self.assertEqual(int(group.sum()),3)
            cap=(face.wet if evaporate else face.void)[group][0]
            for demand in (.4,1.,2.):
                dm=np.zeros(len(face.l))
                dm[group]=np.array([.2,.3,.5])*demand*cap*pc.fluid.rho_l*(-1 if evaporate else 1)
                q=face.displace(pc.flow.zeros(),dm,pc.fluid.rho_l)
                change=face.scatter(dm)/pc.fluid.rho_l-div(q)
                np.testing.assert_allclose(change.flat[idx],min(demand,1.)*cap*(-1 if evaporate else 1),rtol=1.e-12)
                np.testing.assert_allclose(change.sum(),dm.sum()/pc.fluid.rho_l,rtol=1.e-12)
                self.assertLessEqual(np.max(abs(change)),cap*(1.+1.e-12))

    def test_exact_face_counts_and_nonoverlap(self):
        for kind,n in [('ridge',15),('step',12)]:
            pc,a=rig(self.obj,kind,282.,.8)
            for b in [a,.99999999*a,(1.-a)*1.e-8+a]:
                face=self.test_module.FaceFront(pc.g,b)
                self.assertEqual(len(set(zip(face.axis,face.fi))),n)
                self.assertAlmostEqual(self.test_module.interface_area(pc.flow,b).sum(),n*1.e-6,16)

    def test_saturation_and_direction(self):
        for kind in ('ridge','step'):
            for temp,rh,sg in [(282.,.8,1.),(298.15,.3,-1.),(298.15,1.,0.)]:
                result=history(self.obj,self.test_module,kind,temp,rh,8)
                np.testing.assert_allclose(result['area_ratio'],1.,rtol=1.e-12)
                np.testing.assert_array_equal(np.sign(result['rates_kg_m2_s']),sg)

    def test_invalid_load_and_empty_front(self):
        pc,a=rig(self.obj,'step',282.,.8)
        face=self.test_module.FaceFront(pc.g,np.zeros_like(a))
        self.assertEqual(len(face.l),0)
        q=pc.flow.zeros()
        self.assertIs(face.displace(q,np.empty(0),1000.),q)
        with self.assertRaises(ValueError):face.displace(q,np.ones(1),1000.)

    def test_preserve_default_and_reproduce_failure(self):
        old=history(self.obj,original,'step',282.,.8,8)
        self.assertAlmostEqual(old['area_ratio'][1],.25,10)
        old=history(self.obj,original,'ridge',282.,.8,8)
        self.assertEqual(old['failed_step'],2)
