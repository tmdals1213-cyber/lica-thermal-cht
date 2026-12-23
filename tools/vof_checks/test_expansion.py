"""Small independent limits for the optional multiphysics operators."""
import unittest
from types import SimpleNamespace
import numpy as np
from .phase_exchange import duct,FLUID,PLIC,MovingMassProjection,ThermoState,AirWater,VentedPhaseChange
from .acoustics import harmonic
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.vof import GeometricVOF,div
from lica_thermal.vof_phase import interface_area
from lica_thermal.vof_wetting import WallAngle
from lica_thermal.vof_rotor import RigidFrame,SpinningWall
from lica_thermal.rheology import CarreauYasuda,strain_rate
from lica_thermal.particles import drag_step,deposit
from lica_thermal.fwh import surface_signal


class ExtensionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=PLIC('build/plic_002',2)
        cls.pr=MovingMassProjection('build/moving_mass_002')
        cls.box=GeometricVOF(cls.k,(4,4,4),np.array([.001]*3))

    def test_subcycles_match_shared_face_totals(self):
        g=self.box
        f=ClosedTwoPhase(g,self.pr,FLUID,[0,0,0],max_vof_substeps=4)
        q=f.zeros()
        q[0][1,0,0]=q[1][1,1,0]=g.box
        q[0][1,1,0]=q[1][0,1,0]=-g.box
        a=(np.indices(g.shape)[0]==0).astype(float)
        b,tot,r=f.transport(a,q,.75,0)
        self.assertEqual(r['vof_substeps'],3)
        np.testing.assert_allclose((b-a)*g.vol+div(tot),0.,atol=1.e-22)
        with self.assertRaisesRegex(ValueError,'budget'):
            f.transport(a,q,1.3,0)

    def test_evaporation_sign_and_saturation(self):
        g=duct(self.k,8)
        f=ClosedTwoPhase(g,self.pr,FLUID,[0,0,0])
        a=g.active*np.clip(3.35-np.indices(g.shape)[1],0.,1.)
        self.assertAlmostEqual(interface_area(f,a).sum()/g.areas[1][:,3,:].sum(),1.,8)
        for rh in (.4,1.):
            pc=VentedPhaseChange(f,AirWater(298.15,rh))
            state=ThermoState(a,f.zeros(),f.zeros(),np.full_like(a,298.15),np.full_like(a,pc.inlet))
            b,_,r=pc.advance(state,.0002,step=0)
            self.assertLess(abs(r['energy_defect_J']),1.e-11)
            self.assertLess(abs(r['liquid_defect_kg'])+abs(r['vapor_defect_kg']),1.e-17)
            if rh==1.:
                np.testing.assert_array_equal(a,b.alpha)
            else:
                self.assertLess(r['transfer_kg'],0)
                self.assertGreater(r['vent_m3'],0)
        state.alpha=g.active.astype(float)
        with self.assertRaisesRegex(ValueError,'vent'):
            pc.advance(state,.0002,step=0)

    def test_rotation_axis_guard(self):
        g=duct(self.k,8)
        w=SpinningWall(WallAngle(g,90.),[0,0,0],[1,0,0],1.)
        with self.assertRaisesRegex(ValueError,'axisymmetric'):
            ClosedTwoPhase(g,self.pr,FLUID,[0,0,0],rotor=w)

    def test_rotating_hydrostatic_pressure(self):
        g=self.box
        frame=RigidFrame(g,[.002,.002,0.],[0,0,30])
        f=ClosedTwoPhase(g,self.pr,FLUID,[0,0,0],rotating_frame=frame)
        _,u,p,_=f.advance(np.ones(g.shape),f.zeros(),1.e-4,step=0)
        self.assertEqual(sum(abs(v).max() for v in u),0.)
        np.testing.assert_allclose(p,FLUID.rho_l*frame.potential)
        rng=np.random.default_rng(10)
        v=[rng.normal(size=m.shape)*m for m in f.free]
        rho=g.vol*0.+FLUID.rho_l
        _,_,err=frame.apply(f,v,rho,f.dual(rho*g.vol),1.e-3)
        self.assertLess(err,1.e-12)

    def test_shear_rate_and_rigid_rotation(self):
        g=self.box
        u=[np.zeros_like(a) for a in g.areas]
        x,y=[np.indices(a.shape) for a in u[:2]]
        u[0][:]=-5*x[1]*g.dx[1]
        np.testing.assert_allclose(strain_rate(u,g.dx),5.)
        u[1][:]=5*y[0]*g.dx[0]
        np.testing.assert_allclose(strain_rate(u,g.dx),0.,atol=1.e-13)
        law=CarreauYasuda(.03,.001,.01,.55)
        self.assertAlmostEqual(law(0.),.03)
        self.assertAlmostEqual(law(1.e30),.001)
        self.assertAlmostEqual(CarreauYasuda(.03,.001,.01,1)(1.e5),.03)
        with self.assertRaises(ValueError):
            law(-1.)

    def test_particle_stokes_and_patch_mass(self):
        z=np.zeros(3)
        a=np.array([0.,-5.,0.])
        x,v=drag_step(z,z,z,.01,a,1.)
        np.testing.assert_allclose(v,.01*a)
        np.testing.assert_allclose(x,.0099*a)
        g=SimpleNamespace(h=1.,patches={'phase':np.array([1,1,2]),'area':np.array([.2,.5,.3]),
                         'point':np.array([[1.,0,0],[0,0,1.],[0,0,0]])})
        h,r=deposit(g,np.array([z,z]),.0002,1000.,.2)
        self.assertAlmostEqual(1000.*(h@g.patches['area']),.0004)
        np.testing.assert_allclose(r,h/.2)
        self.assertEqual(h[-1],0.)

    def test_retarded_analytic_and_symmetry(self):
        self.assertEqual(len(harmonic()),2)
        t=np.arange(10)*.001
        x=np.array([[0.,1.,0.],[0.,-1.,0.]])
        F=np.zeros((len(t),2,3))
        F[:,0,0]=np.sin(200*t)
        F[:,1,0]=-F[:,0,0]
        _,p,q=surface_signal(t,x,F,[1.,0.,0.])
        np.testing.assert_array_equal(p+q,0.)
        with self.assertRaisesRegex(ValueError,'Supersonic'):
            surface_signal(t,x+t[:,None,None]*400.,F,[1.,0.,0.])


if __name__=='__main__':
    unittest.main()
