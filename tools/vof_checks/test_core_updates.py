"""Operator regression tests, no new production cases or server contacts."""
import unittest
import numpy as np
from .phase_exchange import duct,FLUID,PLIC,MovingMassProjection,AirWater,ThermoState,VentedPhaseChange
from lica_thermal.vof import GeometricVOF,div
from lica_thermal.vof_flow import ClosedTwoPhase,Phases
from lica_thermal.vof_phase import FaceFront,interface_area,implicit_scalar,PhaseStepLimit
from lica_thermal.rheology import RegularizedHerschelBulkley


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=PLIC('build/plic_002',2)
        cls.pr=MovingMassProjection('build/moving_mass_002')
        cls.g=duct(cls.k,8)
        cls.f=ClosedTwoPhase(cls.g,cls.pr,FLUID,[0,0,0],max_vof_substeps=8)

    def state(self,rh,T):
        f=self.f
        a=(self.g.active&(np.indices(self.g.shape)[1]<3)).astype(float)
        pc=VentedPhaseChange(f,AirWater(298.15,rh))
        z=ThermoState(a,f.zeros(),f.zeros(),np.where(a>0,T,298.15),np.full_like(a,pc.inlet))
        return pc,z

    def test_exact_face_exchange_and_longer_null(self):
        g=self.g
        for name,rh,T,sign in [('evap',.30,298.15,-1),('cond',.80,282.,1),('rest',1.,298.15,0)]:
            with self.subTest(name=name):
                pc,z=self.state(rh,T)
                init=z.alpha.copy()
                area=g.areas[1][:,3,:].sum()
                self.assertAlmostEqual(interface_area(self.f,init).sum()/area,1.,12)
                net=0.
                for i in range(24):
                    z,p,d=pc.advance(z,1.e-4,step=i)
                    net+=d['transfer_kg']
                    self.assertEqual(np.sign(d['transfer_kg']),sign)
                    self.assertAlmostEqual(d['area_m2']/area,1.,11)
                    self.assertLess(abs(d['vapor_defect_kg']),1.e-18)
                    self.assertLess(abs(d['energy_defect_J']),1.e-11)
                    self.assertLess(d['volume_source_residual'],1.e-10)
                    self.assertGreaterEqual(z.vapor.min(),0.)
                    self.assertLessEqual(z.vapor.max(),1.)
                self.assertLess(abs(((z.alpha-init)*g.vol).sum()*FLUID.rho_l-net),1.e-17)
                if sign==0:
                    np.testing.assert_array_equal(init,z.alpha)

    def test_orientation_and_conservative_remap(self):
        g=GeometricVOF(self.k,(3,4,5),np.array([.001,.002,.003]))
        for d in range(3):
            for polarity in (1,-1):
                a=((np.indices(g.shape)[d]<1)==(polarity>0)).astype(float)
                f=FaceFront(g,a)
                expected=np.take(g.areas[d],1,axis=d).sum()
                self.assertAlmostEqual(f.area.sum()/expected,1.,13)
                self.assertTrue(np.all(f.sign==polarity))
                dm=-1.e-5*f.area
                zero=[np.zeros_like(q) for q in g.areas]
                shift=f.displace(zero,dm,1000.)
                change=f.scatter(dm)/1000.-div(shift)
                np.testing.assert_allclose(change,f.scatter(dm,liquid=True)/1000.,atol=1.e-24)
                self.assertAlmostEqual(float(div(shift).sum()),0.,18)

    def test_face_reversal_consumes_existing_film(self):
        g=GeometricVOF(self.k,(2,2,2),.001)
        a=np.zeros(g.shape)
        a[0]=1.
        a[1]=2.e-5
        front=FaceFront(g,a)
        zero=[np.zeros_like(q) for q in g.areas]
        shift=front.displace(zero,-.5*1000.*front.wet,1000.)
        self.assertTrue(all(not q.any() for q in shift))
        a[1]=0.
        a[0]=1.-2.e-5
        front=FaceFront(g,a)
        dm=1000.*front.void*.5
        shift=front.displace(zero,dm,1000.)
        delta=front.scatter(dm)/1000.-div(shift)
        np.testing.assert_allclose(delta,front.scatter(dm,liquid=True)/1000.,atol=1.e-24)

    def test_adaptive_retry_matches_direct(self):
        pc,z=self.state(.3,298.15)
        keep=[a.copy() for a in [z.alpha,z.temperature,z.vapor,*z.solenoidal,*z.expansion]]
        _,_,r=pc.advance(z,.0001,step=0)
        lim=.7*r['max_lift_courant']
        with self.assertRaises(PhaseStepLimit):
            pc.advance_limited(z,.0001,step=0,max_expansion_fraction=lim,max_retries=0)
        accepted,p,row=pc.advance_limited(z,.0001,step=0,max_expansion_fraction=lim)
        self.assertEqual(row['phase_retries'],1)
        self.assertEqual(row['accepted_dt_s'],.00005)
        direct,_,_=pc.advance(z,.00005,step=0)
        for a,b in zip(keep,[z.alpha,z.temperature,z.vapor,*z.solenoidal,*z.expansion]):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(accepted.alpha,direct.alpha)
        np.testing.assert_allclose(accepted.vapor,direct.vapor,atol=1.e-13)
        np.testing.assert_allclose(accepted.temperature,direct.temperature,atol=1.e-12)
        z.alpha=self.g.active.astype(float)
        with self.assertRaisesRegex(ValueError,'vent'):
            pc.advance_limited(z,.0001,step=0)

    def test_distinct_upwind_for_opposing_phases(self):
        g=GeometricVOF(self.k,(2,2,2),.001)
        old=np.zeros(g.shape);old[1]=10.
        ones=np.ones_like(old)
        zero=[np.zeros_like(a) for a in g.areas]
        neg=[q.copy() for q in zero];neg[0][1]=-1.
        pos=[-q for q in neg]
        x,loss=implicit_scalar(old,ones,ones,neg,zero,0.,old*0,old*0,second=pos)
        np.testing.assert_allclose(x[0],10/3)
        np.testing.assert_allclose(x[1],20/3)
        self.assertEqual(loss,0.)

    def test_euler_term_and_zero_midpoint(self):
        from lica_thermal.vof_rotor import RigidFrame
        g=GeometricVOF(self.k,(4,4,3),.002)
        origin=[.004,.004,.003]
        f=ClosedTwoPhase(g,self.pr,FLUID,[0,0,0])
        frame=RigidFrame(g,origin,[0,0,0],omega_dot=[0,0,20])
        rho=g.vol*0+850.
        dt=.0005
        v,p,err=frame.apply(f,f.zeros(),rho,f.dual(rho*g.vol),dt)
        # -omega_dot cross r at the native MAC locations.
        for d in (0,1):
            other=1-d
            pos=(np.indices(v[d].shape)[other]+.5)*.002-.004
            expected=20.*dt*(1-2*d)*pos*f.free[d]
            np.testing.assert_allclose(v[d],expected,atol=1.e-16)
        np.testing.assert_array_equal(v[2],0.)
        np.testing.assert_array_equal(p,0.)
        self.assertEqual(err,0.)

    def test_ramp_restores_frame_and_separates_housing(self):
        from .impeller import rig
        f=rig(self.k,self.pr,3.)
        x=f.grid.active.astype(float)
        old=f.rotating_frame
        dt=.0002
        opts=dict(angle_rad=0.,omega_start=0.,omega_end=2.,gravity_lab=[0.,-9.81,0.])
        _,v,p,log=f.advance_rotating(x,f.zeros(),dt,step=0,**opts)
        self.assertIs(f.rotating_frame,old)
        self.assertEqual(f.rotor.omega,-3.)
        np.testing.assert_array_equal(f.g,[0.,0.,0.])
        self.assertAlmostEqual(log['angle_end_rad'],.0002)
        self.assertAlmostEqual(log['angle_mid_rad'],.00005)
        self.assertAlmostEqual(log['gravity_mid_m_s2'][0],-9.81*np.sin(.00005))
        self.assertTrue(np.isfinite(log['relative_casing_power_W']))
        self.assertNotIn('rotor_power_W',log)
        self.assertGreater(np.linalg.norm(f.stress.pack(v)),0.)
        self.assertAlmostEqual(f.rotor.impeller_torque(p+1.e4),log['inner_load_on_fluid_Nm'],13)
        with self.assertRaises(ValueError):
            f.advance_rotating(x*2.,f.zeros(),dt,step=0,**opts)
        self.assertIs(f.rotating_frame,old)
        self.assertEqual(f.rotor.omega,-3.)

    def test_constant_speed_agrees_with_existing_frame(self):
        from .impeller import rig
        f=rig(self.k,self.pr,3.)
        x=f.grid.active.astype(float)
        _,v,p,log=f.advance(x,f.zeros(),.0002,step=0)
        _,w,q,rot=f.advance_rotating(x,f.zeros(),.0002,step=0,angle_rad=0.,
                            omega_start=3.,omega_end=3.,gravity_lab=[0.,0.,0.])
        np.testing.assert_allclose(f.stress.pack(v),f.stress.pack(w),atol=1.e-12)
        np.testing.assert_allclose(p,q,atol=1.e-10)
        self.assertEqual(rot['relative_casing_power_W'],log['rotor_power_W'])

    def test_hidden_facet_before_exit(self):
        from lica_thermal.particles import first_contact
        # Segment passes a narrow solid at the tetrahedral diagonal x=y.
        # Its endpoints and midpoint are fluid. A second exit precedes it.
        class Field:
            h=1.
            def field(self,x,phase):
                return np.abs(x[:,0]-x[:,1])-.01
        p=np.array([[.1,.18,.2],[.1,.18,.2],[.3,.9,.2]])
        dx=np.array([[.32,0.,0.]]*3)
        t,hit=first_contact(Field(),p,dx,np.array([1.,.1,1.]))
        np.testing.assert_array_equal(hit,[True,False,False])
        np.testing.assert_allclose(t,[.07/.32,.1,1.],atol=1.e-10,rtol=0.)

    def test_crossing_cell_in_reverse_and_two_knots(self):
        from lica_thermal.particles import first_contact
        class Field:
            h=1.
            def field(self,x,phase):
                return np.minimum(abs(x[:,0]-1.)-.01,abs(x[:,0]-x[:,1])-.005)
        p=np.array([[1.2,1.1,.3],[1.2,.93,.3]])
        dx=np.array([[-.35,0.,0.]]*2)
        t,hit=first_contact(Field(),p,dx,np.array([1.,1.]))
        np.testing.assert_array_equal(hit,[True,True])
        np.testing.assert_allclose(t,[.095/.35,.19/.35],atol=1.e-10,rtol=0.)

    def test_blocked_acoustics_on_nonuniform_clock(self):
        from lica_thermal.fwh import surface_signal
        rng=np.random.default_rng(88)
        t=np.cumsum(rng.uniform(.00010,.00015,60))
        x0=rng.uniform(-.08,.08,(13,3))
        x=x0+t[:,None,None]*rng.uniform(-12.,12.,x0.shape)
        F=rng.normal(size=x.shape).astype('f')
        m=rng.normal(size=x.shape[:2]).astype('f')
        for xx in (x0,x):
            for mass in (None,m):
                full=surface_signal(t,xx,F,[1,2,3],mass_rate=mass,panel_block=13)
                for count in (1,3,8):
                    partial=surface_signal(t,xx,F,[1,2,3],mass_rate=mass,panel_block=count)
                    np.testing.assert_allclose(partial,full,atol=2.e-12,rtol=1.e-12)
        m[20,-1]=np.nan
        with self.assertRaises(ValueError):
            surface_signal(t,x,F,[1,2,3],mass_rate=m,panel_block=5)

    def test_yield_law_limits(self):
        law=RegularizedHerschelBulkley(3.,.12,.6,2.,.01)
        self.assertAlmostEqual(law(0.),.12*.01**(-.4)+6.,13)
        rate=np.geomspace(1.e-12,1.e5,80)
        self.assertTrue(np.all(np.diff(rate*law(rate))>0.))
        self.assertAlmostEqual(float(law(1.e5)*1.e5),3.+.12*1.e5**.6,10)
        with self.assertRaises(ValueError):
            RegularizedHerschelBulkley(-1.,.12,.6,2.,.01)
        with self.assertRaises(ValueError):
            law(-1.)

    def test_newtonian_limit_and_implicit_yield(self):
        g=GeometricVOF(self.k,(4,4,3),.002)
        fluid=Phases(850.,1.2,.025,1.85e-5)
        x=np.ones(g.shape)
        outputs=[]
        for law in (None,RegularizedHerschelBulkley(0.,.025,1.,1.,.01),
                    RegularizedHerschelBulkley(1.,.025,.8,.25,.01)):
            f=ClosedTwoPhase(g,self.pr,fluid,[0,0,0],rheology=law)
            # Discretely divergence-free loop. Uniform alpha isolates stress.
            u=f.zeros()
            u[0][1,0]=u[1][1,1]=.01
            u[0][1,1]=u[1][0,1]=-.01
            _,v,_,log=f.advance(x,u,.0002,step=0)
            outputs.append((f.stress.pack(v),log))
        np.testing.assert_allclose(outputs[0][0],outputs[1][0],rtol=1.e-11,atol=1.e-15)
        self.assertLess(outputs[2][1]['relative_mu_change'],1.e-7)
        self.assertLess(outputs[2][1]['kinetic_J'],outputs[0][1]['kinetic_J'])


if __name__=='__main__':
    unittest.main()
