"""Small matrix references and one-step balances on existing cut geometry."""
import numpy as np
import unittest
from .impeller import rig, PLIC, MovingMassProjection
from lica_thermal.vof_flow import ClosedTwoPhase, Phases
from lica_thermal.vof_wetting import embedded_grid
from lica_thermal.vof_rotor import RigidFrame
from lica_thermal.rotor_balance import startup_balance


def matrix_reference(k,pr):
    # Nonuniform cell mass, stretched grid, oblique cut and arbitrary axis.
    # All columns below are assembled by enumerating physical MAC faces.
    i,j,z=np.indices((5,4,4))
    g=embedded_grid(k,2.56-z-.18*i+.03*j,np.array([.001,.002,.0015]))
    f=ClosedTwoPhase(g,pr,Phases(950.,1.,.02,.00002),[0.,0.,0.])
    axis=np.array([2.,-1.,3.])/np.sqrt(14.)
    omega=axis*12.
    alpha=axis*80.
    dt=.001
    r0=np.array([.002,.0025,.0017])
    rng=np.random.default_rng(194)
    rho=rng.uniform(200.,950.,g.shape)
    cm=rho*g.vol
    mass=f.dual(cm)
    u=[rng.normal(0.,.01,m.shape)*m for m in f.free]
    b=f.stress.pack(u)
    n=len(b)
    m=np.empty(n)
    e=np.zeros(n)
    arm=np.empty(n)
    cen=np.zeros(n)
    weights=np.zeros((cm.size,3,n))
    count=0
    for d,mask in enumerate(f.free):
        for right in np.argwhere(mask):
            left=right.copy()
            left[d]-=1
            L,R=tuple(left),tuple(right)
            m[count]=(cm[L]+cm[R])/2.
            face=(right+.5)*g.dx-r0
            face[d]-=.5*g.dx[d]
            arm[count]=np.cross(axis,face)[d]
            e[count]=-np.cross(alpha,face)[d]*m[count]
            for c in (L,R):
                weights[np.ravel_multi_index(c,g.shape),d,count]=.5
            def potential(cell):
                return .5*np.linalg.norm(np.cross(omega,(cell+.5)*g.dx-r0))**2
            cen[count]=g.areas[d][R]*(.5*(rho[L]+rho[R])-rho[g.active].min())*(
                potential(right)-potential(left))
            count+=1
    a,beta,c=omega
    C=np.array([[0.,-c,beta],[c,0.,-a],[-beta,a,0.]])
    G=np.zeros((n,n))
    for mass_c,W in zip(cm.ravel(),weights):
        G+=-2.*mass_c*(W.T@C@W)
    base=b+dt*(cen+e)/m
    M=np.diag(m)
    expected=np.linalg.solve(M-.5*dt*G,(M+.5*dt*G)@base)
    frame=RigidFrame(g,r0,omega,omega_dot=alpha)
    v,_,_=frame.apply(f,u,rho,mass,dt)
    x=f.stress.pack(v)
    en0=base@(M@base)
    mid=.5*(x+base)
    return dict(free_dofs=n,partial_cells=int(g.partial.sum()),
        max_relative_velocity=float(max(abs(x-expected))/max(abs(expected))),
        normalized_skew=float(np.linalg.norm(G+G.T)/np.linalg.norm(G)),
        mass_norm_energy_change=float(abs(x@(M@x)-en0)/en0),
        normalized_moment_error=float(abs(arm@(M@(x-b))-dt*(arm@(e+cen+G@mid)))/
                                     (dt*np.linalg.norm(arm)*np.linalg.norm(e+cen+G@mid))))


def existing_rig_steps(k,pr):
    f=rig(k,pr,3.)
    rows={}
    for name,start,end in [('ramp',0.,2.),('reverse_ramp',0.,-2.),('stop',2.,0.),
                            ('reverse',2.,-2.),('constant',3.,3.),('rest',0.,0.)]:
        rows[name]=startup_balance(f,.0002,start,end)
    # A single step at fixed angular acceleration, not a fixed-horizon
    # temporal convergence study. Reinitialize the same state each time.
    for factor in (2,4,8):
        rows['ramp_div_'+str(factor)]=startup_balance(f,.0002/factor,0.,2./factor)
    return rows


class RotorBalanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        k=PLIC('build/plic_002',2)
        pr=MovingMassProjection('build/moving_mass_002')
        cls.matrix=matrix_reference(k,pr)
        cls.rows=existing_rig_steps(k,pr)

    def test_independent_dense_reference(self):
        self.assertGreater(self.matrix['partial_cells'],0)
        for key in ('max_relative_velocity','normalized_skew','mass_norm_energy_change',
                    'normalized_moment_error'):
            self.assertLess(self.matrix[key],1.e-11,key)

    def test_vector_angular_and_energy_equations(self):
        for name,r in self.rows.items():
            for key,residual in r['relative_errors'].items():
                self.assertLess(residual,1.e-10,(name,key))
            self.assertGreaterEqual(min(r['loss_W'].values()),0.)

    def test_euler_cancels_lab_frame_inertia(self):
        for name,r in self.rows.items():
            delta=r['omega_end']-r['omega_start']
            excess=r['L_lab_change_kg_m2_s']-r['L_relative_change_kg_m2_s']
            self.assertAlmostEqual(excess,r['I_free_kg_m2']*delta,19,name)
            self.assertAlmostEqual(-r['torque_Nm']['euler']*r['dt_s'],excess,19,name)

    def test_reversal_and_no_motion(self):
        plus=self.rows['ramp']
        minus=self.rows['reverse_ramp']
        np.testing.assert_allclose(plus['shaft_W'],minus['shaft_W'],rtol=1.e-10)
        np.testing.assert_allclose(plus['L_lab_change_kg_m2_s'],-minus['L_lab_change_kg_m2_s'],rtol=1.e-10)
        self.assertEqual(self.rows['reverse']['shaft_W'],0.)
        self.assertGreater(plus['shaft_W'],0.)
        self.assertLess(self.rows['stop']['shaft_W'],0.)
        self.assertEqual(self.rows['rest']['lab_kinetic_rate_W'],0.)
        self.assertEqual(sum(self.rows['rest']['loss_W'].values()),0.)

    def test_mechanical_gap_is_reported_separately(self):
        for key,r in self.rows.items():
            # Neither the mismatch nor any numerical dissipation is silently
            # absorbed into the actuator power.
            expected=(r['split_power_W']+r['torque_correction_W']
                      -r['loss_W']['implicit_step']-r['loss_W']['projection'])
            self.assertAlmostEqual(r['mechanical_gap_W'],expected,16,key)
            torque_gap=sum(r['lab_torque_correction_Nm'].values())-r['patch_moment_Nm']['pressure_outer']
            self.assertAlmostEqual(r['surface_torque_gap_Nm'],torque_gap,16,key)
        gap=[abs(self.rows[k]['mechanical_gap_relative'])
             for k in ('ramp','ramp_div_2','ramp_div_4','ramp_div_8')]
        self.assertTrue(all(b<a for a,b in zip(gap,gap[1:])))

if __name__=='__main__':
    unittest.main()
