"""Constitutive stress tests on the existing 4 x 4 x 3 circulation stencil."""
import unittest
import numpy as np
from scipy.optimize import root
from scipy.sparse import diags
from .test_core_updates import (PLIC,MovingMassProjection,GeometricVOF,Phases,
                               ClosedTwoPhase,RegularizedHerschelBulkley)
from lica_thermal.rheology import CarreauYasuda,strain_rate,solve_viscosity as picard
from lica_thermal.rheology_acceleration import (mixture_viscosity,solve_viscosity,refine_cg)

STEP=.0002


def stencil(k,pr,law):
    g=GeometricVOF(k,(4,4,3),.002)
    f=ClosedTwoPhase(g,pr,Phases(850.,1.2,.025,1.85e-5),[0,0,0],rheology=law)
    u=f.zeros()
    u[0][1,0]=u[1][1,1]=.01
    u[0][1,1]=u[1][0,1]=-.01
    a=np.ones(g.shape)
    return f,u,f.dual(g.vol*f.phases.rho_l),a


def laws():
    cases={'HB_'+str(tau)+'_'+str(reg):RegularizedHerschelBulkley(tau,.025,.65,reg,.01)
           for tau,reg in [(1,.25),(10,100),(20,100),(22,100),(25,10),(25,100),
                           (25,1000),(25,3000),(25,10000),(27,100),(30,100),(50,100)]}
    cases['CY_100']=CarreauYasuda(100.,.001,8.,.2)
    cases['CY_1000']=CarreauYasuda(1000.,.001,12.,.1)
    return cases


def independent_velocity(f,u,m,a):
    """Dense finite-difference hybrid root in velocity space.

    Shares the MAC matrix and material law with the candidate. Does not
    use its fixed-point solver or CG. Only for this tiny pure-liquid grid.
    """
    if not np.all(a==1.) or f.rotor is not None:
        raise ValueError('Pure liquid without rotor required')
    b=f.stress.pack(u)
    mass=f.stress.pack(m)
    target=mass*b
    def residual(x):
        offset=0
        vel=f.zeros()
        for mask,arr in zip(f.free,vel):
            n=mask.sum()
            arr[mask]=x[offset:offset+n]
            offset+=n
        mu=f.rheology(strain_rate(vel,f.grid.dx))
        return (mass*x-target+STEP*(f.stress.stiffness(mu)@x))/np.linalg.norm(target)
    initial=np.diag(mass)+STEP*f.stress.stiffness(np.full_like(a,f.rheology(0.))).toarray()
    ref=root(residual,np.linalg.solve(initial,target),method='hybr',options=dict(xtol=1.e-10))
    err=float(np.linalg.norm(residual(ref.x)))
    if not ref.success or not err<1.e-9:
        raise RuntimeError('Velocity reference did not close')
    return ref.x,err


def solve_case(f,u,m,a,method=solve_viscosity,**kwargs):
    v,loss,lin,info=method(f,u,m,a,STEP,**kwargs)
    x=f.stress.pack(v)
    b=f.stress.pack(u)
    mass=f.stress.pack(m)
    mu=f.rheology(strain_rate(v,f.grid.dx))
    r=mass*(x-b)+STEP*(f.stress.stiffness(mu)@x)
    info.update(relative_momentum=float(np.linalg.norm(r)/np.linalg.norm(mass*b)),
                min_mu=float(mu.min()),max_mu=float(mu.max()),velocity_norm=float(np.linalg.norm(x)),
                kinetic_ratio=float((x@(mass*x))/(b@(mass*b))))
    return x,mu,info


class IterationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=PLIC('build/plic_002',2)
        cls.pr=MovingMassProjection('build/moving_mass_002')

    def test_initial_guess_independence_and_velocity_residual(self):
        law=laws()['HB_25_1000']
        args=stencil(self.k,self.pr,law)
        ref,err=independent_velocity(*args)
        for start in (None,.025,law(0.)):
            x,mu,log=solve_case(*args,start=start,rtol=1.e-10)
            self.assertLess(np.linalg.norm(x-ref)/np.linalg.norm(ref),1.e-6)
            self.assertLess(log['relative_mu_change'],1.e-10)
            self.assertLess(log['relative_momentum'],1.e-9)
            self.assertLess(log['kinetic_ratio'],1.)
            self.assertLessEqual(log['viscosity_iterations'],60)

    def test_newtonian_and_no_shear(self):
        law=RegularizedHerschelBulkley(0.,.025,1.,.25,.01)
        f,u,m,a=stencil(self.k,self.pr,law)
        x,mu,log=solve_case(f,u,m,a)
        self.assertEqual(log['viscosity_iterations'],1)
        np.testing.assert_allclose(x,solve_case(f,u,m,a,picard)[0],atol=1.e-15)
        f.rheology=laws()['HB_25_100']
        v,_,_,info=solve_viscosity(f,f.zeros(),m,a,STEP)
        self.assertEqual(info['viscosity_iterations'],1)
        self.assertEqual(np.linalg.norm(f.stress.pack(v)),0.)

    def test_gas_and_blend_limits(self):
        f,u,m,a=stencil(self.k,self.pr,laws()['CY_100'])
        a[0]=0.;a[1]=.35
        mu=mixture_viscosity(f,u,a)
        np.testing.assert_array_equal(mu[0],f.phases.mu_g)
        np.testing.assert_allclose(mu[1],.35*f.rheology(strain_rate(u,f.grid.dx))[1]+.65*f.phases.mu_g)
        a.fill(0.)
        m=f.dual(f.grid.vol*f.phases.rho_g)
        v,_,_,log=solve_viscosity(f,u,m,a,STEP,start=.5)
        self.assertIsNone(log['pure_liquid_max_Pa_s'])
        self.assertEqual(log['viscosity_iterations'],1)
        direct=f.stress.solve(u,m,np.full_like(a,f.phases.mu_g),STEP)[0]
        np.testing.assert_array_equal(f.stress.pack(v),f.stress.pack(direct))

    def test_budget_and_input_guards(self):
        f,u,m,a=stencil(self.k,self.pr,laws()['HB_25_1000'])
        packed=f.stress.pack(u).copy()
        for options in ({'start':0.},{'start':np.nan},{'rtol':-1.},{'depth':-1},{'damping':0.}):
            with self.assertRaises(ValueError):
                solve_viscosity(f,u,m,a,STEP,**options)
        with self.assertRaisesRegex(RuntimeError,'budget'):
            solve_viscosity(f,u,m,a,STEP,max_solves=1)
        np.testing.assert_array_equal(f.stress.pack(u),packed)

    def test_linear_true_residual_refinement(self):
        h=diags(np.geomspace(.01,100.,10))
        rhs=np.ones(10)
        perturbed=(1.+1.e-7)/h.diagonal()
        x=refine_cg(h,perturbed,rhs,diags(1./h.diagonal()),lambda _:None)
        self.assertLess(np.linalg.norm(h@x-rhs)/np.linalg.norm(rhs),1.e-11)
        with self.assertRaises(RuntimeError):
            refine_cg(h,np.full(10,np.nan),rhs,None,lambda _:None)

    def test_constant_wall_rotation_uses_existing_stress(self):
        from .impeller import rig
        f=rig(self.k,self.pr,3.)
        f.rheology=CarreauYasuda(.025,.001,.03,.52)
        a=f.grid.active.astype(float)
        m=f.dual(f.grid.vol*f.phases.rho_l)
        u=f.zeros()
        before=picard(f,u,m,a,STEP)
        after=solve_viscosity(f,u,m,a,STEP)
        x=f.stress.pack(before[0])
        self.assertLess(np.linalg.norm(f.stress.pack(after[0])-x)/np.linalg.norm(x),2.e-6)
        self.assertLess(after[-1]['relative_mu_change'],1.e-7)


if __name__=='__main__':
    unittest.main()
