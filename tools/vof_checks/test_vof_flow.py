"""Small deterministic algebraic and physical limits for the two-way VOF extension."""
import os
import unittest
import numpy as np
from lica_thermal.vof_flow import ClosedTwoPhase,Phases,peak
from lica_thermal.vof import GeometricVOF,PLIC,div,axis_slice as sl
from lica_thermal.vof_momentum import advect_momentum
from lica_thermal.moving_mass import MovingMassProjection
from .two_phase import FLUID,still_case,sphere


class FlowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=PLIC(os.environ.get('PLIC_BUILD','build/plic_002'),2)
        cls.pr=MovingMassProjection(os.environ.get('PRESSURE_BUILD','build/moving_mass_002'))

    def tiny(self):
        # Non-cubic mesh with a planar embedded wall in the last z layer.
        shape=(4,4,4)
        h=np.array([.01,.015,.008])
        eps=np.ones(shape)
        eps[:,:,-1]=.27
        level=3.27-np.indices((5,5,5))[2]
        areas=[]
        for d in range(3):
            size=list(shape)
            size[d]+=1
            area=np.full(size,h.prod()/h[d])
            area[:,:,-1]*=0 if d==2 else .27
            areas.append(area)
        return GeometricVOF(self.k,shape,h,volume=eps*h.prod(),areas=areas,levels=level)

    def test_native_projection_against_dense_cut_saddle_point(self):
        grid=self.tiny()
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0])
        rho=np.where(np.indices(grid.shape)[1]<2,1000.,1.)
        mass=flow.dual(grid.vol*rho)
        rng=np.random.default_rng(108)
        u=[rng.normal(size=m.shape)*m for m in flow.free]
        dt=.002
        v,p,log=flow.project(u,mass,dt)
        # Independently populate the velocity and pressure blocks in SI.
        # E u = 0 for the matrix of outward area fluxes. The multiplier
        # in the momentum equation is -dt*p. Drop one redundant row.
        rows=np.arange(grid.vol.size).reshape(grid.shape)
        cols=[]; m=[]; before=[]; after=[]
        for d,free in enumerate(flow.free):
            for f in zip(*np.where(free)):
                l=list(f)
                l[d]-=1
                col=np.zeros(grid.vol.size)
                col[rows[tuple(l)]]=grid.areas[d][f]
                col[rows[f]]=-grid.areas[d][f]
                cols.append(col)
                m.append(.5*((grid.vol*rho)[tuple(l)]+(grid.vol*rho)[f]))
                before.append(u[d][f])
                after.append(v[d][f])
        E=np.stack(cols,axis=1)[1:]
        mat=np.block([[np.diag(m),-dt*E.T],[E,np.zeros((len(E),len(E)))]])
        ans=np.linalg.solve(mat,np.r_[np.multiply(m,before),np.zeros(len(E))])
        np.testing.assert_allclose(ans[:len(m)],after,rtol=5.e-10,atol=1.e-10)
        np.testing.assert_allclose(ans[len(m):],p.ravel()[1:]-p.flat[0],rtol=2.e-9,atol=1.e-7)
        self.assertLess(log['continuity'],1.e-11)
        self.assertGreater(log['pcg'],0)

    def test_disconnected_pressure_and_wall(self):
        area=[np.ones((7,3,2)),np.ones((6,4,2)),np.ones((6,3,3))]
        area[0][3]=0.
        grid=GeometricVOF(self.k,(6,3,2),1.,areas=area)
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0.,0.,0.])
        u=flow.zeros()
        u[1][0,1,0]=.1
        v,p,log=flow.project(u,flow.dual(grid.vol),.1)
        self.assertTrue(all(np.all(f[3:]==0) for f in v))
        self.assertEqual(float(abs(p[3:]).max()),0.)
        self.assertLess(abs(div(flow.flux(v))).max(),1.e-11)
        u[0][3,0,0]=.1
        with self.assertRaisesRegex(ValueError,'zero normal'):
            flow.flux(u)

    def test_implicit_stress_is_symmetric_work_and_variable_mu(self):
        grid=GeometricVOF(self.k,(4,5,6),.01)
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0])
        stress=flow.stress
        mu=np.full(grid.shape,FLUID.mu_l)
        mu[:,2:,:]=FLUID.mu_g
        K=stress.stiffness(mu)
        self.assertLess(abs(K-K.T).max(),1.e-15)
        # Isolated unit x-face velocity. Only two normal strains and
        # four shear strains contribute. The jump in mu crosses y=2.
        u=flow.zeros()
        u[0][2,2,3]=1
        b=stress.pack(u)
        harmonic=2/(1/FLUID.mu_l+1/FLUID.mu_g)
        expected=.01*(7*FLUID.mu_g+harmonic)
        self.assertAlmostEqual(float(b@(K@b)),expected,places=14)
        m=flow.dual(grid.vol)
        after,work,it=stress.solve(u,m,mu,.01)
        self.assertGreater(work,0)
        self.assertGreater(it,0)
        self.assertLess(np.linalg.norm(stress.pack(after)),1)
        self.assertGreater(peak(after[1:]),0)

    def test_consistent_dual_transport_on_static_cuts(self):
        grid=self.tiny()
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0])
        u=flow.zeros()
        u[1][:,1:-1,:]=.125
        m=grid.vol*1000.
        flux=flow.zeros()
        flux[0][1,:,:]=.05*m[0]
        corrected=m-div(flux)
        new,log=advect_momentum(u,m,corrected,flux,apertures=grid.areas)
        np.testing.assert_allclose(new[1],u[1],atol=2.e-14,rtol=0)
        flux[2][:,:,-1]=.1
        with self.assertRaisesRegex(ValueError,'cut aperture'):
            advect_momentum(u,m,corrected,flux,apertures=grid.areas)

    def test_rest_and_driven(self):
        still_case(self.k,self.pr)
        grid=self.tiny()
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0.,-9.81,0.])
        a=(np.indices(grid.shape)[0]<2).astype(float)
        y,u,p,log=flow.advance(a,flow.zeros(),.0005,step=0)
        self.assertTrue(np.array_equal(a,y))
        self.assertGreater(peak(u),0)
        z,_,_,log=flow.advance(y,u,.0005,step=1)
        self.assertGreater(abs(z-y).sum(),0)
        self.assertGreater(log['cut_plic']+np.sum(grid.partial&(z>0)&(z<1)),0)
        self.assertLess(abs((grid.vol*(z-a)).sum())/grid.vol.sum(),1.e-12)

    def test_step_and_boundary_guards(self):
        grid=self.tiny()
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0])
        with self.assertRaisesRegex(ValueError,'cut wall'):
            ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0],sigma=.072)
        with self.assertRaises(ValueError):
            Phases(1000,0,.001,.000018)
        u=flow.zeros()
        u[2][2,1,0]=.02
        with self.assertRaises(ValueError):
            flow.timestep(u,.1)
        with self.assertRaises(ValueError):
            flow.timestep(flow.zeros(),.1,courant=.6)

    def test_unsupported_height_and_capillary_step(self):
        grid=GeometricVOF(self.k,(12,)*3,.001)
        flow=ClosedTwoPhase(grid,self.pr,FLUID,[0,0,0],sigma=.072)
        a=sphere(12,.0015,.001)
        with self.assertRaisesRegex(ValueError,'capillary time'):
            flow.advance(a,flow.zeros(),flow.capillary_dt*1.01,step=0)
        with self.assertRaisesRegex(ValueError,'height stencils'):
            flow.advance(a,flow.zeros(),1.e-5,step=0)
        a[0]=1.
        with self.assertRaisesRegex(ValueError,'detached'):
            flow.advance(a,flow.zeros(),1.e-5,step=0)


if __name__=='__main__':
    unittest.main()
