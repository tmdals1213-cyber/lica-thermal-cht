"""Independent tetrahedral volumes, cut slabs, stationary limits and guards."""
from pathlib import Path
import os
import unittest
import numpy as np
from lica_thermal.vof import PLIC,GeometricVOF
from lica_thermal.gyroid_cut import CORNERS,TETS,positive_simplex
from lica_thermal.gyroid_vof import GyroidFront
from .return_flow import vortex


def reference(points,value):
    return sum(positive_simplex(points[:,t],value[:,t])[0] for t in TETS)


class PlaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build=Path(os.environ.get('PLIC_BUILD','build/plic_002'))
        cls.k=PLIC(cls.build,2)

    def test_arbitrary_planes(self):
        rng=np.random.default_rng(3216)
        n=512
        points=np.tile(CORNERS.astype(float),(n,1,1))
        normals=rng.normal(size=(n,3))
        normals[:3]=np.eye(3)
        normals[3:6]=-np.eye(3)
        d=normals.sum(1)*.5+abs(normals).sum(1)*rng.uniform(-.37,.37,n)
        score=lambda x:d[:,None]-np.einsum('ijk,ik->ij',x,normals)
        alpha=reference(points,score(points))
        box=np.ones((n,8))
        slabs=rng.uniform(.01,.2,(n,2))
        for axis in range(3):
            r=self.k.sweep(normals,box,alpha,slabs,axis)
            np.testing.assert_allclose(r[:,3],d/abs(normals).sum(1),atol=1.e-11,rtol=0)
            for side in [0,1]:
                cut=points.copy()
                cut[:,:,axis]*=slabs[:,side,None]
                if side:
                    cut[:,:,axis]+=1-slabs[:,side,None]
                np.testing.assert_allclose(r[:,side],reference(cut,score(cut)),atol=1.e-12,rtol=0)

    def test_geometry_matches_legacy_cut(self):
        rng=np.random.default_rng(11)
        n=500
        points=np.tile(CORNERS.astype(float),(n,1,1))
        normals=rng.normal(size=(n,3))
        level=rng.normal(size=(n,8))
        level[:,0]=1.
        values=rng.uniform(.01,.99,n)
        args=(normals,level,values,np.full((n,2),.2),0)
        r=self.k.sweep(*args)
        np.testing.assert_array_equal(r,PLIC(self.build,1).sweep(*args))
        np.testing.assert_allclose(r[:,2],reference(points,level),rtol=0,atol=2e-14)
        np.testing.assert_allclose(r[:,4],values,rtol=0,atol=2e-12)

    def test_partial_cell_flux(self):
        # IBM plane x < eps, exit along y, liquid y < 0.37.
        eps=np.array([1.e-4,.001,.1,.6,.95])
        levels=eps[:,None]-CORNERS[:,0]
        alpha=np.full(len(eps),.37)
        n=np.tile([0.,1.,0.],(len(eps),1))
        slabs=np.tile([.15,.22],(len(eps),1))
        r=self.k.sweep(n,levels,alpha,slabs,1)
        np.testing.assert_allclose(r[:,2],eps,rtol=0,atol=1.e-13)
        np.testing.assert_allclose(r[:,0],.15,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(r[:,1],0.,rtol=0,atol=1.e-12)
        # Along x the same wet fraction crosses both slabs.
        r=self.k.sweep(n,levels,alpha,slabs,0)
        np.testing.assert_allclose(r[:,:2],.37*slabs,rtol=0,atol=2.e-12)

    def test_uniform_and_zero(self):
        n=12
        op=GeometricVOF(self.k,(n,)*3,1./n)
        q=vortex(n)
        for x in (0.,.4,.5,.83,1.):
            y=np.full(op.shape,x)
            for step in range(5):
                y,_,_=op.advance(y,q,.4/op.flow(q),step=step)
            np.testing.assert_allclose(y,x,rtol=0,atol=1.e-13)

    def test_oblique_ibm_halfspace(self):
        # Fluid x + y <= 1. Liquid x <= r. Exact alpha = 1-(1-r)^2.
        g=(1.-CORNERS[:,0]-CORNERS[:,1])[None,:]
        r=.23
        data=self.k.sweep([[1.,0.,0.]],g,[1-(1-r)**2],[[.3,.1]],0)
        np.testing.assert_allclose(data[0],[.3,0,.5,r,1-(1-r)**2],atol=1e-12,rtol=0)

    def test_reject_bad_flux_and_cfl(self):
        grid=GeometricVOF(self.k,(5,)*3,.2)
        q=vortex(5)
        y=np.zeros(grid.shape)
        with self.assertRaisesRegex(ValueError,"Courant"):
            grid.advance(y,q,.6/grid.flow(q))
        q[0][1,1,1]+=.01
        with self.assertRaisesRegex(ValueError,"projection"):
            grid.advance(y,q,.001)
        with self.assertRaisesRegex(ValueError,"nodal"):
            GeometricVOF(self.k,(5,)*3,.2,volume=np.full((5,)*3,.001))

    def test_transverse_momentum_inflow(self):
        # Nonuniform transverse velocity advected by positive x mass flow.
        # The interior staggered y faces satisfy a bidiagonal implicit solve.
        from lica_thermal.vof_momentum import advect_momentum
        m=np.ones((12,3,3))
        u=[np.zeros((13,3,3)),np.zeros((12,4,3)),np.zeros((12,3,4))]
        u[0][:]=.3
        u[1][2:5]=.8
        mface=[np.full_like(u[0],.3),np.zeros_like(u[1]),np.zeros_like(u[2])]
        new,log=advect_momentum(u,m,m,mface)
        ref=u[1][:,1,0].copy()
        for i in range(1,len(ref)):
            ref[i]=(ref[i]+.3*ref[i-1])/1.3
        np.testing.assert_allclose(new[1][:,1,0],ref,atol=2.e-13)
        self.assertLess(log['momentum_defect_kg_m_s'],2.e-13)
        with self.assertRaisesRegex(ValueError,'mixture flux'):
            advect_momentum(u,m,m*1.01,mface)

    def test_pulse_boundary_clock(self):
        # At t=0.08 the accumulated clock is several ulps past the pulse.
        obj=GyroidFront.__new__(GyroidFront)
        obj.grid=GeometricVOF(self.k,(4,3,3),1.)
        obj.phase=1
        obj.pulse=.08
        obj.alpha=np.zeros(obj.grid.shape)
        obj.history=[]
        obj.injected=obj.discharged=obj.max_mass=obj.max_balance=obj.repair=obj.t=obj.courant=0.
        obj.count=obj.planes=obj.cut=obj.flat=0
        q=[np.ones((5,3,3)),np.zeros((4,4,3)),np.zeros((4,3,4))]
        for _ in range(170):
            obj.advance(q,.0005)
        self.assertEqual(obj.count,170)
        self.assertAlmostEqual(obj.injected,.08*9,places=13)
