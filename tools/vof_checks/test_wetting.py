"""Geometry, sign, transport and momentum regressions for static wetting."""
import os
import unittest
import numpy as np
from lica_thermal.vof import PLIC,youngs
from lica_thermal.vof_wetting import WallAngle,embedded_grid
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.moving_mass import MovingMassProjection
from .wetting import FLUID,SIGMA,drop,support,static_check,centroid


class WettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=PLIC(os.environ.get('PLIC_BUILD','build/plic_002'),2)
        cls.pr=MovingMassProjection(os.environ.get('PRESSURE_BUILD','build/moving_mass_002'))

    def test_oblique_immersed_wall_measures(self):
        h=np.array([.3,.2,.5])
        i,j,z=np.indices((9,8,6))
        level=j*h[1]-.12*i*h[0]-.217
        g=embedded_grid(self.k,level,h)
        exact=2.4*2.5*(1.4-.217-.12*1.2)
        self.assertAlmostEqual(g.vol.sum(),exact,places=12)
        wall=WallAngle(g,70.)
        ns=np.array([-.12,1.,0])
        self.assertLess(np.max(abs(wall.wall[g.partial]-ns/np.linalg.norm(ns))),1.e-11)

    def test_flat_contact_normal_and_noncontact_cells(self):
        g,H=support(self.k,24,'plane')
        a=drop(g,H,'plane',90.)
        for theta in (60.,90.,120.):
            wall=WallAngle(g,theta)
            n=youngs(a,g.eps)
            raw=n.copy()
            mask=wall.orient(a,n,(a>0)&(a<1))
            self.assertGreater(mask.sum(),20)
            np.testing.assert_array_equal(n[~mask],raw[~mask])
            unit=n[mask]/g.dx
            unit/=np.linalg.norm(unit,axis=1)[:,None]
            np.testing.assert_allclose(unit[:,1],np.cos(np.deg2rad(theta)),atol=2.e-14)
            self.assertTrue(np.all((unit*raw[mask]).sum(axis=1)>0))

    def test_angle_changes_real_plic_liquid_transfer(self):
        # Smooth recirculation with exactly opposite shared-edge fluxes.
        g,H=support(self.k,24,'plane')
        a=drop(g,H,'plane',90.)
        q=[np.zeros_like(area) for area in g.areas]
        q[0][18,4,11]=2.e-8
        q[0][18,4,12]=-2.e-8
        q[2][17,4,12]=-2.e-8
        q[2][18,4,12]=2.e-8
        out=[]
        for theta in (60.,90.,120.):
            b,f,r=g.advance(a,q,.002,wetting=WallAngle(g,theta))
            self.assertLess(abs(r['defect_m3']),1.e-18)
            self.assertGreater(r['cut_plic'],0)
            out.append(b)
        # This loop is entirely parallel to a flat wall. Reflecting the
        # plane through the mid-height of the available fluid interchanges
        # 60 and 120 degrees without changing the tangential swept volumes.
        np.testing.assert_allclose(out[0],out[2],rtol=0,atol=1.e-13)
        self.assertGreater(abs(out[0]-out[1]).max(),1.e-6)
        # A normal sweep in the x-y loop must distinguish the two slopes.
        q=[np.zeros_like(area) for area in g.areas]
        q[0][18,4,11]=2.e-8
        q[0][18,5,11]=-2.e-8
        q[1][17,5,11]=-2.e-8
        q[1][18,5,11]=2.e-8
        normal=[]
        for theta in (60.,120.):
            b,f,r=g.advance(a,q,.002,wetting=WallAngle(g,theta))
            self.assertLess(abs(r['defect_m3']),1.e-18)
            normal.append(f[1][18,5,11])
        self.assertGreater(normal[1]-normal[0],1.e-13)

    def test_curved_drop_pressure_and_independent_angle(self):
        for theta in (60.,90.,120.):
            r=static_check(self.k,self.pr,24,'sphere',theta)
            self.assertLess(abs(r['apparent_deg']-theta),1.)
            self.assertLess(abs(r['dp_relative']),.08)
            self.assertLess(r['max_angle_constraint_deg'],1.e-9)

    def test_line_next_to_grid_plane_survives_volume_rotation(self):
        # The 90-degree cap crosses the support close to the y=3.75 mm
        # grid plane. Rotating each cut at fixed volume to 60 degrees
        # moves intersections off the small in-cell wall triangles.
        g,H=support(self.k,32,'sphere')
        a=drop(g,H,'sphere',90.)
        law=WallAngle(g,60.)
        k=law.curvature(a)
        self.assertGreater(law.last['pre_rotation_only'],0)
        self.assertGreater(law.last['contact_count'],40)
        self.assertLess(law.last['max_angle_constraint_deg'],1.e-9)
        self.assertEqual(int(np.count_nonzero(np.linalg.norm(law.anchor,axis=1))),
                         law.last['pre_rotation_only'])
        self.assertTrue(all(np.isfinite(f).all() for f in k))
        self.assertLess(law.last['mean_kappa_m'],2/.00625)

    def test_wetting_changes_flow_not_only_normals(self):
        g,H=support(self.k,24,'sphere')
        a0=drop(g,H,'sphere',90.)
        for theta in (60,120):
            angle=WallAngle(g,theta)
            flow=ClosedTwoPhase(g,self.pr,FLUID,[0,0,0],sigma=SIGMA,wetting=angle)
            a=a0.copy()
            u=flow.zeros()
            for it in range(3):
                a,u,p,r=flow.advance(a,u,.0002,step=it)
                self.assertLess(r['continuity'],1.e-11)
                self.assertLess(r['mass_relative'],1.e-10)
                self.assertTrue(all(np.all(v[~m]==0.) for v,m in zip(u,flow.free)))
            self.assertGreater((theta-90)*(centroid(g,a)-centroid(g,a0)),0)
            self.assertLess(abs((g.vol*(a-a0)).sum()),1.e-17)

    def test_invalid_models(self):
        g,H=support(self.k,24,'sphere')
        for theta in (0,-2,180,181,np.nan):
            with self.assertRaises(ValueError):
                WallAngle(g,theta)
        wet=WallAngle(g,90.)
        for d,sigma in ((g,0.),(support(self.k,24,'plane')[0],SIGMA)):
            with self.assertRaises(ValueError):
                ClosedTwoPhase(d,self.pr,FLUID,[0,0,0],sigma=sigma,wetting=wet)
        self.assertTrue(all(not f.any() for f in wet.curvature(np.zeros(g.shape))))
        a=drop(g,H,'sphere',90.)
        a[0,-1,0]=.5
        with self.assertRaisesRegex(ValueError,'external box'):
            wet.curvature(a)


if __name__=='__main__':
    unittest.main()
