"""Join the face-front test to the progressive face / PLIC stencil."""
import unittest
import numpy as np
from .stage_junction_band import trial, original
from .phase_initial_probe import fixture, setup, initial_state
from .stage_junction import candidate


def prepare(obj, mod, kind, side, frac, width=.001, rh=.8):
    p,a=setup(obj,.125,'gas',0.,282.,rh,width)
    if not isinstance(p.flow,mod.ClosedTwoPhase):
        raise TypeError('Expected the scaled pressure projection')
    pc=mod.VentedPhaseChange(p.flow,p.prop)
    a[0,2,:]=0.
    if kind=='ridge':
        a[2,2,:]=0.
    elif kind!='step':
        raise ValueError(kind)
    face=mod.FaceFront(pc.g,a)
    if side=='gas':
        a.flat[face.r]=frac
    elif side=='liquid':
        a.flat[face.l]=1.-frac
    else:
        raise ValueError(side)
    return pc,a


def split(pc,a,mod):
    face,area,gap=mod.band_geometry(pc.flow,a,mod.FaceFront,mod._plic_area)
    return float(face.area.sum()),float(area.sum())


def trace(obj,mod,kind,side,frac,t,rh,steps,width=.001):
    pc,a=prepare(obj,mod,kind,side,frac,width,rh)
    z=initial_state(pc,a,t,298.15)
    f,s,g=pc.fluid,pc.prop,pc.g
    def totals(z):
        liq=g.vol*f.rho_l*z.alpha
        gas=g.vol*f.rho_g*(1.-z.alpha)
        return liq,gas*z.vapor,(liq*s.cp_l+gas*s.cp_g)*(z.temperature-s.reference_K)
    start=totals(z)
    duration=.00016
    dt=duration/steps
    # Compare on a fixed footprint, even if the reconstructed area moves.
    reference=g.areas[1][:,3,:].sum()
    mass=vent=heat=0.
    areas=[]
    faces=[]
    for i in range(steps):
        z,_,r=pc.advance(z,dt,step=i)
        if not (np.isfinite([z.alpha,z.temperature,z.vapor]).all()
                and 0<=z.alpha.min()<=z.alpha.max()<=1 and 0<=z.vapor.min()<=z.vapor.max()<=1):
            raise AssertionError('Invalid state')
        vent+=r['vapor_out_kg']
        heat+=r['sensible_out_J']
        mass+=r['transfer_kg']
        areas.append(r['area_m2'])
        faces.append(r['face_area_m2'])
    dl,dv,de=[float((b-a).sum()) for a,b in zip(start,totals(z))]
    return dict(steps=steps,duration_s=duration,footprint_m2=float(reference),area_m2=areas,
                face_m2=faces,flux_per_footprint_kg_m2_s=float(mass/(duration*reference)),
                water_kg=dl+dv+vent,liquid_kg=dl-mass,energy_J=de+heat+s.latent*(dv+vent))


class CombinedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=fixture()
        cls.m=trial()

    def test_switch_endpoints(self):
        for kind in ('step','ridge'):
            for side in ('liquid','gas'):
                for width in (.001,.0016):
                    pc,a=prepare(self.obj,self.m,kind,side,0.,width)
                    expected=9.e-6+(3 if kind=='step' else 6)*.001*width
                    for frac in (0.,1.e-8,1.e-4,.01,.06,.125,.15):
                        pc,a=prepare(self.obj,self.m,kind,side,frac,width)
                        face,area=split(pc,a,self.m)
                        r=np.clip((frac-1.e-4)/(.125-1.e-4),0.,1.)
                        use=r*r*(3.-2.*r)
                        raw=self.m._plic_area(pc.flow,a,np.zeros_like(a,bool)).sum()
                        self.assertAlmostEqual(face,expected*(1.-use),15)
                        self.assertAlmostEqual(area,raw*use,15)
                        self.assertAlmostEqual(self.m.interface_area(pc.flow,a).sum(),face+area,15)

    def test_shared_cell_with_different_weights(self):
        pc,a=prepare(self.obj,self.m,'ridge','liquid',.015)
        a[0,2,:]=.02
        a[2,2,:]=.08
        f,area,_=self.m.band_geometry(pc.flow,a,self.m.FaceFront,self.m._plic_area)
        center=np.ravel_multi_index((1,2,1),a.shape)
        weights=f.area[f.l==center]/1.e-6
        self.assertEqual(len(np.unique(weights)),3)
        raw=self.m._plic_area(pc.flow,a,np.zeros_like(a,bool))
        self.assertGreater(raw.flat[center],0.)
        self.assertAlmostEqual(area.flat[center]/raw.flat[center],1.-max(weights),12)
        # Reverse the ordering of the two side branches.
        mirrored=self.m.interface_area(pc.flow,a[::-1].copy())[::-1]
        np.testing.assert_allclose(mirrored,self.m.interface_area(pc.flow,a),atol=2.e-15,rtol=1.e-8)

    def test_unequal_threshold_crossings(self):
        pc,a=prepare(self.obj,self.m,'ridge','liquid',.00005)
        a[2,2,:]=.07
        for cutoff in (1.e-4,.125):
            values=[]
            for dx in (-1.e-8,0.,1.e-8):
                a[0,2,:]=cutoff-.00005+dx
                values.append(self.m.interface_area(pc.flow,a))
            self.assertLess(np.abs(values[0]-values[2]).sum(),1.e-10)

    def test_original_still_separate_and_abrupt(self):
        pc,a=prepare(self.obj,self.m,'ridge','gas',1.e-4-1.e-8)
        _,b=prepare(self.obj,self.m,'ridge','gas',1.e-4+1.e-8)
        old=candidate()
        self.assertIsNot(self.m.FaceFront,original.FaceFront)
        def change(m):
            return abs(m.interface_area(pc.flow,a).sum()-m.interface_area(pc.flow,b).sum())
        self.assertGreater(change(old),1.e-6)
        self.assertLess(change(self.m),1.e-12)

    def test_conservation_during_partial_handoff(self):
        for t,rh,sg in [(282.,.8,1.),(298.15,.3,-1.),(298.15,1.,0.)]:
            for side in ('liquid','gas'):
                r=trace(self.obj,self.m,'ridge',side,.06,t,rh,4)
                self.assertLess(abs(r['water_kg']),1.e-17)
                self.assertLess(abs(r['liquid_kg']),1.e-17)
                self.assertLess(abs(r['energy_J']),1.e-11)
                self.assertTrue(all(0.<x<y for x,y in zip(r['face_m2'],r['area_m2'])))
                self.assertAlmostEqual(np.sign(r['flux_per_footprint_kg_m2_s']),sg)
