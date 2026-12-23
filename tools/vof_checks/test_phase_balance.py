"""Simultaneous opposing phase transfer, independent local checks and density EOS."""
import unittest
from types import SimpleNamespace
from dataclasses import replace
import numpy as np

from lica_thermal.density_law import DensityTable
from lica_thermal.physical_cht import PhysicalCHT
from lica_thermal.phase_balance import local_balance
from lica_thermal.wet_surface import vapor_fraction
from .phase_initial_probe import setup,fixture,initial_state
from .test_junction_band import prepare,trial

DEFECTS=('liquid_kg','gas_kg','mixture_kg','vapor_kg','sensible_J')


def start(obj,side,reverse=False):
    pc,a=prepare(obj,trial(),'ridge','liquid',.015)
    a[0,2,:]=.02
    a[2,2,:]=.08
    if side=='gas':
        a[1,2,:]=.96
    elif side!='liquid':
        raise ValueError(side)
    if reverse:
        a=a[::-1].copy()
    y=np.full(a.shape,pc.inlet)
    i=2 if reverse else 0
    t=np.full(a.shape,282.)
    if side=='gas':
        t[i,1,:]=305.
    else:
        y[i,2,:]=vapor_fraction(298.15,.15,pc.prop.pressure_Pa)
    return pc,initial_state(pc,a,t,298.15,vapor=y)


def signed_history(obj,side,n,reverse=False):
    pc,z=start(obj,side,reverse)
    idx=(1 if side=='liquid' else 2 if reverse else 0,2,1)
    loc=np.ravel_multi_index(idx,pc.g.shape)
    dt=.00016/n
    heat=np.zeros(pc.g.shape)
    heat[1,1,1]=.002
    lo=z
    maxima={k:0. for k in DEFECTS}
    records=[]
    total_in=total_out=outgas=outheat=0.
    for step in range(n):
        new,_,log=pc.advance(z,dt,step=step,external_W=heat)
        x=local_balance(pc,z,new,dt,step=step,operators=trial(),external_W=heat)
        for name in DEFECTS:
            maxima[name]=max(maxima[name],float(np.abs(x[name]).max()))
        signs=x['face_transfer_kg'][x[side+'_index']==loc]
        if not (min(signs)<0.<max(signs)):
            raise AssertionError('No simultaneous opposite transfer')
        dm=np.r_[x['face_transfer_kg'],x['cell_transfer_kg'].ravel()]
        if abs(dm.sum()-log['transfer_kg'])>1.05*log['transfer_iteration_defect_kg']+1.e-26:
            raise AssertionError('Reconstructed transfer exceeds iteration tolerance')
        total_in+=float(dm[dm>0.].sum())
        total_out-=float(dm[dm<0.].sum())
        outgas+=log['vapor_out_kg']
        outheat+=log['sensible_out_J']
        records.append(dict(signed_kg=signs.tolist(),latent_J=float(x['latent_source_J'][idx]),
                            temperature_K=float(new.temperature[idx]),density_kg_m3=float(x['density_kg_m3'][idx])))
        z=new
    def stores(a):
        l=pc.g.vol*pc.fluid.rho_l*a.alpha
        b=pc.g.vol*pc.fluid.rho_g*(1.-a.alpha)
        return l,b*a.vapor,(l*pc.prop.cp_l+b*pc.prop.cp_g)*(a.temperature-pc.prop.reference_K)
    dl,dv,de=[float((b-a).sum()) for a,b in zip(stores(lo),stores(z))]
    return dict(side=side,reverse=reverse,steps=n,duration_s=n*dt,center=idx,history=records,
                condensed_kg=total_in,evaporated_kg=total_out,net_kg=total_in-total_out,
                defects=maxima,water_kg=dl+dv+outgas,
                energy_J=float(de+outheat+pc.prop.latent*(dv+outgas)-heat.sum()*dt*n))


class PhaseBalanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=fixture()

    def test_shared_opposite_transfers(self):
        for side in ('liquid','gas'):
            r=signed_history(self.obj,side,4)
            self.assertLess(abs(r['water_kg']),1.e-17)
            self.assertLess(abs(r['energy_J']),1.e-11)
            for k,v in r['defects'].items():
                self.assertLess(v,1.e-13 if k.endswith('_J') else 1.e-19)

    def test_reflection(self):
        for side in ('liquid','gas'):
            a,b=(signed_history(self.obj,side,4,flip) for flip in (False,True))
            for k in ('condensed_kg','evaporated_kg'):
                np.testing.assert_allclose(a[k],b[k],rtol=1.e-6,atol=1.e-22)

    def test_detect_local_error_with_zero_global_change(self):
        pc,z=start(self.obj,'liquid')
        new,_,_=pc.advance(z,1.e-5,step=0)
        bad=replace(new,temperature=new.temperature.copy())
        # Transfer heat between two full-liquid cells away from the interface.
        bad.temperature[0,0,1]+=.1
        bad.temperature[2,0,1]-=.1
        e=local_balance(pc,z,bad,1.e-5,step=0,operators=trial())['sensible_J']
        self.assertGreater(np.abs(e).max(),1.e-4)
        self.assertLess(abs(e.sum()),1.e-11)

    def test_unmodified_solver_and_heat_source(self):
        pc,a=setup(self.obj,None,'gas',0.,282.,.8)
        z=initial_state(pc,a,282.,298.15)
        power=np.zeros_like(a)
        power[1,1,1]=.03
        new,_,_=pc.advance(z,1.e-5,step=0,external_W=power)
        r=local_balance(pc,z,new,1.e-5,step=0,external_W=power)
        for name in DEFECTS:
            self.assertLess(abs(r[name]).max(),1.e-13 if name.endswith('_J') else 1.e-19)
        with self.assertRaises(TypeError):
            local_balance(pc,z,new,1.e-5,step=0,operators=trial())


class DensityLawTests(unittest.TestCase):
    def test_bounds_and_piecewise_interpolation(self):
        t=[290.,300.,320.]
        table=DensityTable(t,[999.,1000.,990.],101325.)
        t[0]=1.
        np.testing.assert_allclose(table([290.,295.,300.,305.,320.]),[999.,999.5,1000.,997.5,990.])
        for v in (289.,321.,np.nan):
            with self.assertRaises(ValueError):
                table(v)

    def test_bad_data(self):
        for t,d,p in [([1,1],[1,2],1),([2,1],[2,1],1),([1],[1],1),([1,2],[1],1),
                      ([1,2],[1,0],1),([1,2],[1,2],0),([1,2],[1,np.inf],1)]:
            with self.assertRaises(ValueError):
                DensityTable(t,d,p)

    def test_inlet_reference_and_solid_mask(self):
        m=SimpleNamespace(boundaries=[dict(key='xmin',spec=dict(type='advective',inflow_K=305.))],
                          shape=(2,1,1),fluid=np.array([True,False]),rhocp=np.array([20.,50.]))
        table=DensityTable((300.,310.),(3.,1.),101325.)
        energy=SimpleNamespace(cp=10.,periodic=(False,False,True))
        def make(rho,p=101325.):
            return PhysicalCHT(m,SimpleNamespace(rho=rho),None,energy,p0=p,density_table=table)
        for rho,p in ((1.,101325.),(2.,100000.)):
            with self.assertRaises(ValueError):
                make(rho,p)
        eng=make(2.)
        self.assertEqual(eng.reference_density,2.)
        # The solid is hotter than the fluid table's upper limit.
        actual=eng._fluid_density([307.5,520.],m.fluid.reshape(m.shape))
        np.testing.assert_allclose(actual,[1.5])
