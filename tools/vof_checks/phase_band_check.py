"""Isolated regression of a proposed interface stencil. Original files stay intact."""
import argparse,difflib,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
from lica_thermal import vof_phase as ref
from lica_thermal.vof import PLIC,GeometricVOF
from lica_thermal.vof_flow import ClosedTwoPhase
from lica_thermal.moving_mass import MovingMassProjection
from .two_phase import FLUID

# Planar heat, jump and vapor options default off for isolated face/band trials.
SOURCE_SHA='5556c3f232afee8a28cc424806fb912d4de46de89f20ed2137a29686e77281bf'
def trial_flow(out):
    from lica_thermal import vof_flow
    path=Path(vof_flow.__file__)
    digest='8b94ed1dfba47039c93199a3f6325930b783b9dbee4aa7408b72b2c05f101ae4'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Unexpected projection source revision')
    base=path.read_text(encoding='utf8')
    # Rescale only the linear correction RHS by an exact power of two.
    # Undo it on pressure and all three fluxes. No tolerance changes.
    revised=base.replace('            rhs=(err-avg)*(ref*dt)', '''            scale=1.
            if self.scale_pressure_corrections:
                raise ValueError('Choose either isolated or integrated pressure scaling')
            if attempt:
                exponent=int(np.frexp(initial)[1])-int(np.frexp(np.max(abs(err)))[1])
                scale=np.ldexp(1.,min(500,max(0,exponent)))
            rhs=((err-avg)*scale)*(ref*dt)''')
    revised=revised.replace('            pressure+=p\n','            pressure+=p/scale\n')
    revised=revised.replace('q=[f+v/(ref*dt) for f,v in zip(q,z)]',
                            'q=[f+(v/scale)/(ref*dt) for f,v in zip(q,z)]')
    if 'p/scale' not in revised or '(v/scale)' not in revised:
        raise RuntimeError('Missing inverse scaling')
    name='lica_thermal/vof_flow.py'
    diff=''.join(difflib.unified_diff(base.splitlines(True),revised.splitlines(True),
                                       'a/'+name,'b/'+name))
    (out/'projection.diff').write_text(diff,encoding='utf8',newline='\n')
    target=out/'vof_flow_candidate.py'
    target.write_text(revised,encoding='utf8',newline='\n')
    spec=importlib.util.spec_from_file_location('lica_thermal._flow_trial',target)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod.ClosedTwoPhase


def stage(out):
    path=Path(ref.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise RuntimeError("Base revision changed. Review the patch before replay.")
    old=path.read_text(encoding='utf8')
    s=old
    def edit(before,after):
        nonlocal s
        if s.count(before)!=1:
            raise ValueError(before)
        s=s.replace(before,after)
    edit('from .vof_wetting import plane,unit',
         'from .vof_wetting import plane,unit\nfrom .vof_phase_band import band_geometry')
    edit('    face=FaceFront(flow.grid,a)\n    return _plic_area(flow,a,face.owned)+face.scatter(face.area)',
         '    face,area,_=band_geometry(flow,a,FaceFront,_plic_area)\n    return area+face.scatter(face.area)')
    edit('def _plic_area(flow,a,omit):','def _plic_area(flow,a,omit,*,normal_out=None):')
    edit('    delta=np.minimum(1.e-5,','    if normal_out is not None:\n        normal_out[selected]=n\n    delta=np.minimum(1.e-5,')
    edit('        front=FaceFront(g,adv)\n        area=_plic_area(f,adv,front.owned)',
         '        front,area,film_gap=band_geometry(f,adv,FaceFront,_plic_area)')
    edit('K=dt*rg*s.diffusivity*area/(.5*g.dx.min())','K=dt*rg*s.diffusivity*area/film_gap')
    file='lica_thermal/vof_phase.py'
    patch=''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),'a/'+file,'b/'+file))
    out.mkdir(parents=True,exist_ok=False)
    (out/'candidate.diff').write_text(patch,encoding='utf8',newline='\n')
    staged=out/'vof_phase_candidate.py'
    staged.write_text(s,encoding='utf8',newline='\n')
    spec=importlib.util.spec_from_file_location('lica_thermal._band_trial',staged)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    mod.ClosedTwoPhase=trial_flow(out)
    return mod

def run(mod,k,pr,width,side,frac,dt,T,rh,steps=1):
    g=GeometricVOF(k,(3,6,3),np.array([.001,width,.001]))
    f=getattr(mod,'ClosedTwoPhase',ClosedTwoPhase)(g,pr,FLUID,[0,0,0])
    pc=mod.VentedPhaseChange(f,mod.AirWater(298.15,rh))
    a=np.zeros(g.shape)
    a[:,:3]=1.
    if side=='gas':
        a[:,3,:]=frac
    else:
        a[:,2,:]=1.-frac
    z=mod.ThermoState(a,f.zeros(),f.zeros(),np.where(a>.5,T,298.15),np.full_like(a,pc.inlet))
    area=float(g.areas[1][:,3,:].sum())
    error=0.
    water=energy=dm=0.
    passes=0
    for i in range(steps):
        z,p,r=pc.advance(z,dt,step=i)
        passes=max(passes,r['passes'])
        dm+=r["transfer_kg"]
        water+=r["vapor_out_kg"]
        energy+=r['energy_defect_J']
        error=max(error,abs(r['area_m2']/area-1.))
    mliq=float(((z.alpha-a)*g.vol).sum()*FLUID.rho_l)
    mvap=float((g.vol*((1.-z.alpha)*z.vapor-(1.-a)*pc.inlet)).sum()*FLUID.rho_g)
    return dict(flux=dm/(dt*area*steps),max_passes=passes,area_relative=error,water_kg=water+mliq+mvap,
                energy_J=energy,liquid_defect_kg=mliq-dm,source_kg=dm)

def limits(k,pr,mod):
    rows=[]
    for width in (.001,.002):
        for side in ('gas','liquid'):
            for T,rh in ((298.15,.3),(282.,.8)):
                for frac in (9.999e-5,1.0001e-4):
                    row=dict(width=width,side=side,T=T,rh=rh,frac=frac)
                    try:
                        row.update(run(mod,k,pr,width,side,frac,1.e-4,T,rh))
                    except (ValueError,RuntimeError) as e:
                        if mod is not ref:raise
                        row['error']=str(e)
                    rows.append(row)
    return rows

def tests(k,pr,mod):
    results=[]
    for d in range(3):
        for sign in (-1,1):
            grid=GeometricVOF(k,(5,5,5),np.array([.001,.002,.003]))
            f=ClosedTwoPhase(grid,pr,FLUID,[0,0,0])
            for frac in (0.,.00009999,.00010001,.0625,.124999,.125001,.25):
                u=sign*(np.indices(grid.shape)[d]-2)
                a=np.where(u<0,1.,np.where(u==0,frac,0.))
                front,area,gap=mod.band_geometry(f,a,mod.FaceFront,mod._plic_area)
                g=np.sum(front.area/front.gap)+np.sum(area/gap)
                A=np.take(grid.areas[d],1,axis=d).sum()
                results.append(abs(float(g/(2*A/grid.dx[d])-1.)))
    return results

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out
    mod=stage(out)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    res=dict(axes=tests(k,pr,mod),base=limits(k,pr,ref),trial=limits(k,pr,mod),timesteps=[])
    for side in ('gas','liquid'):
        for T,rh in ((298.15,.3),(282.,.8)):
            for n in (1,2,4,8):
                res['timesteps'].append(dict(steps=n,side=side,T=T,
                    **run(mod,k,pr,.001,side,.00010001,.0002/n,T,rh,n)))
    (out/'switch.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    for group in ('base','trial'):
        vals=res[group]
        for a,b in zip(vals[::2],vals[1::2]):
            print(group,a['width'],a['side'],a['T'],a.get('flux',a.get('error')),b.get('flux',b.get('error')))
    for r in res['timesteps']:print('dt',r['side'],r['T'],r['steps'],r['flux'])
    print('max axis error',max(res['axes']))
    for key in ('area_relative','liquid_defect_kg','water_kg','energy_J'):
        print(key,max(abs(q[key]) for q in res['trial']+res['timesteps']))

if __name__=='__main__':
    main()
