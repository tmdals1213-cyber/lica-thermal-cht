"""Run the existing phase initialization fixture with instrumented vapor rows."""
import importlib.util
from functools import partial
from lica_thermal.gas_layer import MODES,PlanarLayer,strip_budget
from . import phase_initial_probe as base


def replay(objects,*,mode='reference',upper=.125,frac=.06,steps=1,duration=.0001,
           width=.001,liquid_K=282.,rh=.8):
    if mode not in MODES or type(steps) is not int or steps<=0:
        raise ValueError('Invalid gas-layer replay')
    # Each instance has its own globals. No change to imported solver
    # classes, cached trial modules, stored sources or written datasets.
    cls,load=base._operators()
    mod=load('vof_phase')
    mod.band_geometry=partial(mod.band_geometry,upper=upper)
    links=mod.links
    scalar=mod.implicit_scalar
    solve=mod.spsolve
    history=[]
    layer=last=None

    def supported(g,gas):
        nonlocal layer
        layer=PlanarLayer(g,gas,1)
        return links(g,gas)

    def capture(y0,m0,m1,fg,gasdiff,boundary,load_K,sink,*,second=None):
        nonlocal last
        if second is not None:
            return scalar(y0,m0,m1,fg,gasdiff,boundary,load_K,sink,second=second)
        diff=layer.coefficient(gasdiff,mode,rho_D_dt)
        if mode=='pooled':
            mod.spsolve=layer.pool
        try:
            y1,out=scalar(y0,m0,m1,fg,diff,boundary,load_K,sink)
        finally:
            mod.spsolve=solve
        last=strip_budget(layer,y0,m0,m1,fg,diff,load_K,sink,y1)
        return y1,out

    class Metered(mod.VentedPhaseChange):
        def advance(self,state,dt,**kwargs):
            nonlocal last,layer,rho_D_dt
            last=layer=None
            rho_D_dt=dt*self.fluid.rho_g*self.prop.diffusivity
            result=super().advance(state,dt,**kwargs)
            if last is None:
                raise RuntimeError('Vapor solve was not recorded')
            last['transfer_kg']=result[-1]['transfer_kg']
            last['interface_area_m2']=float(layer.area.sum())
            history.append(last)
            return result

    rho_D_dt=None
    mod.VentedPhaseChange=Metered
    mod.links=supported
    mod.implicit_scalar=capture
    spec=importlib.util.spec_from_file_location('tools.vof_checks._isolated_layer',base.__file__)
    probe=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.operators=lambda upper:(cls,mod)
    row=probe.run(objects,side='liquid',frac=frac,upper=upper,width=width,liquid_K=liquid_K,
                  rh=rh,steps=steps,duration=duration)
    if len(history)!=steps:
        raise RuntimeError('Unexpected time history')
    totals={name:{k:float(sum(r[name][k] for r in history)) for k in history[0][name]}
            for name in ('strip','bulk')}
    maxima=dict(pair_residual_kg=max(abs(r['strip']['residual']+r['bulk']['residual'])
                                     for r in history),
                strip_residual_kg=max(abs(r['strip']['residual']) for r in history),
                contrast=max(r['peak_contrast'] for r in history))
    dm=sum(r['transfer_kg'] for r in history)
    common=sum(r['common_Y_kg'] for r in history)
    sampling=sum(r['sampling_kg'] for r in history)
    area=history[0]['interface_area_m2']
    row.update(mode=mode,totals_kg=totals,maxima=maxima,
               common_flux=common/(duration*area),sampling_flux=sampling/(duration*area),
               target_minus_transfer_kg=float(common+sampling-dm),
               initial_strip_capacity_kg=history[0]['strip_capacity_kg'],
               summed_link_kg=sum(r['link_kg'] for r in history),history=history)
    return row
