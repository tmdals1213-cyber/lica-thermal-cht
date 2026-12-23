"""Advance the LICA vented fixed-grid solver over an exact physical interval."""
from math import fsum, isfinite
import numpy as np


def advance_interval(solver,state,duration_s,*,step,ceiling_s=None,external_W=None,
                     max_expansion_fraction=.25,max_retries=8,max_steps=4096,observe=None):
    """Sum accepted substeps only. Keep the VOF sweep index across restarts.

    A solver trial rejected by advance_limited has no time or budget entry.
    Heat input is constant in time and measured in W per cell. An optional
    read-only observer receives (old, new, accepted_step_index, step_log).
    When a step is rejected several times, retain its reduced upper bound
    for the next step. Allow a factor of two growth after a clean step.
    """
    if ceiling_s is None:
        ceiling_s=duration_s
    if (not isfinite(duration_s) or duration_s<=0. or not isfinite(ceiling_s) or ceiling_s<=0.
            or type(step) is not int or step<0 or type(max_steps) is not int or max_steps<1):
        raise ValueError('Invalid duration or step budget')
    p=solver.prop
    f=solver.fluid
    g=solver.g
    def stores(a):
        liq=g.vol*f.rho_l*a.alpha
        gas=g.vol*f.rho_g*(1.-a.alpha)
        return liq,gas*a.vapor,(p.cp_l*liq+p.cp_g*gas)*(a.temperature-p.reference_K)
    initial=stores(state)
    source_W=0. if external_W is None else float(np.sum(external_W,dtype=float))
    dt_limit=ceiling_s
    accepted=[]
    elapsed=correction=0.
    while elapsed<duration_s:
        if len(accepted)>=max_steps:
            raise RuntimeError('Phase interval exceeds accepted step budget')
        remaining=duration_s-elapsed
        attempt=min(dt_limit,remaining)
        idx=step+len(accepted)
        new,pressure,row=solver.advance_limited(state,attempt,step=idx,external_W=external_W,
                max_expansion_fraction=max_expansion_fraction,max_retries=max_retries)
        dt=float(row['accepted_dt_s'])
        if not 0.<dt<=attempt or elapsed+dt==elapsed:
            raise RuntimeError('No valid physical-time progress')
        if observe is not None:
            observe(state,new,idx,row)
        accepted.append(row)
        state=new
        dt_limit=min(ceiling_s,dt if row['phase_retries'] else 2.*dt)
        y=dt-correction
        total=elapsed+y
        correction=(total-elapsed)-y
        elapsed=total
        if dt==remaining or abs(duration_s-elapsed)<=4.*np.spacing(duration_s):
            break
    summed=lambda key:fsum(r[key] for r in accepted)
    actual=summed('accepted_dt_s')
    if abs(actual-duration_s)>8.*np.spacing(duration_s):
        raise RuntimeError('Failed physical time accounting')
    dl,dv,de=[float(np.sum(end-start)) for start,end in zip(initial,stores(state))]
    dm=summed('transfer_kg')
    vapor=dv+summed('vapor_out_kg')
    sensible=de+summed('sensible_out_J')-source_W*actual
    latent=summed('latent_J')
    return state,pressure,dict(duration_s=actual,next_step=step+len(accepted),
        accepted_steps=len(accepted),retries=sum(r['phase_retries'] for r in accepted),
        dt_s=[r['accepted_dt_s'] for r in accepted],transfer_kg=dm,latent_J=latent,
        vapor_out_kg=summed('vapor_out_kg'),sensible_out_J=summed('sensible_out_J'),
        heat_input_J=source_W*actual,water_kg=dl+vapor,liquid_kg=dl-dm,
        vapor_kg=vapor+dm,energy_J=sensible+p.latent*vapor,
        latent_defect_J=latent-p.latent*dm,sensible_defect_J=sensible-latent)
