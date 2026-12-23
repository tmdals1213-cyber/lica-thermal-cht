"""Strictly damped Newton-Krylov with adaptive mass-flow continuation.

Every accepted iteration decreases the infinity norm. Inadmissible trial
states are rejected; failure never forces a full Newton step. The native
momentum operator and physical acceptance thresholds are unchanged.
"""
from pathlib import Path
import json
import numpy as np
try:
    from scipy.optimize import KrylovJacobian
except ImportError:
    from scipy.optimize.nonlin import KrylovJacobian
from .gyroid_ibm import ProjectionFailure


class StageFailure(RuntimeError):pass


def damped_root(function,initial,callback,maxiter=100,inner_m=80,rdiff=1e-5,tolerance=1e-7):
    x=np.asarray(initial).copy();f=function(x);history=[]
    jac=KrylovJacobian(rdiff=rdiff,method='lgmres',inner_maxiter=inner_m,inner_inner_m=inner_m,outer_k=10)
    jac.setup(x,f,function)
    for iteration in range(maxiter):
        norm=float(np.max(abs(f)))
        if norm<=tolerance:return x,history
        accepted=False;last_error=None
        for forcing in (.01,.001):
            try:dx=-jac.solve(f,tol=forcing)
            except (ProjectionFailure,FloatingPointError) as exc:raise StageFailure('Jacobian trial rejected: '+str(exc)) from exc
            if not np.isfinite(dx).all():raise StageFailure('Nonfinite Newton direction')
            # Limit initial step size; backtracking still uses the real native
            # residual, rather than clipping velocity or changing the equation.
            alpha=min(1.,2*max(1.,float(np.max(abs(x))))/max(float(np.max(abs(dx))),1e-30))
            for trial in range(19):
                try:
                    candidate=x+alpha*dx;value=function(candidate);newnorm=float(np.max(abs(value)))
                    if np.isfinite(value).all() and (newnorm<=tolerance or newnorm<=(1-1e-4*alpha)*norm):
                        accepted=True;break
                except (ProjectionFailure,FloatingPointError) as exc:last_error=str(exc)
                alpha*=.5
            if accepted:break
        if not accepted:raise StageFailure('No admissible residual-decreasing Newton step'+(': '+last_error if last_error else ''))
        record=dict(nonlinear_residual=newnorm,previous_residual=norm,newton_step_scale=alpha,backtracks=trial,forcing_tolerance=forcing)
        x=candidate;f=value;history.append(record);callback(x,f,record);jac.update(x,f)
        if len(history)>=6 and newnorm>tolerance and newnorm/history[-6]['nonlinear_residual']>.99:
            raise StageFailure('Newton residual stagnation; reduce continuation increment')
    if np.max(abs(f))>tolerance:raise StageFailure('Strict Newton stage iteration limit reached')
    return x,history


def solve(native,project,initial,dt,callback,maxiter=100,checkpoint_path=None,resume=False,stop_requested=None,
          krylov_inner_m=80,krylov_rdiff=1e-5,seed_checkpoint=None):
    if seed_checkpoint and resume:raise ValueError('Choose an independent initial guess or resume')
    target=project.mass_flow;scale=project.inlet_speed;evaluations=0;last=None;history=[];attempts=0
    accepted_fraction=0.;increment=.01;x=project.pack(initial)[project.free]/scale
    identity=dict(method='strict_newton_adaptive_v1',target_mass=target,dt=dt,free_dofs=len(x),topology=project.audit['ghost_topology_sha256'])
    def save():
        if checkpoint_path:
            path=Path(checkpoint_path);temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as f:np.savez_compressed(f,x=x,accepted_fraction=accepted_fraction,increment=increment,
                attempts=attempts,evaluations=evaluations,identity=json.dumps(identity),history=json.dumps(history))
            temporary.replace(path)
    if resume and checkpoint_path and Path(checkpoint_path).exists():
        with np.load(checkpoint_path,allow_pickle=False) as z:
            if json.loads(str(z['identity']))!=identity:raise ValueError('Adaptive checkpoint identity differs')
            x=z['x'].copy();accepted_fraction=float(z['accepted_fraction']);increment=float(z['increment'])
            attempts=int(z['attempts']);evaluations=int(z['evaluations']);history=json.loads(str(z['history']))
    def residual(v):
        nonlocal evaluations,last
        native.call('reset');faces=project.unpack(project.E@(v*scale)+project.constant)
        for stage in (1,2,3):
            predicted,stage_dt=native.call('stage',dt,stage,faces);faces,flux,pressure,audit=project.project(predicted,stage_dt)
        value=project.pack(faces)[project.free]/scale-v
        if not np.isfinite(value).all():raise FloatingPointError('Nonfinite native residual')
        evaluations+=1;last=(faces,flux,pressure,audit);return value
    if seed_checkpoint:
        # A new solve with different linear Krylov controls. Never reuse a failed
        # Newton iterate, previous residual, or prior thermal result as accepted.
        with np.load(seed_checkpoint,allow_pickle=False) as z:
            if json.loads(str(z['identity']))!=identity:raise ValueError('Initial guess operator differs')
            accepted_fraction=float(z['accepted_fraction']);guess=z['x'].copy()
        if not 0<accepted_fraction<=1. or guess.shape!=x.shape or not np.isfinite(guess).all():raise ValueError('Bad adaptive initial state')
        project.set_mass_flow(target*accepted_fraction);scale=project.inlet_speed
        check=float(np.max(abs(residual(guess))))
        if not np.isfinite(check) or check>1e-7:raise ValueError('Initial state fails new native residual check')
        x=guess;increment=min(.02,1.-accepted_fraction)
        callback(dict(event='rechecked_start',flow_fraction=accepted_fraction,nonlinear_residual=check,iteration=0,native_residual_evaluations=evaluations))
        save()
    while accepted_fraction<1.:
        attempts+=1
        if attempts>64:raise RuntimeError('Adaptive continuation attempt limit reached')
        factor=min(1.,accepted_fraction+increment);project.set_mass_flow(target*factor);scale=project.inlet_speed
        def notify(v,f,record):
            item=dict(record,iteration=len(history)+1,native_residual_evaluations=evaluations,
                      max_free_velocity_m_s=float(np.max(abs(v))*scale),flow_fraction=factor,event='accepted_newton_step')
            history.append(item);callback(item)
            if stop_requested and stop_requested():save();raise RuntimeError('Checkpoint stop requested; last converged continuation stage saved')
        try:
            answer,stage_history=damped_root(residual,x,notify,maxiter=maxiter,inner_m=krylov_inner_m,rdiff=krylov_rdiff)
        except (StageFailure,ProjectionFailure) as exc:
            increment*=.5;save()
            callback(dict(event='continuation_rejected',flow_fraction=factor,last_converged_fraction=accepted_fraction,
                          next_flow_increment=increment,reason=str(exc),native_residual_evaluations=evaluations))
            if increment<1e-4:raise RuntimeError('Adaptive flow increment exhausted: '+str(exc)) from exc
            continue
        x=answer;accepted_fraction=factor
        increment=min(.2,increment*(1.6 if len(stage_history)<=8 else 1.2 if len(stage_history)<=20 else .8));save()
    project.set_mass_flow(target);scale=project.inlet_speed;final=residual(x)
    if np.max(abs(final))>1e-7:raise RuntimeError('Independent final native steady residual failed')
    faces,flux,pressure,audit=last
    return faces,flux,pressure,history,dict(audit,nonlinear_residual=float(np.max(abs(final))),native_residual_evaluations=evaluations,
        method='Strict damped Newton-Krylov with adaptive mass-flow continuation on native map',
        continuation_attempts=attempts,time_scope='Steady solve; map dt is not elapsed physical time')
