"""Matrix-free Newton--Krylov solution of the native projected steady map.

Each residual evaluation executes the original native 3-stage predictor and
the surface/physical-mass projection. This is a steady fixed-point solve, not
a physical transient and not a surrogate of the momentum operator.
"""
import numpy as np
import json
from pathlib import Path
from scipy.optimize import newton_krylov


def solve(native,project,initial,dt,callback,maxiter=100,checkpoint_path=None,resume=False,stop_requested=None,
          krylov_inner_m=80,krylov_rdiff=1e-3,seed_checkpoint=None):
    if krylov_inner_m<1 or krylov_rdiff<=0:raise ValueError('Invalid Newton-Krylov controls')
    if seed_checkpoint and resume:raise ValueError('Seed and exact resume are distinct operations')
    scale=project.inlet_speed;history=[];evaluations=0;last=None
    def residual(x):
        nonlocal evaluations,last
        native.call('reset');faces=project.unpack(project.E@(np.asarray(x)*scale)+project.constant)
        for stage in (1,2,3):
            predictor,stage_dt=native.call('stage',dt,stage,faces)
            faces,flux,pressure,audit=project.project(predictor,stage_dt)
        value=project.pack(faces)[project.free]/scale-np.asarray(x)
        if not np.isfinite(value).all():raise FloatingPointError('Nonfinite native nonlinear residual')
        evaluations+=1;last=(faces,flux,pressure,audit)
        return value
    def notify(x,f):
        history.append(dict(iteration=len(history)+1,native_residual_evaluations=evaluations,
            nonlinear_residual=float(np.max(abs(f))),max_free_velocity_m_s=float(np.max(abs(x))*scale)))
        callback(history[-1])
    initial_x=project.pack(initial)[project.free]/scale
    # Reynolds-number continuation solves the SAME final requested case.
    # Each intermediate rate is recorded, never reported as the target result.
    target_mass=project.mass_flow;target_speed=project.inlet_speed
    answer=initial_x;factors=(.01,.05,.15,.4,1.);start_stage=0;stage_iterations=0
    identity=dict(target_mass=target_mass,dt=dt,free_dofs=len(answer),topology=project.audit.get('ghost_topology_sha256'))
    restart_path=seed_checkpoint if seed_checkpoint else checkpoint_path if resume else None
    if restart_path and Path(restart_path).exists():
        with np.load(restart_path,allow_pickle=False) as saved:
            if json.loads(str(saved['identity']))!=identity:raise ValueError('Newton checkpoint identity differs')
            answer=saved['x'].copy();start_stage=int(saved['next_stage']);stage_iterations=int(saved['stage_iterations'])
            history=json.loads(str(saved['history']));evaluations=int(saved['evaluations'])
        if seed_checkpoint:
            stage_iterations=0;history=[];evaluations=0
    def save(stage,x,count):
        if checkpoint_path:
            path=Path(checkpoint_path);temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as f:np.savez_compressed(f,x=x,next_stage=stage,stage_iterations=count,
                evaluations=evaluations,identity=json.dumps(identity),history=json.dumps(history))
            temporary.replace(path)
    for stage in range(start_stage,len(factors)):
        factor=factors[stage]
        project.set_mass_flow(target_mass*factor);scale=project.inlet_speed
        # x is normalized by its current inlet speed, so the previous
        # dimensionless profile is already an appropriate continuation guess.
        def report(x,f):
            nonlocal stage_iterations
            stage_iterations+=1
            history.append(dict(iteration=len(history)+1,native_residual_evaluations=evaluations,
                nonlinear_residual=float(np.max(abs(f))),max_free_velocity_m_s=float(np.max(abs(x))*scale),flow_fraction=factor))
            save(stage,x,stage_iterations);callback(history[-1])
            if stop_requested and stop_requested():raise RuntimeError('Checkpoint stop requested')
        remaining=maxiter-stage_iterations
        if remaining<=0:raise RuntimeError('Total Newton iteration budget exhausted at continuation stage')
        answer=newton_krylov(residual,answer,method='lgmres',rdiff=krylov_rdiff,
            inner_maxiter=krylov_inner_m,inner_inner_m=krylov_inner_m,outer_k=10,maxiter=remaining,f_tol=1e-7,line_search='armijo',callback=report)
        stage_iterations=0;save(stage+1,answer,0)
    project.set_mass_flow(target_mass);scale=project.inlet_speed
    final=residual(answer);faces,flux,pressure,audit=last
    if np.max(abs(final))>1e-7:raise RuntimeError('Independent final steady residual failed')
    return faces,flux,pressure,history,dict(**audit,nonlinear_residual=float(np.max(abs(final))),
        native_residual_evaluations=evaluations,method='Newton-Krylov on actual native surface-projected fixed point',
        time_scope='Steady solve; dt is the native residual-map increment, not elapsed physical time')
