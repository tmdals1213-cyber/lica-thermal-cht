from pathlib import Path
import hashlib, json, os, time
import numpy as np
from .model import build, advection, benchmark_velocity
from .native import NativeThermal, ROOT


def engine():
    receipt=json.loads((ROOT/"build/build.json").read_text(encoding="utf-8"))
    return NativeThermal(runtime_dir=receipt["runtime_dir"])


def atomic_json(path,data):
    path=Path(path);temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    temporary.replace(path)


def export_lica_bundle(model,path,length_scale_m,time_scale_s):
    """Self-contained thermal input to the in-process native LICA hook.

    The caller must prepare matching LICA geometry/flow BC independently.
    Same uniform/rectilinear grid, stationary bodies, constant fluid properties.
    """
    if min(length_scale_m,time_scale_s)<=0: raise ValueError("Positive LICA reference scales required")
    with Path(path).open("wb") as stream:
        stream.write(b"LICATH01")
        stream.write(model.audit["config_sha256"].encode("ascii"))
        np.asarray([*model.shape,len(model.g)],dtype="<i4").tofile(stream)
        np.asarray([length_scale_m,time_scale_s],dtype="<f8").tofile(stream)
        for a in (model.row,model.col): np.asarray(a,dtype="<i4").tofile(stream)
        for a in (model.g,model.capacity,model.bcdiag,model.source,model.initial,model.rhocp,model.volume):
            np.asarray(a,dtype="<f8").tofile(stream)
        model.fluid.astype("<i4").tofile(stream)
        for edge in model.edges: np.asarray(edge,dtype="<f8").tofile(stream)
        np.asarray([face["spec"].get("inflow_K",-1.) for face in model.boundaries],dtype="<f8").tofile(stream)


def load_velocity(model,base):
    flow=model.spec["flow"];kind=flow["mode"]
    if kind=="none":
        velocity=[]
        for axis in range(3):
            shape=list(model.shape);shape[axis]+=1;velocity.append(np.zeros(shape))
        return velocity,{"mode":"none","momentum_solved_in_this_run":False}
    if kind=="verification_plug":
        return benchmark_velocity(model,flow["speed_m_s"]),{"mode":kind,"momentum_solved_in_this_run":False,"label":"Prescribed verification velocity, not CFD"}
    if kind=="frozen_lica_staggered":
        path=(Path(base)/flow["file"]).resolve()
        with np.load(path,allow_pickle=False) as data:
            if str(data["units"])!="SI" or str(data["source"])!="LICA": raise ValueError("Flow provenance/units missing")
            for axis in range(3):
                if not np.array_equal(data[f"edges_{axis}"],model.edges[axis]): raise ValueError("Flow and thermal meshes differ")
            velocity=[data[a].copy() for a in ("u","v","w")]
            fluid=data["fluid_mask"].ravel(order="F").astype(bool)
            if not np.array_equal(fluid,model.fluid): raise ValueError("LICA/thermal material masks differ")
        return velocity,{"mode":kind,"momentum_solved_in_this_run":False,"flow_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    raise ValueError("Use live LICA executable for live_lica; unsupported flow mode in thermal-only runner")


def run(case,output,resume=None,threads=2):
    import psutil
    if threads<1 or threads>4: raise ValueError("Prototype runner is limited to 1–4 logical CPUs")
    process=psutil.Process()
    if os.name=="nt": process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[:threads])
    os.environ.update(OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_DYNAMIC="FALSE")
    case=Path(case);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    spec=json.loads(case.read_text(encoding="utf-8-sig"));model=build(spec,case.parent)
    backend=engine();velocity,flow_record=load_velocity(model,case.parent)
    temp=model.initial.copy();clock=0.;steps=0
    if resume:
        with np.load(resume,allow_pickle=False) as checkpoint:
            if str(checkpoint["config_sha256"])!=model.audit["config_sha256"]: raise ValueError("Restart configuration mismatch")
            temp=checkpoint["temperature_K"].copy();clock=float(checkpoint["time_s"]);steps=int(checkpoint["step"])
    settings=spec["time"]
    stop=float(settings["end_s"]);requested_dt=float(settings["step_s"])
    if requested_dt<=0 or stop<=clock: raise ValueError("Invalid time interval")
    initial_energy=float(model.capacity@temp);start=time.perf_counter();history=[];net_energy=0.
    atomic_json(output/"case.json",spec);atomic_json(output/"preflight.json",model.audit)
    status={"state":"running","pid":os.getpid(),"flow":flow_record,"geometry":model.audit["thermal_geometry"],"threads":threads}
    atomic_json(output/"status.json",status)
    try:
        maxsteps=int(settings.get("max_steps",100000));write_every=int(settings.get("write_every",20))
        while clock<stop-1e-14:
            adv,cfl,audit=advection(model,temp,velocity)
            dt=min(requested_dt,.8*cfl,stop-clock)
            before=temp.copy();temp,linear=backend.step(model,temp,model.source+adv,dt)
            boundary_power=float(np.sum(model.source+adv-model.bcdiag*temp))
            change=float(model.capacity@(temp-before));defect=change-dt*boundary_power
            net_energy+=dt*boundary_power;clock+=dt;steps+=1
            history.append({"step":steps,"time_s":clock,"dt_s":dt,"min_K":float(temp.min()),"max_K":float(temp.max()),
                            "stored_energy_change_J":change,"external_heat_and_enthalpy_W":boundary_power,
                            "step_energy_defect_J":defect,**audit,**linear})
            if steps%write_every==0 or clock>=stop-1e-14:
                np.savez_compressed(output/f"temperature_{steps:07d}.npz",temperature_K=temp.reshape(model.shape,order="F"),time_s=clock,body_ids=model.labels)
                status.update(time_s=clock,steps=steps,elapsed_s=time.perf_counter()-start)
                atomic_json(output/"status.json",status)
            if steps>=maxsteps: raise RuntimeError("Maximum steps reached before requested end time")
            if (output/"STOP_AFTER_STEP").exists(): break
        np.savez_compressed(output/"restart.npz",temperature_K=temp,time_s=clock,step=steps,config_sha256=model.audit["config_sha256"])
        fields={"temperature_K":temp.reshape(model.shape,order="F"),"body_ids":model.labels,"time_s":clock}
        interfaces={};body_ids=model.labels.ravel(order="F")
        for face in model.internal:
            i,j=face["i"],face["j"];q=face["g"]*(temp[i]-temp[j]);shape=list(model.shape);shape[face["axis"]]-=1
            fields[f"conductive_flux_{'xyz'[face['axis']]}_W_m2"]=(q/face["area"]).reshape(shape,order="F")
            for a,b in set(zip(body_ids[i].tolist(),body_ids[j].tolist())):
                if a==b:continue
                mask=(body_ids[i]==a)&(body_ids[j]==b);lo,hi=sorted((a,b));key=f"{model.body_names[lo]} -> {model.body_names[hi]}"
                interfaces[key]=interfaces.get(key,0.)+float(q[mask].sum())*(1 if a==lo else -1)
        np.savez_compressed(output/"thermal_fields.npz",**fields)
        total_change=float(model.capacity@temp)-initial_energy
        result={"state":"complete" if clock>=stop-1e-14 else "checkpointed_stop","time_s":clock,"steps":steps,
                "elapsed_s":time.perf_counter()-start,"min_K":float(temp.min()),"max_K":float(temp.max()),
                "energy_change_J":total_change,"integrated_external_J":net_energy,
                "energy_defect_J":total_change-net_energy,"flow":flow_record,
                "interface_conductive_heat_W":interfaces,
                "body_mean_K":{name:float(np.average(temp[model.labels.ravel(order='F')==i],weights=model.capacity[model.labels.ravel(order='F')==i])) for i,name in enumerate(model.body_names) if np.any(model.labels==i)}}
        atomic_json(output/"history.json",history);atomic_json(output/"result.json",result)
        status.update(result);status["active_solvers"]=0;atomic_json(output/"status.json",status)
        return result
    except Exception as exc:
        status.update(state="failed",error=str(exc),active_solvers=0,time_s=clock,steps=steps)
        atomic_json(output/"status.json",status)
        raise
