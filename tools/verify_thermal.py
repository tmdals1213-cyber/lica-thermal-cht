"""Independent analytical and sparse-direct checks of the actual Fortran module."""
from pathlib import Path
import copy,json,os,sys,time
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
from lica_thermal.model import build,advection,benchmark_velocity
from lica_thermal.runner import engine,atomic_json


def spec(cells=(16,1,1)):
    return {"schema_version":1,"units":"SI","mesh":{"lower_m":[0,0,0],"upper_m":[1,1,1],"cells":list(cells)},
            "background":{"name":"base","material":"base"},"bodies":[],
            "materials":{"base":{"phase":"solid","rho_kg_m3":1,"cp_J_kgK":1,"k_W_mK":1,"initial_K":300}},
            "contacts":[],"boundaries":{a+b:{"type":"adiabatic"} for a in "xyz" for b in ("min","max")},
            "flow":{"mode":"none"},"time":{"step_s":.01,"end_s":1}}


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=="nt":process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    backend=engine();results=[];start=time.perf_counter()
    def check(name,passed,**values):
        record={"test":name,"passed":bool(passed),**values};results.append(record);print(json.dumps(record),flush=True)

    # Exact series resistance with a finite jump at the material contact.
    s=spec((40,2,2));s["bodies"]=[{"name":"left","material":"left","geometry":{"type":"box","lower_m":[0,0,0],"upper_m":[.4,1,1]}}]
    s["materials"]["left"]={"phase":"solid","rho_kg_m3":1,"cp_J_kgK":1,"k_W_mK":20,"initial_K":300}
    s["contacts"]=[{"bodies":["left","base"],"resistance_m2K_W":.2}]
    s["boundaries"]["xmin"]={"type":"temperature","temperature_K":400};s["boundaries"]["xmax"]={"type":"temperature","temperature_K":300}
    m=build(s);t,meta=backend.step(m,m.initial,m.source,1e12)
    x=np.broadcast_to(((m.edges[0][1:]+m.edges[0][:-1])/2)[:,None,None],m.shape).ravel(order="F")
    q=100/(.4/20+.2+.6);exact=np.where(x<.4,400-q*x/20,300+q*(1-x))
    error=float(abs(t-exact).max());face=m.boundaries[0];heat=float(np.sum(face["power"]-face["g"]*t[face["cell"]]))
    check("composite_wall_contact_analytic",error<1e-6 and abs(heat-q)<1e-5,max_temperature_error_K=error,heat_W=heat,analytic_heat_W=q,analytic_contact_jump_K=q*.2)

    # Independent direct sparse solve, variable capacity, nonuniform cells, Robin/flux BC.
    s=spec((7,5,3));s["mesh"]={"edges_m":[[0,.03,.1,.24,.5,.7,.9,1],np.linspace(0,1,6).tolist(),np.linspace(0,1,4).tolist()]}
    s["boundaries"]["ymin"]={"type":"convection","h_W_m2K":3,"ambient_K":280};s["boundaries"]["zmax"]={"type":"heat_flux","inward_W_m2":7}
    m=build(s);rng=np.random.default_rng(20261211);t0=300+20*rng.random(m.n);m.capacity*=1+rng.random(m.n)
    dt=.17;t,meta=backend.step(m,t0,m.source,dt)
    adj=csr_matrix((m.g,m.col,m.row),shape=(m.n,m.n));matrix=diags(m.capacity/dt+m.bcdiag+np.asarray(adj.sum(axis=1)).ravel())-adj
    reference=spsolve(matrix,m.capacity/dt*t0+m.source);error=float(abs(t-reference).max())
    balance=float(m.capacity@(t-t0)-dt*np.sum(m.source-m.bcdiag*t))
    check("fortran_vs_independent_sparse_direct",error<1e-7 and abs(balance)<1e-7,max_temperature_error_K=error,energy_defect_J=balance)

    # Analytical continuum diffusion eigenmode, simultaneous h and dt refinement.
    errors=[]
    for n in (8,16,24):
        m=build(spec((n,n,n)));xyz=np.meshgrid(*[(e[1:]+e[:-1])/2 for e in m.edges],indexing="ij")
        mode=np.prod([np.cos(np.pi*a) for a in xyz],axis=0).ravel(order="F");t=300+10*mode;end=.02;steps=int(np.ceil(end*4*n*n));dt=end/steps
        for _ in range(steps):t,_=backend.step(m,t,m.source,dt)
        exact=300+10*np.exp(-3*np.pi**2*end)*mode;errors.append(float(np.linalg.norm(t-exact)/np.sqrt(m.n)))
    order=float(np.log(errors[0]/errors[1])/np.log(2))
    check("transient_3d_diffusion_refinement",errors[2]<errors[1]<errors[0] and order>1.7,grids=[8,16,24],rms_errors_K=errors,observed_order_first_pair=order)

    # Closed system with unequal heat capacities: heat redistributes, energy cannot change.
    s=json.loads((ROOT/"cases/contact_cooling.json").read_text());m=build(s);t=m.initial.copy();initial=float(m.capacity@t)
    for _ in range(50):t,_=backend.step(m,t,m.source,.02)
    energy=float(m.capacity@t)-initial
    check("closed_two_material_energy",abs(energy)<1e-7 and t.min()>=300 and t.max()<=350,energy_defect_J=energy,min_K=float(t.min()),max_K=float(t.max()))

    # A uniform temperature must survive a divergence-free through-flow.
    s=spec((20,4,3));s["materials"]["base"]["phase"]="fluid"
    s["boundaries"]["xmin"]={"type":"advective","inflow_K":325};s["boundaries"]["xmax"]={"type":"advective","inflow_K":325}
    m=build(s);v=benchmark_velocity(m,.7);t0=np.full(m.n,325.);adv,limit,audit=advection(m,t0,v);t,_=backend.step(m,t0,m.source+adv,.01)
    check("uniform_temperature_throughflow",abs(t-t0).max()<1e-10,max_temperature_change_K=float(abs(t-t0).max()),volume_flux_defect=audit["relative_volume_flux_defect"])

    # Detect mass-inconsistent flux and missing backflow temperature.
    bad=[a.copy() for a in v];bad[0][5,:,:]*=1.2
    rejected=False
    try:advection(m,t0,bad)
    except ValueError:rejected=True
    check("inconsistent_mass_flux_rejected",rejected)
    s["boundaries"]["xmin"]={"type":"advective"};m2=build(s);rejected=False
    try:advection(m2,t0,v)
    except ValueError:rejected=True
    check("unspecified_inflow_temperature_rejected",rejected)

    # Contact cooling is a true time integration, not imposed final temperatures.
    s=spec((2,1,1));s["bodies"]=[{"name":"left","material":"left","geometry":{"type":"box","lower_m":[0,0,0],"upper_m":[.5,1,1]}}]
    s["materials"]["left"]={"phase":"solid","rho_kg_m3":2,"cp_J_kgK":1,"k_W_mK":2,"initial_K":400}
    s["contacts"]=[{"bodies":["left","base"],"resistance_m2K_W":0}]
    m=build(s);g=m.g[0];c0,c1=m.capacity;mean=float(m.capacity@m.initial/m.capacity.sum());rate=g*(1/c0+1/c1);end=.2
    exact=np.array([mean+c1/(c0+c1)*100*np.exp(-rate*end),mean-c0/(c0+c1)*100*np.exp(-rate*end)])
    errors=[]
    for steps in (20,40,80):
        t=m.initial.copy()
        for _ in range(steps):t,_=backend.step(m,t,m.source,end/steps)
        errors.append(float(abs(t-exact).max()))
    check("contact_transient_time_refinement",errors[0]/errors[1]>1.8 and errors[1]/errors[2]>1.8,errors_K=errors)
    report={"passed":all(r["passed"] for r in results),"elapsed_s":time.perf_counter()-start,"tests":results,
            "scope":"Thermal core verification; no claim of sharp-interface IBM, coupled momentum validation or experimental validation"}
    (ROOT/"verification").mkdir(exist_ok=True);atomic_json(ROOT/"verification/thermal_core.json",report)
    if not report["passed"]:raise SystemExit(1)

if __name__=="__main__":main()
