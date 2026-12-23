"""Additional domain check. Compare both transport assumptions on the same 80 mm interval."""
from pathlib import Path
import json
import cantera as ct
import numpy as np
from lica_thermal.laminar_reference import methane,fields,summarize
from .case import sha

folder=Path('verification/laminar_001/width_check')
folder.mkdir(exist_ok=False)
report={}
for model in ('unity-Lewis-number','mixture-averaged'):
    gas=methane()
    unburned=gas.state.copy()
    gas.equilibrate('HP')
    eq=gas.T
    gas.state=unburned
    f=ct.FreeFlame(gas,width=.08)
    f.transport_model=model
    values=[]
    for level,tol in enumerate((.16,.08,.04,.025)):
        f.set_refine_criteria(ratio=3.,slope=tol,curve=tol)
        f.solve(loglevel=0,auto=(level==0))
        data=fields(f,gas)
        row=summarize(data,eq)
        assert f.transport_model==model and abs(row['width_m']-.08)<1.e-9
        values.append(row)
        print(model,row['width_m'],tol,row['points'],row['speed_m_s'],flush=True)
    p=folder/(model+'.npz')
    np.savez_compressed(p,**data)
    delta=abs(row['speed_m_s']/values[-2]['speed_m_s']-1.)
    assert delta<.02 and row['mass_flux_relative']<1.e-5 and abs(row['consumption_m_s']/row['speed_m_s']-1.)<.02
    report[model]=dict(levels=values,last_speed_change=delta,sha256=sha(p))
report['source_sha256']=sha(Path(__file__))
with (folder/'result.json').open('x') as h:json.dump(report,h,indent=2,allow_nan=False)
