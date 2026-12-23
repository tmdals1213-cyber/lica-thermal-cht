"""Small reproducible LICA + Cantera verification and checkpoint runner."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from lica_thermal.reacting_column import FlameColumn


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    path=Path(path)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)


def run_case(root,reference,dt_us,n,*,index=-1,save_every=20,stop=lambda:False):
    root,reference=Path(root),Path(reference)
    ref=json.loads((reference/'result.json').read_text(encoding='utf8'))
    row=ref['levels'][index]
    source=reference/row['file']
    if not ref['passed'] or ref['transport']!='unity-Lewis-number' or sha(source)!=row['sha256']:
        raise ValueError('This integration requires a checked unit Lewis number reference')
    if n<1 or dt_us<=0. or not np.isfinite(dt_us) or save_every<1:
        raise ValueError('Invalid integration controls')
    sig=dict(sha256=sha(source),dt_us=dt_us,n=n,version=ref['cantera'],
             code={p:sha(p) for p in ['lica_thermal/reacting_column.py','lica_thermal/material_scalar.py',
                     'lica_thermal/species.py','tools/laminar/case.py']})
    root.mkdir(parents=True,exist_ok=True)
    target=root/'result.json'
    if target.is_file():
        prior=json.loads(target.read_text())
        if prior['signature']!=sig or sha(root/'state.npz')!=prior['output_sha256']:
            raise ValueError('Existing run changed')
        return prior
    a=FlameColumn.from_reference(source)
    initial=a.diagnostics()
    status=root/'progress.json'
    elapsed=0.
    start=0
    history=[initial]
    if status.exists():
        saved=json.loads(status.read_text())
        prev=root/saved['checkpoint']
        if saved['signature']!=sig or sha(prev)!=saved['snapshot_sha256']:
            raise ValueError('Incompatible checkpoint')
        history=saved['history']
        start=saved['step']
        elapsed=saved['elapsed_s']
        with np.load(prev,allow_pickle=False) as f:
            if not np.array_equal(f['mass_kg_m2'],a.mass):
                raise ValueError('Cell masses changed')
            a.Y=f['Y'].copy()
            a.T=f['T_K'].copy()
            a.time=float(f['time_s'])
            a._update()
    t0=time.monotonic()
    dt=dt_us*1.e-6
    for i in range(start+1,n+1):
        if stop():
            return None
        current=a.step(dt)
        if not (current['min_Y']>=0. and current['sum_Y']<1.e-9 and
                current['element_mass_relative']<1.e-8 and abs(current['enthalpy_defect_J_m2'])<.1
                and 0.<current['min_T_K']<=current['max_T_K']<4000.):
            raise ArithmeticError(current)
        if i%save_every==0 or i==n:
            history.append(current)
            # Two slots: a crash before the atomic manifest switch leaves the last state readable.
            slot=root/('slot_%d.npz'%((i//save_every)%2))
            if i==n:
                slot=root/'state.npz'
            tmp=root/'pending.npz'
            a.save(tmp)
            tmp.replace(slot)
            elapsed_now=elapsed+time.monotonic()-t0
            write(status,dict(step=i,signature=sig,checkpoint=slot.name,snapshot_sha256=sha(slot),
                              elapsed_s=elapsed_now,history=history))
    final=history[-1]
    error=abs(final['mean_consumption_m_s']/initial['consumption_m_s']-1.)
    result=dict(signature=sig,initial=initial,final=final,output_sha256=sha(root/'state.npz'),
                elapsed_s=elapsed+time.monotonic()-t0,consumption_change=error,
                reference_inlet_m_s=row['speed_m_s'],points=row['points'],passed=bool(error<.05))
    write(target,result)
    return result
