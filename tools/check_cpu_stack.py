"""Layered solid/flow-CHT implementation checks on saved smoke velocity only."""
from pathlib import Path
import os,sys,json,time
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.cpu_stack import solve,LAYERS

def main():
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    out=ROOT/'verification/cpu_stack_001';out.mkdir(exist_ok=False)
    g=ComponentCut('cold_plate',1.).build()
    with np.load(ROOT/'verification/cpu_component_smoke_001/water_checkpoint.npz') as z:
        flux=[z['volume_flux_'+str(i)].copy() for i in range(3)]
    T,stack,result=solve(g,flux,50.)
    np.savez_compressed(out/'plate_temperature.npz',temperature_K=T)
    np.savez_compressed(out/'stack_temperature.npz',**stack)
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    tim=next(v for v in result['thermal_resistance_segments'] if v['segment']=='tim')['K_W']
    theory=.0001/(5*.028**2)
    check('resolved_TIM_matches_slab_resistance_with_3D_spreading',abs(tim/theory-1)<1e-7)
    check('all_solid_interface_heat_equals_50W',all(abs(v['heat_W']-50)<5e-6 for v in result['solid_interfaces']))
    check('plate_water_heat_equals_50W',abs(result['plate_to_water_heat_W']-50)<5e-6)
    check('inlet_outlet_enthalpy_equals_source',result['relative_heat_balance']<1e-7)
    check('ideal_contacts_continuous_temperature',max(v['temperature_jump_max_K'] for v in result['solid_interfaces'])<1e-8)
    check('temperature_resistance_parts_sum_to_total',abs(sum(v['K_W'] for v in result['thermal_resistance_segments'])-result['heater_to_inlet_resistance_K_W'])<1e-12)
    specs=[dict(v) for v in LAYERS];specs[-1]['k_W_mK']=10.
    _,_,better=solve(g,flux,50.,layers=specs)
    tim2=next(v for v in better['thermal_resistance_segments'] if v['segment']=='tim')['K_W']
    check('doubling_TIM_k_halves_its_resolved_resistance',abs(tim2/tim-.5)<1e-7)
    check('better_TIM_reduces_silicon_peak',better['heater_region_peak_K']<result['heater_region_peak_K'])
    result.update(passed=True,checks=checks,scope='Thermal implementation check on nonsteady smoke flow; NOT accepted CPU cooling performance')
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'passed':True,'checks':len(checks),'TIM_K_W':tim,'thermal_balance':result['relative_heat_balance']}),flush=True)

if __name__=='__main__':main()
