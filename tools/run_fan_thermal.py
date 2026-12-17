"""Mean-flow CHT in the stationary heatsink region of an actual rotating fan run."""
from pathlib import Path
import argparse,os,sys,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.fan_system import read_average,fixed_model,cycle_statistics,static_pressure_stations
from lica_thermal.projection import PressureProjection
from lica_thermal.cht import assemble
from lica_thermal.runner import atomic_json
from run_longitudinal_fin import solve_steady


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--flow-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-unsettled-preview',action='store_true');a=p.parse_args()
    statistics=cycle_statistics(a.flow_run)
    if not statistics['periodic_flow_gate_passed'] and not a.allow_unsettled_preview:
        raise ValueError('Fan flow has not passed the rotation-averaged flow gate; only an explicitly labeled preview is allowed')
    spec,edges,faces,pressure,nut,window=read_average(a.flow_run);model,start=fixed_model(spec,edges)
    cropped=[v[start:,:,:].copy() for v in faces];before=[v.copy() for v in cropped]
    # The curved IBM wall and whole-cell thermal wall occupy different volumes.
    # Conservatively map the saved face field, preserving the calculated inlet
    # profile. Record correction size; do not present it as an additional CFD solve.
    cropped[1][:,0,:]=0;cropped[1][:,-1,:]=0;cropped[2][:,:,0]=0;cropped[2][:,:,-1]=0
    mapped,correction,mapping=PressureProjection().project(model.edges,cropped,1.,rho=spec['fluid']['rho_kg_m3'],
        periodic=(0,0,0),bc_kind=(0,1,0,0,0,0),fluid=model.fluid.reshape(model.shape,order='F'))
    mask=model.fluid.reshape(model.shape,order='F');allowed=[]
    for axis,v in enumerate(mapped):
        b=np.ones(v.shape,dtype=bool);left=[slice(None)]*3;right=left.copy();mid=left.copy()
        left[axis]=slice(None,-1);right[axis]=slice(1,None);mid[axis]=slice(1,-1)
        b[tuple(mid)]=mask[tuple(left)]&mask[tuple(right)];left[axis]=0;right[axis]=-1
        b[tuple(left)]=mask[tuple(left)];b[tuple(right)]=mask[tuple(right)];allowed.append(b)
    rms=np.sqrt(sum(np.sum((v[o]-old[o])**2) for v,old,o in zip(mapped,before,allowed))/max(sum(np.sum(old[o]**2) for old,o in zip(before,allowed)),1e-30))
    if rms>.20:raise ValueError(f'Thermal whole-cell mapping changes fluid face speeds too much: RMS fraction {rms:g}')
    fluid=spec['fluid'];record=dict(flow_solver='Original LICA actual rotating IBM, laminar commissioning',thermal_feedback_to_momentum=False,
        native_flow_run=str(a.flow_run),mean_window=window,transport_mapping='Conservative projection onto the stationary whole-cell thermal mask')
    problem=assemble(model,mapped,nut[start:]*mask,fluid['rho_kg_m3'],fluid['cp_J_kgK'],.9,record,periodic_z=False,
        geometry='Fixed downstream duct and heatsink; upstream adiabatic fan outside thermal subdomain')
    temp,interface,thermal=solve_steady(problem);tf=temp.reshape(model.shape,order='F')
    area=np.diff(model.edges[1])[:,None]*np.diff(model.edges[2])[None,:];qin=float(np.sum(mapped[0][0]*area));qout=float(np.sum(mapped[0][-1]*area))
    outflow=np.maximum(mapped[0][-1],0)*area;outT=float(np.sum(outflow*tf[-1])/outflow.sum())
    base_id=model.body_names.index('base');base_peak=float(temp[model.labels.ravel(order='F')==base_id].max())
    rise=float(np.max(abs(temp-fluid['inlet_temperature_K']))/fluid['inlet_temperature_K'])
    constant_property_screen=bool(rise<=.10)
    result=dict(passed=bool(statistics['periodic_flow_gate_passed'] and thermal['relative_energy_imbalance']<1e-8 and constant_property_screen),
        state='completed_mean_flow_CHT' if statistics['periodic_flow_gate_passed'] else 'unsettled_flow_preview',thermal=thermal,
        peak_base_temperature_K=base_peak,outlet_bulk_temperature_K=outT,inlet_m3_s=qin,outlet_m3_s=qout,
        thermal_mapping_relative_RMS_face_change=float(rms),mapping=mapping,statistics=statistics,mean_window=window,
        native_static_pressure=static_pressure_stations(spec,edges,pressure),
        maximum_relative_temperature_departure=rise,constant_property_screen_passed=constant_property_screen,
        property_screen_scope='Demo assumption screen: maximum temperature departure <=10% of supply absolute T; not property-model accuracy validation',
        scope='Actual rotating fan and heatsink resistance are coupled in native flow. Stationary downstream mean-flow thermal solve with constant fluid properties; no moving-wall temperature, density feedback or moving SST claim.')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);atomic_json(out/'result.json',result);atomic_json(out/'thermal_model.json',model.spec)
    cv=[.5*(v.take(range(v.shape[i]-1),axis=i)+v.take(range(1,v.shape[i]),axis=i)) for i,v in enumerate(mapped)]
    np.savez_compressed(out/'fields.npz',temperature_K=tf,body_ids=model.labels,fluid_mask=mask,u_m_s=cv[0],v_m_s=cv[1],w_m_s=cv[2],
        edges_x=model.edges[0],edges_y=model.edges[1],edges_z=model.edges[2],pressure_Pa=pressure[start:],nu_t_m2_s=nut[start:])
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
