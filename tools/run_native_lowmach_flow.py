"""Inner native 3D steady momentum/SST solve at a supplied density field."""
from pathlib import Path
import argparse,json,sys,os
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from build_native_lowmach import build_lowmach
from run_native_solid import execute
from lica_thermal.cht import load,native_channel,sha
from lica_thermal.runner import atomic_json
SCOPE='Original LICA staggered momentum with mass convection, variable inertia/dynamic eddy stress, low-Mach dilatation stress, masked mass projection and density-weighted SST. Original ADI is a pseudo-time preconditioner. Uniform mesh per axis and stationary whole-cell walls; steady-only.'


def run_flow(spec_path,density,source,compiler,out,seed=None,stop_steps=None,parent_owner=None,build_cache=None):
    spec=load(spec_path)
    if spec['solve']['mode']!='steady':raise ValueError('Low-Mach driver is currently steady-only, pseudo-time is not physical time')
    for e in spec['thermal_model']['mesh']['edges_m']:
        h=np.diff(e)
        if not np.allclose(h,h[0],rtol=1e-12,atol=1e-16):raise ValueError('Initial conservative staggered mass convection requires uniform spacing within each axis')
    seed_bytes=None;seed_record=None
    if seed is not None:
        cfg,edges,faces,nut,record=native_channel(seed,require_steady=False)
        if cfg['shape']!=[len(e)-1 for e in spec['thermal_model']['mesh']['edges_m']]:raise ValueError('Seed shape mismatch')
        saved=load(Path(seed)/'case/thermal_model.json')
        for key in ('mesh','bodies','background'):
            if saved[key]!=spec['thermal_model'][key]:raise ValueError('Seed geometry differs')
        seed_bytes=(Path(seed)/'case/open_sst_checkpoint.bin').read_bytes()[136:]
        seed_record=dict(record,purpose='Explicit initial guess from a previous solution; this is not a physical-time restart')
    def prepare(case,spec,model):
        values=np.asarray(density,dtype=float).ravel(order='F')
        if values.size!=model.n or not np.isfinite(values).all() or values.min()<=0:raise ValueError('Invalid density input')
        np.savetxt(case/'density.dat',values,fmt='%.17g');names=['density.dat']
        if seed_bytes is not None:
            (case/'initial_state.bin').write_bytes(seed_bytes);atomic_json(case/'initial_state_provenance.json',seed_record)
            names+=['initial_state.bin','initial_state_provenance.json']
        return names
    result=execute(Path(spec_path).resolve(),Path(source).resolve(),compiler,Path(out).resolve(),stop_steps,
        build_callback=build_cache or build_lowmach,prepare_callback=prepare,density_kind='steady_low_mach',parent_owner=parent_owner,result_scope=SCOPE)
    result.update(density_coupling='Fixed variable density during this inner steady solve',physical_transient=False,
        normalized_mass_divergence_1_s=result.pop('max_divergence_1_s'),
        scope=SCOPE)
    for p in [Path(out)/'result.json',Path(out)/'status.json',Path(out)/'case/result.json']:atomic_json(p,result)
    atomic_json(Path(out)/'lowmach_provenance.json',dict(generator_sha256=sha(ROOT/'tools/build_native_lowmach.py'),state_sha256=sha(ROOT/'src/lica_lowmach_state.f90'),initial_guess=seed_record))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--density',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=Path);p.add_argument('--stop-after-steps',type=int);a=p.parse_args()
    r=run_flow(a.case,np.load(a.density),a.source,a.compiler,a.output,a.seed,a.stop_after_steps)
    if not r['requested_run_complete'] and a.stop_after_steps is None:raise SystemExit(2)


if __name__=='__main__':main()
