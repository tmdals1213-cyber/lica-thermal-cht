"""Isolated original-LICA 3D momentum library for the surface IBM adapter."""
from pathlib import Path
import json,re,os,sys,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from run_native_channel import extract,ROUTINES
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def build(folder,shape,source_root=None,compiler=None,advection='centered'):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    if source_root is None or compiler is None:
        local=json.loads((ROOT/'private/local_environment.json').read_text())
        source_root=source_root or local['lica_source'];compiler=compiler or local['compiler']
    source=Path(source_root)/'src'
    text=(source/'mod_common.f90').read_text();nx,ny,nz=shape
    text,count=re.subn(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97',f'M1 = {nx+1},M2 = {ny+1},M3 = {nz+1}',text,count=1)
    if count!=1:raise ValueError('Original layout signature differs')
    operators=extract((source/'lica.f90').read_text(),ROUTINES)
    if advection=='donor_cell':
        from lica_thermal.native_advection import donor_cell
        operators=donor_cell(operators)
    elif advection!='centered':raise ValueError('Unsupported native advection')
    files=dict(mod_common=text,mod_flowarray=(source/'mod_flowarray.f90').read_text(),
        pressure_field='module mod_ibm_pressure_neumann\nreal*8,allocatable::pressure_gradient(:,:,:,:)\nend module\n',
        gyroid_native_api=(ROOT/'src/gyroid_native_api.f90').read_text(),
        lica_operators='! Original LICA copyright Haecheon Choi 2017. Noncommercial use with copyrighted mark.\n'+operators)
    for name,content in files.items():(folder/(name+'.f90')).write_text(content,encoding='utf-8')
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    platform_flags=[] if os.name=='nt' else ['-fPIC']
    library='gyroid_native.dll' if os.name=='nt' else 'libgyroid_native.so'
    with (folder/'build.log').open('w') as log:
        for name in files:
            # ADI calls tridiagonal helpers from OpenMP regions. Their local
            # work arrays MUST be per invocation, not compiler-generated SAVE
            # arrays above a small -fmax-stack-var-size threshold.
            subprocess.run([compiler,*FLAGS,*platform_flags,'-frecursive','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([compiler,'-fopenmp','-shared',*[n+'.o' for n in files],'-o',library],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    atomic_json(folder/'provenance.json',dict(shape=list(shape),original_sources={n:sha(source/(n+'.f90')) for n in ('mod_common','mod_flowarray','lica')},
        compiled_sources={n:sha(folder/(n+'.f90')) for n in files},dll_sha256=sha(folder/library),
        library_file=library,library_sha256=sha(folder/library),compiler=str(compiler),
        compiler_version=subprocess.check_output([compiler,'--version'],env=env,text=True).splitlines()[0],
        thread_local_scratch=True,advection='Unmodified original LICA conservative centred advection' if advection=='centered' else 'Uniform-grid conservative first-order donor-cell momentum face fluxes; original viscous ADI retained',
        scope='Original LICA 3D nonlinear momentum and implicit viscous ADI; external true-surface ghost/partial-face pressure projection each RK stage. Laminar commissioning.'))
    return folder
