"""Build a test-only flow module and keep the default source unchanged."""
import difflib,hashlib,importlib.util,sys
from pathlib import Path

FLOW='9a76e12f75241e9eb6ad9086e7fcb562cf3005ba0ab3e3b866fa50f0d96c5c1d'
LAW='147721f410c670b5644ef9fbf89814099171a33a2a3199db311b1090132fe3c2'


def activate(out):
    import lica_thermal
    if 'lica_thermal.vof_flow' in sys.modules:
        raise RuntimeError('Run this test in a fresh interpreter')
    path=Path('lica_thermal/vof_flow.py')
    law=Path('lica_thermal/rheology.py')
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=sha
           for p,sha in ((path,FLOW),(law,LAW))):
        raise RuntimeError('New source revision. Re-evaluate the patch first.')
    old=path.read_text(encoding='utf8')
    new=old.replace('from .rheology import solve_viscosity',
                    'from .rheology_acceleration import solve_viscosity')
    before='        if (flag or not np.isfinite(x).all() or'
    if new.count(before)!=1 or old==new:
        raise RuntimeError('Stress dispatch changed')
    new=new.replace(before,'''        if not flag and np.linalg.norm(H@x-rhs)>1.e-11*np.linalg.norm(rhs):
            from .rheology_acceleration import refine_cg
            x=refine_cg(H,x,rhs,pre,tick)
'''+before)
    out.mkdir(parents=True,exist_ok=False)
    diff=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                   'a/'+path.as_posix(),'b/'+path.as_posix()))
    (out/'candidate.diff').write_text(diff,encoding='utf8',newline='\n')
    target=out/'vof_flow_candidate.py'
    target.write_text(new,encoding='utf8',newline='\n')
    name='lica_thermal.vof_flow'
    spec=importlib.util.spec_from_file_location(name,target)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    setattr(lica_thermal,'vof_flow',mod)
    spec.loader.exec_module(mod)
    return mod
