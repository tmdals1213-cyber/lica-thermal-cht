"""Isolated face-front patch on the recorded production phase module."""
import difflib,hashlib
from types import ModuleType
from pathlib import Path
from lica_thermal import vof_phase as original
from .phase_band_check import SOURCE_SHA


def candidate(out=None):
    path=Path(original.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA:
        raise RuntimeError('Check the changed baseline first')
    old=path.read_text(encoding='utf8')
    start=old.index('    A mixed cell within')
    end=old.index(' A film',start)
    new=old[:start]+'''    Near-pure cells can own several faces within the switching band.
    Shared film and void volumes are allocated once per cell.''' +old[end:]
    start=new.index('            count=np.bincount')
    end=new.index('        else:',start)
    new=new[:start]+'''            self.l,self.r,self.axis,self.fi,self.sign,self.area=l,r,d,fi,s,ar
'''+new[end:]
    start=new.index('        if not self.l.size:')
    end=new.index('def interface_area',start)
    new=new[:start]+'''        from .phase_contact import shared_displacement
        return shared_displacement(self,fl,dm,rl)


'''+new[end:]
    module=ModuleType('lica_thermal._junction')
    module.__package__='lica_thermal'
    filename='<junction>'
    if out is not None:
        out.mkdir(parents=True,exist_ok=False)
        filename=str(out/'vof_phase_candidate.py')
        with open(filename,'x',encoding='utf8',newline='\n') as f:f.write(new)
        with (out/'candidate.diff').open('x',encoding='utf8',newline='\n') as f:
            f.writelines(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                         'a/lica_thermal/vof_phase.py','b/lica_thermal/vof_phase.py'))
    exec(compile(new,filename,'exec'),module.__dict__)
    return module
