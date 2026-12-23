"""Load the proposed contact filter in an isolated copy of the existing tracker."""
from pathlib import Path
from types import ModuleType
from hashlib import sha256
import difflib

SOURCE = '5643a05a63c47b452d16c54c7049f1e370ebc0a9efea2256a775d98b23f77fc2'


def candidate(out=None):
    from lica_thermal import particles
    path = Path(particles.__file__)
    if sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise RuntimeError('Review the particle source before regenerating the candidate')
    old = path.read_text(encoding='utf8')
    new = old.replace('    hit=g.field(q,1)<=0.', '''    from .contact_precision import grazing_rows, exact_contact
    field=g.field(q,1)
    hit=field<=0.
    refine=grazing_rows(g,row,q,field)''')
    new = new.replace('    frac=stop.copy()', '''    touched[refine]=False
    frac=stop.astype(float,copy=True)''')
    new = new.replace('    return frac,touched', '''    for i in refine:
        frac[i],touched[i]=exact_contact(g,p[i],dx[i],stop[i])
    return frac,touched''')
    if new.count('refine') != 3:
        raise RuntimeError('Unexpected contact dispatch')
    filename = '<particles_candidate>'
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        filename = str(out/'particles_candidate.py')
        with open(filename, 'x', encoding='utf8', newline='\n') as f:
            f.write(new)
        with (out/'candidate.diff').open('x', encoding='utf8', newline='\n') as f:
            f.writelines(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                         'a/lica_thermal/particles.py','b/lica_thermal/particles.py'))
    mod = ModuleType('lica_thermal._particles_candidate')
    mod.__package__ = 'lica_thermal'
    exec(compile(new, filename, 'exec'), mod.__dict__)
    return mod
