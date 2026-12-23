"""Combine the audited junction and projection patches, without changing the baseline."""
from functools import lru_cache
from pathlib import Path
from types import ModuleType
import difflib
import tempfile

from .phase_initial_probe import _operators, sha
from .stage_junction import original, SOURCE_SHA, candidate
from .phase_band_check import stage


def combined(out=None):
    with tempfile.TemporaryDirectory() as tmp:
        band=Path(tmp)/'band'
        front=Path(tmp)/'front'
        stage(band)
        candidate(front)
        return _merge(band,front,out)


def _merge(PRIOR,prior,out):
    cls, _ = _operators()
    path = Path(original.__file__)
    if sha(path) != SOURCE_SHA:
        raise RuntimeError('Changed baseline')
    base = path.read_text(encoding='utf8')
    def source(d):
        return (d / 'vof_phase_candidate.py').read_text(encoding='utf8')
    def front(s):
        start, end = 'class FaceFront:', 'def interface_area('
        if s.count(start) != 1 or s.count(end) != 1:
            raise RuntimeError('Ambiguous face operator')
        return s[s.index(start):s.index(end)]
    band, junction = source(PRIOR), source(prior)
    # Require disjoint patches. Neither trial may overwrite the other.
    if front(band) != front(base) or junction.replace(front(junction),front(base)) != base:
        raise RuntimeError('Conflicting patches')
    merged = band.replace(front(band),front(junction))
    module = ModuleType('lica_thermal._junction_band')
    module.__package__ = 'lica_thermal'
    filename = '<junction_band>'
    if out is not None:
        out.mkdir(parents=True,exist_ok=False)
        filename = str(out / 'vof_phase_candidate.py')
        patch = difflib.unified_diff(base.splitlines(True),merged.splitlines(True),
            'a/lica_thermal/vof_phase.py','b/lica_thermal/vof_phase.py')
        (out / 'candidate.diff').write_text(''.join(patch),encoding='utf8',newline='\n')
        Path(filename).write_text(merged,encoding='utf8',newline='\n')
        for name in ('vof_flow_candidate.py','projection.diff'):
            (out / name).write_bytes((PRIOR / name).read_bytes())
    exec(compile(merged,filename,'exec'),module.__dict__)
    module.ClosedTwoPhase = cls
    return module


@lru_cache(maxsize=1)
def trial():
    return combined()
