"""Apply the isolated fan pressure-predictor correction; no original edits."""
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]


def corrected_source(original):
    candidate=(ROOT/'src/fan_pressure_predictor.f90').read_text(encoding='utf-8')
    pattern=r'(?im)^subroutine ambient_predict\s*$[\s\S]*?^end subroutine\s*$'
    result,count=re.subn(pattern,lambda m:candidate,original)
    if count!=1:raise ValueError('Original ambient predictor layout changed')
    return result
