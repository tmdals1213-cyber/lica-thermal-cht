"""Atomic UTF-8 JSON with bounded retry for Windows/WSL reader sharing locks."""
from pathlib import Path
import json,os,tempfile,time

def atomic_json(path,data,timeout_s=2.,delay_s=.025):
    path=Path(path);payload=json.dumps(data,indent=2,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    temp=Path(name);attempts=0;deadline=time.monotonic()+timeout_s
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as stream:
            stream.write(payload)
        while True:
            try:
                os.replace(temp,path)
                return attempts
            except PermissionError:
                attempts+=1
                if time.monotonic()>=deadline:raise
                time.sleep(min(delay_s,max(0.,deadline-time.monotonic())))
    finally:
        try:temp.unlink(missing_ok=True)
        except PermissionError:pass
