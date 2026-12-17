"""Serialized, large-stack access to the original LICA momentum predictor."""
from pathlib import Path
import ctypes as C,json,os,threading,queue
import numpy as np


class NativeGyroid:
    def __init__(self,build,case,nu):
        self.build=Path(build).resolve();self.case=Path(case).resolve();self.request=queue.Queue();self.response=queue.Queue()
        previous=threading.stack_size(32*1024**2)
        try:self.worker=threading.Thread(target=self._worker,args=(nu,),daemon=True);self.worker.start()
        finally:threading.stack_size(previous)
        ok,result=self.response.get()
        if not ok:raise result
    def _worker(self,nu):
        try:
            root=Path(__file__).resolve().parents[1]
            metadata=json.loads((self.build/'provenance.json').read_text())
            runtime=None
            if os.name=='nt':
                compiler=metadata.get('compiler')
                if compiler is None:compiler=json.loads((root/'private/local_environment.json').read_text())['compiler']
                runtime=os.add_dll_directory(str(Path(compiler).parent))
            library=metadata.get('library_file','gyroid_native.dll' if os.name=='nt' else 'libgyroid_native.so')
            lib=C.CDLL(str(self.build/library));ptr=C.POINTER(C.c_double)
            lib.gyroid_initialize.argtypes=[C.c_double];lib.gyroid_initialize.restype=None
            lib.gyroid_reset.argtypes=[];lib.gyroid_reset.restype=None
            lib.gyroid_stage.argtypes=[C.c_double,C.c_int,ptr,ptr,ptr,ptr];lib.gyroid_stage.restype=None
            old=Path.cwd()
            try:os.chdir(self.case);lib.gyroid_initialize(nu)
            finally:os.chdir(old)
            self.response.put((True,None))
            while True:
                command,args=self.request.get()
                try:
                    if command=='close':self.response.put((True,None));return
                    if command=='reset':lib.gyroid_reset();answer=None
                    elif command=='stage':
                        dt,stage,faces=args;arrays=[np.asfortranarray(q,dtype=float).copy(order='F') for q in faces];stage_dt=C.c_double()
                        lib.gyroid_stage(dt,stage,*[q.ctypes.data_as(ptr) for q in arrays],C.byref(stage_dt));answer=(arrays,stage_dt.value)
                    self.response.put((True,answer))
                except BaseException as exc:self.response.put((False,exc))
        except BaseException as exc:self.response.put((False,exc))
    def call(self,command,*args):
        self.request.put((command,args));ok,result=self.response.get()
        if not ok:raise result
        return result
