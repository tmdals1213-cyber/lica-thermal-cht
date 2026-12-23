"""Regression: importing build utilities must preserve caller thread allocation."""
import os,subprocess,sys,unittest
from pathlib import Path
class NativeImportTests(unittest.TestCase):
 def test_import_preserves_thread_environment(self):
  root=Path(__file__).resolve().parents[1]
  code="import os,sys;sys.path[:0]=['tools','.']; before={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OMP_DYNAMIC','OMP_STACKSIZE','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']};import build_gyroid_native;after={k:os.environ.get(k) for k in before};assert after==before,(before,after)"
  for threads in (1,4,16):
   env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_DYNAMIC='FALSE',OMP_STACKSIZE='48M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS=str(threads))
   subprocess.run([sys.executable,'-c',code],cwd=root,env=env,check=True)
if __name__=='__main__':unittest.main()
