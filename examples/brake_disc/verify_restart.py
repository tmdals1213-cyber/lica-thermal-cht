"""Fresh 4+4-step restart versus eight uninterrupted native CFD/CHT steps."""
from pathlib import Path
import argparse,json,os,subprocess,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',BRAKE_DIRECT_BACKEND='pardiso_spd',PYTHONDONTWRITEBYTECODE='1')
commands=[('verify_full',8,False),('verify_split',4,False),('verify_split',4,True)]
for name,steps,resume in commands:
 command=[sys.executable,str(HERE/'src/run_transient.py'),'--rpm','600','--threads',str(a.threads),'--spacing','.016','--run-name',name,'--stop-after',str(steps)]
 if resume:command.append('--resume')
 subprocess.run(command,env=env,check=True)
with np.load(HERE/'runs/verify_full/checkpoint.npz',allow_pickle=False) as full,np.load(HERE/'runs/verify_split/checkpoint.npz',allow_pickle=False) as split:
 differences={k:float(np.max(abs(full[k]-split[k]))) for k in ('theta','velocity_0','velocity_1','velocity_2','time_s','cumulative_out_J','cumulative_interface_J')}
 assert int(full['step'])==int(split['step'])==8
 assert differences['theta']<1e-8 and max(differences[k] for k in ('velocity_0','velocity_1','velocity_2'))<1e-10
 assert differences['time_s']<1e-14 and max(differences[k] for k in ('cumulative_out_J','cumulative_interface_J'))<1e-8
report=dict(passed=True,steps=8,rpm=600,threads=a.threads,differences=differences,scope='Same final source/configuration and native binary, physical checkpoint plus fluid/solid energy and cumulative balances restored')
(HERE/'qa').mkdir(exist_ok=True);(HERE/'qa/restart_public.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
