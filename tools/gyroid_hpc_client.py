"""Read/fetch explicitly registered PBS jobs. Passwords are never stored.

Usage: python tools/gyroid_hpc_client.py status --receipt private/...json
Interactive password prompt by default; --password-stdin for a controlled pipe.
Only registered case directories are read. Completed artifacts are copied into
fresh local folders; this tool never cancels jobs or edits remote source files.
"""
from pathlib import Path, PurePosixPath
import argparse, getpass, json, shlex, stat, sys, hashlib
import paramiko
ROOT=Path(__file__).resolve().parents[1]


def read_json(sftp,path):
    try:
        with sftp.open(path,'r') as f:return json.load(f)
    except FileNotFoundError:return None


def fetch(sftp,remote,local,manifest):
    local.mkdir(parents=True,exist_ok=False)
    for item in sftp.listdir_attr(remote):
        name=item.filename
        if name in ('.','..') or '/' in name or '\\' in name:raise ValueError('Unsafe artifact name')
        src=remote+'/'+name;dest=local/name
        if stat.S_ISDIR(item.st_mode):fetch(sftp,src,dest,manifest)
        elif stat.S_ISREG(item.st_mode):
            if item.st_size>150*1024**2:raise ValueError('Oversize artifact; fetch deliberately')
            sftp.get(src,str(dest));manifest[str(dest.relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(dest.read_bytes()).hexdigest()
        else:raise ValueError('Unexpected artifact type')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['status','fetch'])
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--password-stdin',action='store_true');p.add_argument('--case');a=p.parse_args()
    r=json.loads(a.receipt.read_text());password=sys.stdin.readline().rstrip('\r\n') if a.password_stdin else getpass.getpass('SSH password: ')
    c=paramiko.SSHClient();c.load_host_keys(str(ROOT/'private/gyroid_server_known_hosts'))
    try:
        c.connect(r['host'],username='MFL',password=password,timeout=12,look_for_keys=False,allow_agent=False);password=None
        s=c.open_sftp();summary=[]
        for job in r['jobs']:
            if a.case and job['case']!=a.case:continue
            remote=job['path']
            if PurePosixPath(remote).parent!=PurePosixPath(r['remote_root']):raise ValueError('Case outside registered campaign')
            state=read_json(s,remote+'/runs/result/status.json')
            _,out,err=c.exec_command('qstat -f '+shlex.quote(job['job_id']),timeout=15)
            scheduler=out.read().decode();scheduler_error=err.read().decode()
            if state:
                job['state']=state['state'];job['last_solver_status']=state
            job['last_scheduler_status']=scheduler;job['last_scheduler_error']=scheduler_error
            record={k:job[k] for k in ('case','job_id','state','n','mass_flow_kg_s')}
            if state:record.update({k:state[k] for k in ('elapsed_s','iteration','flow_fraction','nonlinear_residual','heat_transfer_W','error') if k in state})
            if a.action=='fetch' and state and state['state'] in ('complete','failed') and not job.get('local_download'):
                dest=ROOT/'runs'/('gyroid_hpc_001_'+job['case']);manifest={}
                fetch(s,remote+'/runs/result',dest,manifest)
                for name in ('run.log','package.json','environment.json'):
                    try:s.get(remote+'/'+name,str(dest/name))
                    except FileNotFoundError:continue
                    manifest[str((dest/name).relative_to(ROOT))]=hashlib.sha256((dest/name).read_bytes()).hexdigest()
                (dest/'download_manifest.json').write_text(json.dumps(manifest,indent=2))
                job['local_download']=str(dest);record['download']=str(dest)
            summary.append(record)
        a.receipt.write_text(json.dumps(r,indent=2));print(json.dumps(summary,indent=2));s.close()
    finally:c.close()


if __name__=='__main__':main()
