"""Model-vs-DNS comparison, separate from discrete solver verification."""
from pathlib import Path
import argparse,hashlib,json,re,sys,os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    ref=ROOT/'reference/MKM1999/chan395.means';header=ref.read_text();dns=np.loadtxt(ref)
    retau=float(re.search(r'^# Re_tau\s*=\s*([0-9.]+)',header,re.MULTILINE).group(1));spec=json.loads((a.run/'case.json').read_text())
    if abs(spec['friction_reynolds_number']-retau)>1e-8:raise ValueError('RANS and DNS friction Reynolds numbers differ')
    n=max(spec['grids']);profile=np.load(a.run/f'ny{n}/fields.npz');y=profile['y_m']/spec['half_height_m']
    target=np.interp(y,dns[:,0],dns[:,2]);uplus=profile['u_plus'];width=np.diff(profile['edges_m'])/spec['half_height_m']
    difference=uplus-target
    ub_dns=float(np.trapezoid(dns[:,2],dns[:,0]));ub_rans=float(np.sum(uplus*width))
    report={'status':'compared','reference_Re_tau':retau,'native_LICA_RANS_validation':False,
            'weighted_velocity_relative_L2':float(np.sqrt(np.sum(width*difference**2)/np.sum(width*target**2))),
            'maximum_absolute_u_plus_difference':float(abs(difference).max()),
            'dns_bulk_u_plus':ub_dns,'rans_bulk_u_plus':ub_rans,'bulk_velocity_relative_difference':ub_rans/ub_dns-1,
            'interpretation':'RANS model discrepancy plus discretization error. DNS is not an exact SST solution; no universal model accuracy claim.',
            'reference_source':'https://torroja.dmt.upm.es/turbdata/agard/chapter5/PCH10/chan395/profiles/chan395.means',
            'reference_sha256':hashlib.sha256(ref.read_bytes()).hexdigest(),'rans_profile_sha256':hashlib.sha256((a.run/f'ny{n}/fields.npz').read_bytes()).hexdigest()}
    atomic_json(ROOT/'verification/rans_channel_dns.json',report);atomic_json(a.run/'dns_comparison.json',report)
    atomic_json(ref.parent/'source.json',{'url':report['reference_source'],'sha256':report['reference_sha256'],
                'reference':'Moser, Kim & Mansour (1999), Physics of Fluids 11, 943-945; data header retains pre-publication 1998 citation',
                'scope':'Public university mirror of DNS statistics, nominal 395, actual Re_tau 392.24'})
    print(json.dumps(report))

if __name__=='__main__':main()
