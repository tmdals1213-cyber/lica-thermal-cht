"""One-way tracking with perfect sticking, thermal-only deposit sensitivity."""
import argparse,json
from pathlib import Path
import numpy as np
from .wetting import sha,atomic_json
from lica_thermal.particles import track,deposit
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_cut_cht import solve


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ref',type=Path,default=Path('verification/vof_gyroid_live_005'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    d=args.ref
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    g=GyroidCut.load(d/'geometry.npz',json.loads((d/'geometry_audit.json').read_text()))
    flux=[]
    for name in ('hot','cold'):
        path=d/(name+'_checkpoint.npz')
        if sha(path)!=json.loads((d/(name+'_complete.json')).read_text())['checkpoint_sha256']:
            raise RuntimeError('Flow checkpoint differs')
        with np.load(path) as z:
            flux.append([z[f'volume_flux_{j}'] for j in range(3)])
            if name=='hot':
                velocity=[z[f'velocity_{j}'] for j in range(3)]
    reference=json.loads((d/'result.json').read_text())
    T,clean=solve(g,*flux)
    if abs(clean['heat_transfer_W']-reference['heat_transfer_W'])>1.e-8:
        raise RuntimeError('Clean CHT replay differs')
    N=4096
    inlet_m3_s=float(np.maximum(flux[0][0][0],0).sum())
    concentration=.0005  # kg/m3 = 0.5 mg/L
    duration=8.*3600
    kg_per_sample=inlet_m3_s*concentration*duration/N
    rows=[]
    for diam,dt in ((5,.005),(20,.005),(20,.0025),(40,.005)):
        pt,r=track(g,velocity,flux[0],diam*1.e-6,2300.,N,193,dt,16.)
        hits=pt['final'][pt['status']==3]
        thickness,resistance=deposit(g,hits,kg_per_sample,1500.,.15)
        T1,dirty=solve(g,*flux,fouling_m2K_W=resistance)
        assert r['stuck']+r['outlet']+r['backflow']+r['remaining']==N
        r.update(Q_clean_W=clean['heat_transfer_W'],Q_fouled_W=dirty['heat_transfer_W'],
                 weight_kg=kg_per_sample,exposure_s=duration,concentration_kg_m3=concentration,
                 deposited_kg=float(r['stuck']*kg_per_sample),max_thickness_m=float(thickness.max()),
                 heat_defect=dirty['relative_heat_balance'],material_k_W_mK=.15,bulk_kg_m3=1500.)
        np.savez_compressed(out/f'particles_{diam}_{dt}.npz',**pt,thickness=thickness,
                            resistance=resistance,T_clean=T,T_dirty=T1)
        rows.append(r)
        atomic_json(out/'result.json',rows)
        print(diam,dt,r['stuck'],r['remaining'],r['Q_clean_W'],r['Q_fouled_W'],r['max_thickness_m'],flush=True)


if __name__=='__main__':
    main()
