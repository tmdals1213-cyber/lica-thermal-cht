"""Joint constraint algebra and native pressure-mobility equivalence checks."""
from pathlib import Path
import argparse, os, sys, time
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np, psutil
from scipy.sparse import coo_matrix, vstack
from lica_thermal.constraint_projection import project_constraints
from lica_thermal.moving_mass import MovingMassProjection
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();proc=psutil.Process();cpus=proc.cpu_affinity()
    proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    checks={};details={};dt=.002
    # Three serial faces with unequal densities, areas and cell distances.
    # A prescribed middle-face velocity plus continuity fixes all velocities
    # analytically, independent of the predictor or projection algorithm.
    density=np.array([1.1,1.3,1.2]);area=np.array([.9,.4,.8]);distance=np.array([.4,.9,.5])
    face_coefficient=density*area;mass=coo_matrix([[-face_coefficient[0],face_coefficient[1],0.],
                                                [0.,-face_coefficient[1],face_coefficient[2]]]).tocsr()
    body=coo_matrix([[0.,1.,0.]]).tocsr();matrix=vstack([body,mass],format='csr')
    wanted=np.array([.08,0.,0.]);predictor=np.array([.1,-.2,.05])
    mobility=dt/(density**2*area*distance)
    expected=face_coefficient[1]*.08/face_coefficient
    for method in ['lsmr','direct']:
        velocity,dual,stats=project_constraints(matrix,wanted,predictor,mobility,method=method)
        checks['analytic_joint_mass_body_'+method]=bool(np.max(abs(velocity-expected))<1e-12 and stats['max_stationarity_residual']<1e-12)
        details[method]=dict(stats,max_velocity_error_m_s=float(np.max(abs(velocity-expected))))
    # A 3D nonuniform grid, variable face density and genuine partial apertures:
    # removing IBM must reproduce the independent native pressure kernel.
    edges=[np.array([0.,.007,.018,.04]),np.array([0.,.006,.02]),np.array([0.,.005,.017])]
    widths=[np.diff(e) for e in edges];shape=tuple(len(w) for w in widths)
    nc=int(np.prod(shape));ids=np.arange(nc).reshape(shape,order='F');rng=np.random.default_rng(47)
    volume=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:]
    old=1.18*volume;new=old*(1+2e-5*rng.normal(size=shape));dt=4e-5
    rows=[];cols=[];values=[];mobility=[];predictor=[];coefficients=[];areas=[];sizes=[];face_shapes=[];begin=0
    for d in range(3):
        dims=list(shape);dims[d]+=1;face_shapes.append(tuple(dims));size=int(np.prod(dims));sizes.append(size)
        w=widths.copy();w[d]=np.ones(dims[d]);full=w[0][:,None,None]*w[1][None,:,None]*w[2][None,None,:]
        beta=rng.uniform(.15,1.,dims);density=rng.uniform(.9,1.4,dims);velocity=rng.normal(0,.08,dims)
        if d>0:
            for side in [0,-1]:
                selection=[slice(None)]*3;selection[d]=side;beta[tuple(selection)]=0.;velocity[tuple(selection)]=0.
        area=beta*full;coefficient=density*area;areas.append(area);coefficients.append(coefficient)
        face_ids=np.arange(begin,begin+size).reshape(dims,order='F');begin+=size
        for side,sign in [(slice(None,-1),-1.),(slice(1,None),1.)]:
            selection=[slice(None)]*3;selection[d]=side
            rows.append(ids.ravel(order='F'));cols.append(face_ids[tuple(selection)].ravel(order='F'))
            values.append(sign*coefficient[tuple(selection)].ravel(order='F'))
        distance=np.r_[widths[d][0]/2,.5*(widths[d][:-1]+widths[d][1:]),widths[d][-1]/2];ds=[1,1,1];ds[d]=len(distance)
        mobility.append((dt/(density**2*np.where(beta>0,beta,1.)*full*distance.reshape(ds))).ravel(order='F'))
        predictor.append(velocity.ravel(order='F'))
    matrix=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(nc,begin)).tocsr()
    wanted=-(new-old).ravel(order='F')/dt
    velocity,pressure,stats=project_constraints(matrix,wanted,np.concatenate(predictor),np.concatenate(mobility))
    predicted=[q.reshape(s,order='F')*c*dt for q,s,c in zip(predictor,face_shapes,coefficients)]
    native_mass,native_pressure,audit=MovingMassProjection(args.build).project(edges,predicted,dt,old,new,areas,tolerance=1e-12)
    begin=0;differences=[]
    for n,s,c,ref in zip(sizes,face_shapes,coefficients,native_mass):
        computed=velocity[begin:begin+n].reshape(s,order='F')*c*dt;begin+=n
        differences.append(float(np.max(abs(computed-ref))))
    pressure_difference=float(np.max(abs(pressure.reshape(shape,order='F')-native_pressure)))
    checks['same_native_variable_density_aperture_pressure']=pressure_difference<1e-8
    checks['same_native_conservative_face_flux']=max(differences)<1e-16
    checks['simultaneous_stationarity']=stats['max_stationarity_residual']<1e-10
    details['native_equivalence']=dict(stats,max_pressure_difference_Pa=pressure_difference,
        max_integrated_mass_flux_difference_kg=max(differences),native_audit=audit)
    result=dict(passed=all(checks.values()),checks=checks,details=details,elapsed_s=time.monotonic()-started,
        source_sha256={n:sha(ROOT/n) for n in ['tools/verify_constraint_projection.py','lica_thermal/constraint_projection.py']},
        scope='Linear joint mass/body projection with positive mobility. Native pressure/flux equivalence and independent serial constraint oracle; no full moving fan step or CHT acceptance.')
    atomic_json(args.output/'result.json',result);print(result)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
