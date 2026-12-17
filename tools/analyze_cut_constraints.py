"""Audit actual exported IBM equations against conservative moving-cell mass.

Optional simultaneous least-squares solve is a feasibility diagnostic, not an
accepted native flow update or a replacement fan model.
"""
from pathlib import Path
import argparse,os,sys,json,struct,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.sparse import coo_matrix,diags,vstack
from scipy.sparse.linalg import lsmr
from lica_thermal.runner import atomic_json
from lica_thermal.constraint_projection import project_constraints


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--solve',action='store_true');p.add_argument('--iterations',type=int,default=2000);p.add_argument('--pressure-mobility',choices=['lsmr','direct']);a=p.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>5 else cpus[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();case=a.run/'case';raw=(case/'cut_native_constraints.bin').read_bytes()
    if raw[:8]!=b'FANCNST1':raise ValueError('Native constraint version mismatch')
    nx,ny,nz,nrows,nnz=struct.unpack_from('<5q',raw,8);time_s,dt=struct.unpack_from('<2d',raw,48);shape=(nx,ny,nz);face_shapes=[(nx+1,ny,nz),(nx,ny+1,nz),(nx,ny,nz+1)];sizes=[int(np.prod(s)) for s in face_shapes];ndof=sum(sizes);offset=64
    def take(dtype,count):
        nonlocal offset
        q=np.frombuffer(raw,dtype=dtype,count=count,offset=offset).copy();offset+=np.dtype(dtype).itemsize*count;return q
    rows=take('<i8',nnz);cols=take('<i8',nnz);coeff=take('<f8',nnz);target=take('<f8',nrows);locations=take('<i8',4*nrows).reshape((4,nrows),order='F');unforced=take('<f8',ndof);forced=take('<f8',ndof)
    if offset!=len(raw):raise ValueError('Native constraint byte count differs')
    constraints=coo_matrix((coeff,(rows,cols)),shape=(nrows,ndof)).tocsr();constraints.eliminate_zeros()
    ibm_residual=constraints@forced-target;worst=int(np.argmax(abs(ibm_residual)))
    raw=(case/'cut_mass_operator.bin').read_bytes();offset=48
    if raw[:8]!=b'FANMAT01' or struct.unpack_from('<3q',raw,8)!=shape or abs(struct.unpack_from('<d',raw,32)[0]-time_s)>1e-12:raise ValueError('Native mass/IBM snapshots differ')
    nc=int(np.prod(shape));ao,an,ro,rn=[take('<f8',nc).reshape(shape,order='F') for _ in range(4)]
    rface=[take('<f8',n).reshape(s,order='F') for n,s in zip(sizes,face_shapes)];beta=[take('<f8',n).reshape(s,order='F') for n,s in zip(sizes,face_shapes)];known_offset=[take('<f8',n).reshape(s,order='F') for n,s in zip(sizes,face_shapes)]
    if offset!=len(raw):raise ValueError('Native mass operator byte count differs')
    spec=json.loads((a.run/'input.json').read_text(encoding='utf-8'));edges=[np.linspace(lo,hi,n+1)*.001 for lo,hi,n in zip(spec['mesh']['lower_mm'],spec['mesh']['upper_mm'],shape)];widths=[np.diff(e) for e in edges];volume=widths[0][:,None,None]*(widths[1][None,:,None]*widths[2][None,None,:]);cell_ids=np.arange(nc).reshape(shape,order='F')
    br=[];bc=[];bv=[];constant=np.zeros(shape);start=0;active=ao+an>0;mobility=[]
    for d,(rho,b,off,dim) in enumerate(zip(rface,beta,known_offset,face_shapes)):
        h=widths.copy();h[d]=np.ones(dim[d]);area=h[0][:,None,None]*h[1][None,:,None]*h[2][None,None,:];value=rho*b*area;face_ids=np.arange(start,start+sizes[d]).reshape(dim,order='F');start+=sizes[d]
        lower=[slice(None)]*3;upper=lower.copy();lower[d]=slice(None,-1);upper[d]=slice(1,None)
        for selection,sign in [(lower,-1.),(upper,1.)]:
            br.append(cell_ids.ravel(order='F'));bc.append(face_ids[tuple(selection)].ravel(order='F'));bv.append(sign*value[tuple(selection)].ravel(order='F'))
        constant+=np.diff(rho*off*area,axis=d);active|=b[tuple(lower)]+b[tuple(upper)]>0
        distance=np.r_[widths[d][0]/2,(widths[d][:-1]+widths[d][1:])/2,widths[d][-1]/2]
        ds=[1,1,1];ds[d]=len(distance)
        # H D_mass^T p = -dt/rho * grad(p), including half-cell
        # pressure-opening distances. Closed faces have no mass column;
        # their finite fictitious-domain mobility enforces actual IBM only.
        mobility.append((dt/(rho*rho*np.where(b>0,b,1.)*area*distance.reshape(ds))).ravel(order='F'))
    matrix=coo_matrix((np.concatenate(bv),(np.concatenate(br),np.concatenate(bc))),shape=(nc,ndof)).tocsr();matrix.eliminate_zeros()
    wanted=-((an*rn-ao*ro)*volume/dt+constant).ravel(order='F');active=active.ravel(order='F');mass=matrix[active];rhs=wanted[active];row_norm=np.sqrt(np.asarray(mass.multiply(mass).sum(axis=1)).ravel())
    mass_velocity_scale=np.maximum(row_norm,1e-300);mass_residual=mass@forced-rhs
    row_nnz=np.diff(constraints.indptr);single=np.flatnonzero(row_nnz==1);known=np.zeros(ndof,dtype=bool);known_value=np.zeros(ndof)
    for row in single:
        at=constraints.indptr[row];col=constraints.indices[at];value=target[row]/constraints.data[at]
        if known[col] and abs(known_value[col]-value)>1e-12:raise ValueError('Conflicting native single-node IBM constraints')
        known[col]=True;known_value[col]=value
    free_columns=~known;free_mass=mass[:,free_columns];free_count=np.diff(free_mass.indptr);fully_fixed=(free_count==0)&(row_norm>0)
    fixed_defect=mass@known_value-rhs;fixed_errors=abs(fixed_defect)/mass_velocity_scale
    fixed_indices=np.flatnonzero(fully_fixed);worst_fixed=fixed_indices[np.argsort(fixed_errors[fixed_indices])[-8:][::-1]] if len(fixed_indices) else []
    active_ids=np.flatnonzero(active);fixed_details=[]
    for row in worst_fixed:
        index=np.unravel_index(active_ids[row],shape,order='F');fixed_details.append(dict(cell_ijk_0=list(map(int,index)),centre_m=[float(.5*(edges[d][index[d]]+edges[d][index[d]+1])) for d in range(3)],fluid_fraction_old=float(ao[index]),fluid_fraction_new=float(an[index]),mass_defect_kg_s=float(fixed_defect[row]),equivalent_velocity_defect_m_s=float(fixed_errors[row])))
    result=dict(time_s=time_s,dt_s=dt,velocity_unknowns=ndof,IBM_equations=nrows,active_mass_equations=mass.shape[0],native_preprojection_IBM_max_residual_m_s=float(np.max(abs(ibm_residual))),worst_IBM_native_location=locations[:,worst].tolist(),
                preprojection_mass_max_defect_kg_s=float(np.max(abs(mass_residual))),preprojection_mass_equivalent_velocity_max_m_s=float(np.max(abs(mass_residual)/mass_velocity_scale)),fully_prescribed_mass_rows=int(fully_fixed.sum()),max_fully_prescribed_mass_equivalent_velocity_defect_m_s=float(np.max(fixed_errors[fully_fixed],initial=0.)),worst_fully_prescribed_cells=fixed_details,
                scope='Exact exported native IBM equations and cut-face continuity operator. Reveals whether point-value IBM and proposed physical-face flux representation are compatible; no flow solution is accepted by this diagnostic.')
    atomic_json(a.output/'audit.json',result)
    if a.solve:
        cnorm=np.sqrt(np.asarray(constraints.multiply(constraints).sum(axis=1)).ravel());system=vstack([diags(1/cnorm)@constraints,diags(1/mass_velocity_scale)@mass],format='csr');desired=np.r_[target/cnorm,rhs/mass_velocity_scale]
        correction=lsmr(system,desired-system@unforced,atol=1e-12,btol=1e-12,conlim=1e12,maxiter=a.iterations)
        solution=unforced+correction[0];ires=constraints@solution-target;mres=mass@solution-rhs
        result['simultaneous_feasibility']=dict(stop_code=int(correction[1]),iterations=int(correction[2]),norm_residual=float(correction[3]),max_IBM_residual_m_s=float(np.max(abs(ires))),max_mass_residual_kg_s=float(np.max(abs(mres))),max_mass_equivalent_velocity_defect_m_s=float(np.max(abs(mres)/mass_velocity_scale)),accepted_flow=False)
        np.savez_compressed(a.output/'unaccepted_simultaneous_candidate.npz',velocity=solution,IBM_residual_m_s=ires,mass_residual_kg_s=mres)
    if a.pressure_mobility:
        system=vstack([constraints,mass],format='csr');desired=np.r_[target,rhs]
        solution,dual,stats=project_constraints(system,desired,unforced,np.concatenate(mobility),maxiter=a.iterations,method=a.pressure_mobility)
        ires=constraints@solution-target;mres=mass@solution-rhs
        pressure=np.zeros(nc);pressure[active]=dual[nrows:]
        result['pressure_mobility_projection']=dict(stats,max_IBM_residual_m_s=float(np.max(abs(ires))),max_mass_residual_kg_s=float(np.max(abs(mres))),max_mass_residual_kg_m3_s=float(np.max(abs(mres)/volume.ravel(order='F')[active])),max_pressure_correction_Pa=float(np.max(abs(pressure))),min_positive_aperture=float(min(np.min(b[b>0]) for b in beta)),accepted_flow=False)
        np.savez_compressed(a.output/'unaccepted_pressure_mobility_candidate.npz',velocity=solution,pressure_correction_Pa=pressure.reshape(shape,order='F'),IBM_reaction_multiplier=dual[:nrows],IBM_residual_m_s=ires,mass_residual_kg_s=mres)
    result['elapsed_s']=time.monotonic()-started;atomic_json(a.output/'result.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
