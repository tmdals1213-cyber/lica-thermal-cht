"""Time-dependent conservative energy with a cell-local phase-block preconditioner.
The current air flux and timestep enter the implicit operator at every step.
A checked full direct solve is the fallback. No temperature clipping.
"""
from common import *
from thermal import CutCooling
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import gmres,LinearOperator
from lica_thermal.pressure_direct import factorize
class TransientCooling(CutCooling):
 def __init__(self,g,rpm,dt_ref,threads=16,backend='pardiso'):
  zero=[np.zeros_like(a[1]) for a in g.faces]
  super().__init__(g,zero,rpm,dt_ref,direct_backend=backend,threads=threads)
  self.threads=threads;self.backend=backend;self.fixed_operator=self.operator;self.reference_factor=self.factor;self.linear_refreshes=0;self.linear_iterations=0;self.linear_steps=0
  self.edge_data=[];self.boundary_data=[];self.n=len(self.capacity)
  pairs,inverse=np.unique(np.column_stack([self.interface_solid,self.interface_air]),axis=0,return_inverse=True);self.pair_s=pairs[:,0];self.pair_f=pairs[:,1];self.pair_G=np.bincount(inverse,weights=self.interface_G)
  cell=self.local[self.nc+np.arange(self.nc)].reshape(g.shape)
  for d,area in enumerate(g.faces):
   low=[slice(None)]*3;high=low.copy();f=low.copy();low[d]=slice(None,-1);high[d]=slice(1,None);f[d]=slice(1,-1)
   i,j=cell[tuple(low)].ravel(),cell[tuple(high)].ravel();face_ids=np.arange(area[1].size).reshape(area[1].shape)[tuple(f)].ravel()
   good=(i>=0)&(j>=0)&(area[1][tuple(f)].ravel()>0)
   self.edge_data.append((d,i[good],j[good],face_ids[good],face_ids[~good]))
   for side,index in [(0,0),(1,-1)]:
    sl=[slice(None)]*3;sl[d]=index;idx=cell[tuple(sl)].ravel();face_ids=np.arange(area[1].size).reshape(area[1].shape)[tuple(sl)].ravel()
    self.boundary_data.append((d,idx,face_ids,-1 if side==0 else 1))
 def transport(self,flux):
  donors=[];receivers=[];rates=[];rho_cp=CFG['air']['rho_kg_m3']*CFG['air']['cp_J_kgK'];boundary=np.zeros(self.n);incoming=np.zeros(self.n)
  for d,i,j,ids,bad in self.edge_data:
   q=flux[d].ravel()
   if np.any(q[bad]!=0):raise ValueError('Air heat flux touches an absent phase')
   v=q[ids];donors.append(np.where(v>=0,i,j));receivers.append(np.where(v>=0,j,i));rates.append(abs(v)*rho_cp)
  for d,i,ids,sign in self.boundary_data:
   q=sign*flux[d].ravel()[ids]
   if np.any(q[i<0]!=0):raise ValueError('Boundary heat flux touches an absent phase')
   good=i>=0;np.add.at(boundary,i[good],np.maximum(q[good],0)*rho_cp);np.add.at(incoming,i[good],np.maximum(-q[good],0)*rho_cp)
  donor=np.concatenate(donors);recv=np.concatenate(receivers);rate=np.concatenate(rates)
  out=np.bincount(donor,weights=rate,minlength=self.n)+boundary
  return donor,recv,rate,out,boundary,incoming
 def advance(self,theta,time_s,dt,flux,force_direct=False):
  donor,recv,rate,out,boundary,incoming=self.transport(flux);mass=self.capacity/dt;rhs=mass*theta;K=self.fixed_operator
  def apply(v):return mass*v+K@v+out*v-np.bincount(recv,weights=rate*v[donor],minlength=self.n)
  diagonal=mass+K.diagonal()+out
  if np.any(diagonal<=0):raise ValueError('Nonpositive thermal equation diagonal')
  A=LinearOperator((self.n,self.n),matvec=lambda v:apply(v)/diagonal,dtype=float)
  gs=self.pair_G/diagonal[self.pair_s];gf=self.pair_G/diagonal[self.pair_f];determinant=1-gs*gf
  if np.any(determinant<=0):raise RuntimeError('Nonpositive local phase-coupling block')
  def local_precondition(v):
   out=v.copy();out[self.pair_s]=(v[self.pair_s]+gs*v[self.pair_f])/determinant;out[self.pair_f]=(v[self.pair_f]+gf*v[self.pair_s])/determinant;return out
  M=LinearOperator(A.shape,matvec=local_precondition,dtype=float)
  count=[0]
  def cb(_):count[0]+=1
  if force_direct:info=1;new=theta.copy()
  else:new,info=gmres(A,rhs/diagonal,x0=theta,M=M,rtol=1e-12,atol=0.,restart=24,maxiter=4,callback=cb,callback_type='pr_norm')
  self.linear_iterations+=count[0];residual=apply(new)-rhs
  scaled=float(np.max(abs(residual))/max(float(np.max(abs(rhs))),1e-30))
  if info or not np.isfinite(new).all() or scaled>1e-9 or new.min()<-1e-6 or new.max()>self.initial.max()+1e-6:
   current=(K+diags(mass+out)-coo_matrix((rate,(recv,donor)),shape=(self.n,self.n)).tocsr()).tocsc()
   previous=self.reference_factor;self.reference_factor=factorize(current,self.backend,self.threads);self.factor=self.reference_factor
   new=self.reference_factor.solve(rhs);self.linear_refreshes+=1
   if hasattr(previous,'close'):previous.close()
   residual=apply(new)-rhs;scaled=float(np.max(abs(residual))/max(float(np.max(abs(rhs))),1e-30))
  if not np.isfinite(new).all() or new.min()<-1e-6 or new.max()>self.initial.max()+1e-6 or scaled>1e-9:raise RuntimeError('Transient thermal bound or equation check failed')
  out_power=float(boundary@new);before=float(self.capacity@theta);total=float(self.capacity@new);defect=total-before+dt*out_power
  if abs(defect)>1e-7*max(self.initial_energy,1.):raise RuntimeError('Transient thermal energy balance failed')
  es=float(self.capacity[self.solid]@new[self.solid]);mean=es/self.capacity[self.solid].sum();oldmean=float(self.capacity[self.solid]@theta[self.solid]/self.capacity[self.solid].sum())
  qsf=float(np.sum(self.interface_G*(new[self.interface_solid]-new[self.interface_air])))
  wall=(new[self.interface_solid]/self.interface_rs+new[self.interface_air]/self.interface_rf)/(1/self.interface_rs+1/self.interface_rf)
  self.cumulative_out+=out_power*dt;self.cumulative_interface+=qsf*dt
  row=dict(time_s=time_s,solid_mean_C=mean+self.ambient-273.15,solid_max_C=float(new[self.solid].max()+self.ambient-273.15),surface_mean_C=float(np.average(wall,weights=self.area)+self.ambient-273.15),surface_max_C=float(wall.max()+self.ambient-273.15),cooling_rate_K_s=(oldmean-mean)/dt,solid_to_air_W=qsf,air_out_excess_W=out_power,solid_removed_J=self.initial_solid_energy-es,total_energy_defect_J=defect,scaled_thermal_residual=scaled,cumulative_out_J=self.cumulative_out,minimum_C=float(new.min()+self.ambient-273.15),thermal_krylov_iterations=count[0],thermal_factor_refreshes=self.linear_refreshes)
  self.linear_steps+=1
  return new,row,wall+self.ambient
