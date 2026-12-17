"""Step the real LICA rotor interactively in a dedicated large-stack thread.

This is a coupling interface, not a new solver or a thermal feedback claim.
One instance per process; all native calls are serialized. No other native
context should share this process because the original code owns global state.
"""
from pathlib import Path
import ctypes as C,json,os,queue,threading
import numpy as np


class LiveFan:
    _used=False
    def __init__(self,build,case):
        if LiveFan._used:raise RuntimeError('The native fan supports one context per process')
        LiveFan._used=True
        self.build=Path(build).resolve();self.case=Path(case).resolve()
        self.metadata=json.loads((self.build/'live_provenance.json').read_text());self.shape=tuple(self.metadata['grid_cells'])
        self.requests=queue.Queue();self.responses=queue.Queue();self.closed=False
        old_stack=threading.stack_size(32*1024**2)
        try:self.worker=threading.Thread(target=self._worker,daemon=True);self.worker.start()
        finally:threading.stack_size(old_stack)
        self._call('initialize')

    def _worker(self):
        try:
            cfg=json.loads((Path(__file__).resolve().parents[1]/'private/local_environment.json').read_text())
            runtime=os.add_dll_directory(str(Path(cfg['compiler']).parent)) if os.name=='nt' else None
            lib=C.CDLL(str(self.build/'fan_live.dll'));ptr=C.POINTER(C.c_double)
            lib.fan_api_initialize.argtypes=[];lib.fan_api_initialize.restype=None
            lib.fan_api_close.argtypes=[];lib.fan_api_close.restype=None
            lib.fan_api_advance.argtypes=[C.c_double,ptr,ptr];lib.fan_api_advance.restype=None
            lib.fan_api_fields.argtypes=[ptr]*6;lib.fan_api_fields.restype=None
            if self.metadata.get('density_API'):
                iptr=C.POINTER(C.c_int)
                lib.fan_density_configure.argtypes=[iptr,iptr];lib.fan_density_configure.restype=None
                lib.fan_density_trial.argtypes=[ptr,ptr,iptr];lib.fan_density_trial.restype=None
                lib.fan_density_mass_fields.argtypes=[ptr]*4;lib.fan_density_mass_fields.restype=None
                lib.fan_api_commit.argtypes=[];lib.fan_api_commit.restype=None
                if self.metadata.get('checkpoint_API'):
                    lib.fan_api_checkpoint.argtypes=[];lib.fan_api_checkpoint.restype=None
                if self.metadata.get('pressure_mixing_API'):
                    lib.fan_density_pressure_iterate.argtypes=[ptr,ptr,iptr];lib.fan_density_pressure_iterate.restype=None
                    lib.fan_density_set_pressure_iterate.argtypes=[ptr,iptr];lib.fan_density_set_pressure_iterate.restype=None
                if self.metadata.get('moving_geometry_API'):
                    if self.metadata.get('moving_geometry_API_version')!=2:raise ValueError('Unsupported preliminary moving geometry ABI')
                    lib.fan_moving_enable.argtypes=[ptr,iptr];lib.fan_moving_enable.restype=None
                    lib.fan_moving_interval.argtypes=[ptr]*11+[C.c_double,C.c_double,iptr];lib.fan_moving_interval.restype=None
                if self.metadata.get('joint_projection_API'):
                    lib.fan_joint_prepare.argtypes=[ptr,iptr];lib.fan_joint_prepare.restype=None
                    lib.fan_joint_apply.argtypes=[ptr]*5+[iptr];lib.fan_joint_apply.restype=None
            if self.metadata.get('moving_SST_stress_API'):
                lib.fan_sst_set.argtypes=[ptr,C.c_double,iptr];lib.fan_sst_set.restype=None
                lib.fan_sst_get.argtypes=[ptr,ptr];lib.fan_sst_get.restype=None
            if self.metadata.get('moving_nonlinear_stress_API'):
                lib.fan_tensor_set.argtypes=[ptr,C.c_double,iptr];lib.fan_tensor_set.restype=None
                lib.fan_tensor_get.argtypes=[ptr]*4;lib.fan_tensor_get.restype=None
            while True:
                command,args=self.requests.get();cwd=Path.cwd()
                try:
                    os.chdir(self.case)
                    if command=='initialize':lib.fan_api_initialize();result=None
                    elif command=='advance':
                        now=C.c_double();dt=C.c_double();lib.fan_api_advance(float(args[0]),C.byref(now),C.byref(dt));result=(now.value,dt.value)
                    elif command=='fields':
                        arrays=[]
                        for axis in range(3):shape=list(self.shape);shape[axis]+=1;arrays.append(np.empty(shape,dtype=np.float64,order='F'))
                        arrays.append(np.empty(self.shape,dtype=np.float64,order='F'));now=C.c_double();angle=C.c_double()
                        lib.fan_api_fields(*[a.ctypes.data_as(ptr) for a in arrays],C.byref(now),C.byref(angle));result=(*arrays,now.value,angle.value)
                    elif command=='density_configure':
                        info=C.c_int();lib.fan_density_configure(args[0].ctypes.data_as(iptr),C.byref(info))
                        if info.value:raise ValueError(f'Native density region rejected: {info.value}')
                        result=None
                    elif command=='density_trial':
                        diagnostics=np.empty(self.metadata.get('density_diagnostics',4));info=C.c_int();lib.fan_density_trial(args[0].ctypes.data_as(ptr),diagnostics.ctypes.data_as(ptr),C.byref(info))
                        if info.value:raise RuntimeError(f'Native physical density trial rejected: {info.value}')
                        result=dict(zip(['max_native_mass_residual_kg_m3_s','net_native_mass_residual_kg_s','net_IBM_mass_source_kg_s','native_mass_storage_rate_kg_s','pressure_increment_Pa','fluid_pressure_increment_Pa','solid_pressure_increment_Pa','fluid_velocity_iteration_change_m_s','IBM_interpolation_residual_m_s','IBM_inner_residual_m_s','opening_density_mismatch_kg_m3','moving_GCL_relative'],map(float,diagnostics)))
                    elif command=='moving_enable':
                        info=C.c_int();lib.fan_moving_enable(args[0].ctypes.data_as(ptr),C.byref(info))
                        if info.value:raise ValueError(f'Native moving geometry initialization rejected: {info.value}')
                        result=None
                    elif command=='joint_prepare':
                        info=C.c_int();lib.fan_joint_prepare(args[0].ctypes.data_as(ptr),C.byref(info))
                        if info.value:raise RuntimeError(f'Native joint preparation rejected: {info.value}')
                        result=None
                    elif command=='joint_apply':
                        diagnostics=np.empty(12);info=C.c_int()
                        lib.fan_joint_apply(*[q.ctypes.data_as(ptr) for q in args],diagnostics.ctypes.data_as(ptr),C.byref(info))
                        result=dict(zip(['max_native_mass_residual_kg_m3_s','net_native_mass_residual_kg_s','net_IBM_mass_source_kg_s','native_mass_storage_rate_kg_s','pressure_increment_Pa','fluid_pressure_increment_Pa','solid_pressure_increment_Pa','fluid_velocity_iteration_change_m_s','IBM_interpolation_residual_m_s','IBM_inner_residual_m_s','opening_density_mismatch_kg_m3','moving_GCL_relative'],map(float,diagnostics)))
                        if info.value:raise RuntimeError(f'Native joint application rejected: {info.value}; {result}')
                    elif command=='moving_interval':
                        info=C.c_int();lib.fan_moving_interval(*[q.ctypes.data_as(ptr) for q in args[:11]],float(args[11]),float(args[12]),C.byref(info))
                        if info.value:raise ValueError(f'Native moving interval/GCL rejected: {info.value}')
                        result=None
                    elif command=='mass_fields':
                        arrays=[]
                        for axis in range(3):shape=list(self.shape);shape[axis]+=1;arrays.append(np.empty(shape,dtype=np.float64,order='F'))
                        arrays.append(np.empty(self.shape,dtype=np.float64,order='F'))
                        lib.fan_density_mass_fields(*[a.ctypes.data_as(ptr) for a in arrays]);result=arrays
                    elif command=='pressure_iterate':
                        arrays=[np.empty(self.shape,dtype=np.float64,order='F') for _ in range(2)];info=C.c_int()
                        lib.fan_density_pressure_iterate(*[a.ctypes.data_as(ptr) for a in arrays],C.byref(info))
                        if info.value:raise RuntimeError(f'No current pressure trial: {info.value}')
                        result=arrays
                    elif command=='set_pressure_iterate':
                        info=C.c_int();lib.fan_density_set_pressure_iterate(args[0].ctypes.data_as(ptr),C.byref(info))
                        if info.value:raise RuntimeError(f'Invalid pressure iteration state: {info.value}')
                        result=None
                    elif command=='sst_set':
                        info=C.c_int();lib.fan_sst_set(args[0].ctypes.data_as(ptr),float(args[1]),C.byref(info))
                        if info.value:raise ValueError(f'Native SST stress state rejected: {info.value}')
                        result=None
                    elif command=='sst_get':
                        viscosity=np.empty(self.shape,dtype=np.float64,order='F');audit=np.empty(4)
                        lib.fan_sst_get(viscosity.ctypes.data_as(ptr),audit.ctypes.data_as(ptr));result=(viscosity,dict(zip(['time_s','active','max_nu_t_m2_s','max_mu_t_Pa_s'],map(float,audit))))
                    elif command=='tensor_set':
                        info=C.c_int();lib.fan_tensor_set(args[0].ctypes.data_as(ptr),float(args[1]),C.byref(info))
                        if info.value:raise ValueError(f'Native nonlinear stress rejected: {info.value}')
                        result=None
                    elif command=='tensor_get':
                        arrays=[]
                        for axis in range(3):shape=list(self.shape);shape[axis]+=1;arrays.append(np.empty(shape,dtype=np.float64,order='F'))
                        audit=np.empty(5);lib.fan_tensor_get(*[a.ctypes.data_as(ptr) for a in arrays],audit.ctypes.data_as(ptr))
                        result=(arrays,dict(zip(['time_s','active','max_dynamic_stress_Pa','max_acceleration_m_s2','physical_applications'],map(float,audit))))
                    elif command=='commit':lib.fan_api_commit();result=None
                    elif command=='checkpoint':lib.fan_api_checkpoint();result=None
                    elif command=='close':lib.fan_api_close();result=None
                    else:raise ValueError('Unknown live fan request')
                    response=(True,result)
                except BaseException as exc:response=(False,exc)
                finally:os.chdir(cwd)
                self.responses.put(response)
                if command=='close':return
        except BaseException as exc:self.responses.put((False,exc))

    def _call(self,command,*args):
        if self.closed:raise RuntimeError('Live fan was closed')
        self.requests.put((command,args));ok,result=self.responses.get()
        if not ok:raise result
        return result

    def advance(self,maximum_dt_s):
        if not np.isfinite(maximum_dt_s) or maximum_dt_s<=0:raise ValueError('Positive finite physical dt required')
        return self._call('advance',maximum_dt_s)

    def fields(self):return self._call('fields')

    def configure_density(self,mask):
        if not self.metadata.get('density_API') or np.shape(mask)!=self.shape:raise ValueError('A density-capable build and matching region mask are required')
        return self._call('density_configure',np.asfortranarray(mask,dtype=np.int32))

    def density_trial(self,rho):
        if not self.metadata.get('density_API') or np.shape(rho)!=self.shape or not np.isfinite(rho).all() or np.any(rho<=0):raise ValueError('Invalid physical density state/build')
        return self._call('density_trial',np.asfortranarray(rho,dtype=np.float64))

    def mass_fields(self):return self._call('mass_fields')

    def prepare_joint_projection(self,rho):
        if not self.metadata.get('joint_projection_API') or np.shape(rho)!=self.shape or not np.isfinite(rho).all() or np.any(rho<=0):
            raise ValueError('Joint-capable build and positive finite density required')
        return self._call('joint_prepare',np.asfortranarray(rho,dtype=np.float64))

    def apply_joint_projection(self,velocities,pressure_correction_Pa):
        if not self.metadata.get('joint_projection_API') or len(velocities)!=3:raise ValueError('Joint API and three native face fields required')
        shapes=[]
        for d in range(3):q=list(self.shape);q[d]+=1;shapes.append(tuple(q))
        shapes.append(self.shape);values=[np.asarray(q,dtype=float) for q in [*velocities,pressure_correction_Pa]]
        if any(q.shape!=s or not np.isfinite(q).all() for q,s in zip(values,shapes)):raise ValueError('Native joint field shape/finite-value failure')
        return self._call('joint_apply',*[np.asfortranarray(q) for q in values])

    def enable_moving_geometry(self,fluid_fraction):
        value=np.asarray(fluid_fraction,dtype=float)
        if not self.metadata.get('moving_geometry_API') or value.shape!=self.shape or not np.isfinite(value).all() or value.min()<0 or value.max()>1+1e-12:
            raise ValueError('Explicit moving-geometry build and bounded initial fluid fraction required')
        return self._call('moving_enable',np.asfortranarray(value))

    def set_moving_interval(self,old_fraction,new_fraction,mean_face_fraction,solid_swept_m3,rigid_face_offset_m3,start_s,end_s):
        if self.metadata.get('moving_geometry_API_version')!=2 or len(mean_face_fraction)!=3 or len(solid_swept_m3)!=3 or len(rigid_face_offset_m3)!=3:raise ValueError('Moving geometry API and full interval arrays required')
        values=[np.asarray(q,dtype=float) for q in [old_fraction,new_fraction,*mean_face_fraction,*solid_swept_m3,*rigid_face_offset_m3]]
        shapes=[self.shape,self.shape]
        for _ in range(3):
            for d in range(3):shape=list(self.shape);shape[d]+=1;shapes.append(tuple(shape))
        if any(q.shape!=shape or not np.isfinite(q).all() for q,shape in zip(values,shapes)):raise ValueError('Moving interval geometry shape/finite-value failure')
        if not np.isfinite([start_s,end_s]).all() or end_s<=start_s:raise ValueError('Positive physical geometry interval required')
        return self._call('moving_interval',*[np.asfortranarray(q) for q in values],float(start_s),float(end_s))

    def pressure_iterate(self):
        if not self.metadata.get('pressure_mixing_API'):raise ValueError('No pressure iteration API in this build')
        return self._call('pressure_iterate')

    def set_pressure_iterate(self,state_pa):
        if not self.metadata.get('pressure_mixing_API') or np.shape(state_pa)!=self.shape or not np.isfinite(state_pa).all():raise ValueError('Invalid pressure iterate/build')
        return self._call('set_pressure_iterate',np.asfortranarray(state_pa,dtype=np.float64))

    def commit(self):return self._call('commit')

    def checkpoint(self):
        if not self.metadata.get('checkpoint_API'):raise ValueError('No synchronized checkpoint API in this build')
        return self._call('checkpoint')

    def close(self):
        self._call('close');self.closed=True;self.worker.join()

    def set_sst_viscosity(self,nu_t_m2_s,time_s):
        if not self.metadata.get('moving_SST_stress_API'):raise ValueError('Native build has no SST stress API')
        field=np.asarray(nu_t_m2_s,dtype=np.float64,order='F')
        if field.shape!=self.shape or not np.isfinite(field).all() or np.any(field<0):raise ValueError('Finite nonnegative SST viscosity on the native grid required')
        return self._call('sst_set',field,float(time_s))

    def sst_viscosity(self):
        if not self.metadata.get('moving_SST_stress_API'):raise ValueError('Native build has no SST stress API')
        return self._call('sst_get')

    def set_nonlinear_stress(self,tau_m2_s2,time_s):
        if not self.metadata.get('moving_nonlinear_stress_API'):raise ValueError('Native build has no nonlinear stress API')
        tau=np.asarray(tau_m2_s2,dtype=float)
        if tau.shape!=(*self.shape,3,3) or not np.isfinite(tau).all():raise ValueError('Finite native-grid symmetric stress tensor required')
        scale=max(float(np.max(abs(tau))),1e-30)
        if np.max(abs(tau-np.swapaxes(tau,-1,-2)))>1e-12*scale or np.max(abs(np.trace(tau,axis1=-2,axis2=-1)))>1e-12*scale:raise ValueError('Nonlinear correction must be symmetric and traceless')
        packed=np.asfortranarray(np.stack([tau[...,0,0],tau[...,1,1],tau[...,2,2],tau[...,0,1],tau[...,0,2],tau[...,1,2]],axis=-1))
        return self._call('tensor_set',packed,float(time_s))

    def nonlinear_stress(self):
        if not self.metadata.get('moving_nonlinear_stress_API'):raise ValueError('Native build has no nonlinear stress API')
        return self._call('tensor_get')
