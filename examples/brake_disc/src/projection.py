from common import *
from surface_projection_base import SurfaceProjection
from lica_thermal.gyroid_ibm import StreamGeometry
class BrakeProjection(SurfaceProjection):
    def __init__(self,g,rpm):
        stream=StreamGeometry(g,1);a=CFG['air'];mass=a['rho_kg_m3']*a['speed_m_s']*g.edges[1][-1]*g.edges[2][-1]
        super().__init__(stream,a['rho_kg_m3'],mass,pressure_solver='direct',direct_backend=os.environ.get('BRAKE_DIRECT_BACKEND','superlu'),direct_threads=int(os.environ.get('OMP_NUM_THREADS','1')))
        self.rpm=rpm;self.current_omega=rpm*2*np.pi/60
        hit=self.surface_points;lever=hit-g.center
        raw=np.cross(np.tile([self.current_omega,0.,0.],(len(hit),1)),lever)
        is_rotor=(abs(lever[:,0])<=g.thick/2+g.h*1e-5)&(np.linalg.norm(lever[:,1:],axis=1)<=g.R+g.h)&(np.linalg.norm(lever[:,1:],axis=1)>=max(0,g.ri-g.h))
        raw[~is_rotor]=0.
        normals=g.normals(hit);normal=np.einsum('ij,ij->i',raw,normals)
        wall=raw-normal[:,None]*normals
        component=np.searchsorted(self.offset[1:],self.ghost_rows,side='right')
        if abs(normal).max(initial=0)>0.1:
            ix=np.argsort(abs(normal))[-10:]
            self.wall_normal_diagnostics=dict(hit=hit[ix].tolist(),normal=normals[ix].tolist(),raw=raw[ix].tolist(),normal_speed=normal[ix].tolist(),field_at_hit=g.field(hit[ix]).tolist())
        self.moving_wall_rhs=(1+self.ghost_coefs)*wall[np.arange(len(wall)),component]
        self.constant[self.ghost_rows]+=self.moving_wall_rhs
        self.target=np.r_[-(self.D@(self.F@self.constant+self.flux_constant))[self.pressure_active],mass/self.rho]
        self.audit.update(case='annular rotating brake disc',rpm=rpm,moving_affine_wall=True,maximum_analytic_wall_normal_component_ms=float(abs(normal).max(initial=0)),wall_velocity='Omega cross r projected tangentially to the represented 128-sided approximation (tangential correction bounded by polygon facet angle)')
    def set_mass_flow(self,mass_flow):
        ratio=mass_flow/self.mass_flow
        self.moving_wall_rhs*=ratio;self.current_omega*=ratio
        super().set_mass_flow(mass_flow)
