"""Shared full-domain phase volumes/apertures for the original analytic fan case.

Phases: fluid, casing, actual rotating blades/hub, individual base/fins. The
current stationary heatsink boxes must align with Cartesian faces; unsupported
placements are rejected. This is geometry, not a substitute for native IBM.
"""
from itertools import product
import numpy as np
from .fan_cut_geometry import x_cylinder_cuts, native_rotor_cuts, native_rotor_sweep, native_blade_boxes


class FanPhaseGeometry:
    def __init__(self,spec,edges):
        self.spec=spec;self.edges=[np.asarray(e,dtype=float) for e in edges]
        if len(self.edges)!=3 or any(e.ndim!=1 or len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0) for e in self.edges):raise ValueError('Finite increasing 3D edges required')
        self.shape=tuple(len(e)-1 for e in self.edges);self.widths=[np.diff(e) for e in self.edges]
        dx,dy,dz=self.widths;self.cell_volume=dx[:,None,None]*(dy[None,:,None]*dz[None,None,:])
        self.face_area=[]
        for d in range(3):
            widths=[np.ones(len(e)) if axis==d else np.diff(e) for axis,e in enumerate(self.edges)]
            self.face_area.append(widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:])
        radius=spec['geometry']['casing_radius_mm']*.001
        lumen=x_cylinder_cuts(self.edges,[0.,0.],radius,self.edges[0][0],self.edges[0][-1])
        self.casing_volume=self.cell_volume-lumen['solid_volume_m3']
        self.casing_faces=[a-b for a,b in zip(self.face_area,lumen['solid_face_area_m2'])]
        self.boxes=spec['geometry']['heatsink_boxes_mm'];self.names=['fluid','casing','rotor']+[b['name'] for b in self.boxes]
        if len(set(self.names))!=len(self.names):raise ValueError('Phase names must be unique')
        self.box_masks=[];self.box_face_masks=[];occupied=np.zeros(self.shape,dtype=bool)
        centres=[.5*(e[1:]+e[:-1]) for e in self.edges]
        for box in self.boxes:
            lo=np.asarray(box['lower_mm'])*.001;hi=np.asarray(box['upper_mm'])*.001
            if lo.shape!=(3,) or hi.shape!=(3,) or np.any(lo>=hi):raise ValueError('Invalid stationary box')
            if any(np.min(abs(e-a))>1e-12 or np.min(abs(e-b))>1e-12 for e,a,b in zip(self.edges,lo,hi)):
                raise ValueError('Stationary thermal boxes must align with this Cartesian mesh; general stationary cuts are not implemented')
            if max(abs(lo[1]),abs(hi[1]))**2+max(abs(lo[2]),abs(hi[2]))**2>=radius**2:raise ValueError('Stationary box contacts/intersects curved casing: explicit union/contact required')
            rotor=spec['rotor'];extent=max(rotor['hub_half_length_mm'],.5*abs(rotor['chord_mm']*np.sin(np.deg2rad(rotor['pitch_deg'])))+.5*abs(rotor['thickness_mm']*np.cos(np.deg2rad(rotor['pitch_deg']))))*.001
            if not (hi[0]<=-.06286-extent or lo[0]>=-.06286+extent):raise ValueError('Stationary box intersects rotor swept axial region')
            mask=np.ones(self.shape,dtype=bool)
            for d,c in enumerate(centres):
                sh=[1,1,1];sh[d]=len(c);mask&=((c>lo[d])&(c<hi[d])).reshape(sh)
            if np.any(mask&occupied):raise ValueError('Stationary thermal bodies overlap')
            occupied|=mask;self.box_masks.append(mask)
            faces=[]
            for d in range(3):
                coords=centres.copy();coords[d]=self.edges[d];face=np.ones(self.face_area[d].shape,dtype=bool)
                for axis,c in enumerate(coords):
                    sh=[1,1,1];sh[axis]=len(c)
                    inside=(c>=lo[axis]-1e-12)&(c<=hi[axis]+1e-12) if axis==d else (c>lo[axis])&(c<hi[axis])
                    face&=inside.reshape(sh)
                faces.append(face)
            self.box_face_masks.append(faces)
        self.box_union_faces=[np.logical_or.reduce([m[d] for m in self.box_face_masks]) if self.box_face_masks else np.zeros_like(a,dtype=bool) for d,a in enumerate(self.face_area)]
        for box in native_blade_boxes(spec,0.):
            vertices=box['centre']+np.array(list(product([-1.,1.],repeat=3)))*box['half_widths']@box['axes'].T
            if np.max(np.hypot(vertices[:,1],vertices[:,2]))>=radius:raise ValueError('Native rotor touches/intersects casing; explicit union required')
        self.roundoff_removed_m3=0.;self.roundoff_removed_face_m2=0.
        self.casing_volume=self._nonnegative(self.casing_volume,self.cell_volume,'volume')
        self.casing_faces=[self._nonnegative(q,a,'area') for q,a in zip(self.casing_faces,self.face_area)]

    def _nonnegative(self,value,scale,kind):
        """Canonicalize only negative floating-point roundoff, with an audit.

        No positive cut volume is dropped and no volume/area is rescaled.
        Material overlap beyond 64 ulps of a complete cell/face is an error.
        """
        if np.any(value < -64*np.finfo(float).eps*scale):raise ValueError('Phase overlap or invalid '+kind+' partition')
        removed=float(-np.sum(value[value<0]))
        if kind=='volume':self.roundoff_removed_m3+=removed
        else:self.roundoff_removed_face_m2+=removed
        return np.maximum(value,0.)

    def assemble(self,rotor_volume,rotor_faces):
        volumes=[None,self.casing_volume,rotor_volume,*[self.cell_volume*m for m in self.box_masks]]
        solid=sum(volumes[1:]);volumes[0]=self._nonnegative(self.cell_volume-solid,self.cell_volume,'volume')
        phase_faces=[]
        for d,area in enumerate(self.face_area):
            # A shared base/fin contact appears in both body masks but blocks
            # fluid only once. Individual material face areas remain separate.
            fluid=self._nonnegative(area-self.casing_faces[d]-rotor_faces[d]-area*self.box_union_faces[d],area,'area')
            phase_faces.append(np.stack([fluid,self.casing_faces[d],rotor_faces[d],*[area*m[d] for m in self.box_face_masks]]))
        volumes=np.stack(volumes);defect=float(np.max(abs(volumes.sum(axis=0)-self.cell_volume)))
        if defect>128*np.finfo(float).eps*np.max(self.cell_volume):raise RuntimeError('Cell material volumes do not partition the domain')
        return dict(names=self.names,volume_m3=volumes,phase_face_area_m2=phase_faces,fluid_face_area_m2=[q[0] for q in phase_faces],
                    audit=dict(max_volume_partition_defect_m3=defect,body_volumes_m3={name:float(v.sum()) for name,v in zip(self.names,volumes)},roundoff_removed_m3=self.roundoff_removed_m3,roundoff_removed_face_m2=self.roundoff_removed_face_m2,
                               scope='Full native analytic rotor/casing and aligned stationary base/fins; shared contacts unioned once for fluid aperture. Material geometry only.'))

    def at_angle(self,angle_rad):
        rotor=native_rotor_cuts(self.spec,self.edges,angle_rad)
        return self.assemble(rotor['solid_volume_m3'],rotor['solid_face_area_m2'])

    def interval(self,time_s,dt_s):
        sweep=native_rotor_sweep(self.spec,self.edges,time_s,dt_s)
        old=self.at_angle(sweep['audit']['old_angle_rad']);new=self.at_angle(sweep['audit']['new_angle_rad'])
        # Use endpoint volumes from the very same swept-volume operation. The
        # separately assembled endpoint cuts differ only in floating rounding.
        old['volume_m3'][0]+=old['volume_m3'][2]-sweep['old_solid_volume_m3'];old['volume_m3'][2]=sweep['old_solid_volume_m3']
        new['volume_m3'][0]+=new['volume_m3'][2]-sweep['new_solid_volume_m3'];new['volume_m3'][2]=sweep['new_solid_volume_m3']
        for state in [old,new]:state['volume_m3'][0]=self._nonnegative(state['volume_m3'][0],self.cell_volume,'volume')
        mean=self.assemble(.5*(sweep['old_solid_volume_m3']+sweep['new_solid_volume_m3']),sweep['mean_solid_face_area_m2'])
        solid_transport=[np.zeros_like(q) for q in mean['phase_face_area_m2']]
        for d,q in enumerate(sweep['swept_solid_volume_m3']):solid_transport[d][2]=q
        return dict(old=old,new=new,mean_fluid_face_area_m2=mean['fluid_face_area_m2'],swept_phase_solid_volume_m3=solid_transport,rotor_sweep=sweep['audit'])

    def rigid_face_offset(self,interval,dt_s):
        """Map native point velocities to the rotating cut-face first moment.

        Original IBM prescribes rigid velocity at Cartesian staggered points.
        Multiplying that point value by an aperture loses the linear rigid
        velocity moment over a partial face. Add gamma_rotor*A*dt*w_point minus
        the independently integrated rotor volume flux. For rigid motion this
        exactly recovers fluid-face transport and its geometric conservation.
        It does not prescribe the fluid velocity; the native unknown remains.
        """
        omega=np.array([self.spec['rotor']['rpm']*2*np.pi/60,0.,0.]);origin=np.array([-.06286,0.,0.]);centres=[.5*(e[1:]+e[:-1]) for e in self.edges]
        offsets=[];closed_roundoff=0.
        for d,(area,fluid_area,solid_sweep) in enumerate(zip(self.face_area,interval['mean_fluid_face_area_m2'],interval['swept_phase_solid_volume_m3'])):
            rotor_area=area-self.casing_faces[d]-area*self.box_union_faces[d]-fluid_area
            coords=centres.copy();coords[d]=self.edges[d];points=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1)
            wall_velocity=np.cross(omega,points-origin)[...,d]
            offset=rotor_area*dt_s*wall_velocity-solid_sweep[2]
            closed=fluid_area==0
            error=float(np.max(abs(offset[closed]/(area[closed]*dt_s)),initial=0));closed_roundoff=max(closed_roundoff,error)
            if error>1e-12:raise ValueError('Nonzero rigid-motion transport through a fully closed face')
            offset[closed]=0.;offsets.append(offset)
        return offsets,dict(max_closed_face_roundoff_velocity_m_s=closed_roundoff,scope='Known rigid spatial first moment maps native point velocities to moving cut-face transport; no imposed fluid velocity')
