"""Common conservative material scalar assembly with an implicit linear sink.

Extracted from the checked moving phase enthalpy operator; the heat wrapper
now delegates here with its original positive-temperature guard.
Capacity=cp and scalar=T recover heat; capacity=1 supports mass-weighted k/omega.
A sink coefficient multiplies the NEW scalar in the physical interval and is
included in the reported external balance. This is not yet moving SST transport.
The heat-compatible argument/report names are retained pending wrapper routing.
"""
# Extraction source SHA256: ff79ce0bd2778936f8e8e898b75678c7a41536df11b7d4f607c9164382d4f8ef
import warnings

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def material_scalar_step(old_temperature, old_mass_kg, new_mass_kg, face_mass_kg,
                        cp_J_kgK, dt_s, *, exchange=None, power_W=None,
                        inflow_K=None, mass_relative_tolerance=2e-9, linear_solver=None,
                        linear_sink=None, strictly_positive=False, reference_value=None):
    """Implicit upwind phase transport with paired conductive/contact exchange.

    Arrays have shape (phase, nx, ny, nz). Each of the three staggered
    ``face_mass_kg`` arrays is the signed mass transported during this physical
    interval, positive along the coordinate axis. A pair (positive, negative)
    may instead be supplied per axis; both arrays are nonnegative integrated
    transports, retaining a face flow reversal within the interval.

    ``exchange=(i,j,G)`` lists unordered node pairs and conductances in W/K;
    flattened indices use C order. Every exchange is assembled exactly once
    with equal and opposite heat. ``inflow_K`` has shape (phase,3,2), with an
    explicit boundary temperature wherever an incoming face mass is nonzero.
    Absent-phase temperatures are NaN on output; transient transport values
    used while a cell empties are retained separately for the energy audit.
    """
    mo=np.asarray(old_mass_kg,dtype=float);mn=np.asarray(new_mass_kg,dtype=float)
    old=np.asarray(old_temperature,dtype=float);cp=np.asarray(cp_J_kgK,dtype=float)
    if mo.ndim!=4 or mn.shape!=mo.shape or old.shape!=mo.shape or cp.shape!=(mo.shape[0],):
        raise ValueError('Phase/cell temperature, mass and heat-capacity shapes differ')
    if not np.isfinite(dt_s) or dt_s<=0 or not np.isfinite(mass_relative_tolerance) or not 0<mass_relative_tolerance<=1e-6:
        raise ValueError('A positive physical interval and strict mass tolerance are required')
    if not np.isfinite(mo).all() or not np.isfinite(mn).all() or np.any(mo<0) or np.any(mn<0) or not np.isfinite(cp).all() or np.any(cp<=0):
        raise ValueError('Finite nonnegative phase masses and positive heat capacities required')
    if not np.isfinite(old[mo>0]).all() or (np.any(old[mo>0]<=0) if strictly_positive else np.any(old[mo>0]<0)):
        raise ValueError('Existing material requires positive finite old temperature')
    if len(face_mass_kg)!=3:raise ValueError('Three staggered integrated mass transports required')
    n=mo.size;ids=np.arange(n).reshape(mo.shape);cpnode=np.broadcast_to(cp[:,None,None,None],mo.shape).ravel()
    mof=mo.ravel();mnf=mn.ravel();oldf=np.where(mof>0,old.ravel(),0.)
    rows=[];cols=[];values=[];div=np.zeros(n);through=np.zeros(n)
    boundary_out=np.zeros(n);incoming_energy=0.;rhs=mof*cpnode*oldf
    prescribed=np.full((mo.shape[0],3,2),np.nan) if inflow_K is None else np.asarray(inflow_K,dtype=float)
    if prescribed.shape!=(mo.shape[0],3,2):raise ValueError('Inflow temperatures must be (phase,axis,side)')

    def append_transport(donor,receiver,mass):
        rate=mass*cpnode[donor]
        rows.extend([donor,receiver]);cols.extend([donor,donor]);values.extend([rate,-rate])
        np.add.at(div,donor,mass);np.add.at(div,receiver,-mass)
        np.add.at(through,donor,mass);np.add.at(through,receiver,mass)

    for d,transport in enumerate(face_mass_kg):
        axis=d+1;expected=list(mo.shape);expected[axis]+=1
        if isinstance(transport,tuple):
            if len(transport)!=2:raise ValueError('Directional transport requires a positive/negative pair')
            positive,negative=[np.asarray(x,dtype=float) for x in transport]
        else:
            signed=np.asarray(transport,dtype=float);positive=np.maximum(signed,0.);negative=np.maximum(-signed,0.)
        if any(q.shape!=tuple(expected) or not np.isfinite(q).all() or np.any(q<0) for q in [positive,negative]):
            raise ValueError('Invalid time-integrated staggered phase mass')
        sl=[slice(None)]*4;sl[axis]=slice(1,-1)
        lo=[slice(None)]*4;hi=lo.copy();lo[axis]=slice(None,-1);hi[axis]=slice(1,None)
        i=ids[tuple(lo)].ravel();j=ids[tuple(hi)].ravel()
        append_transport(i,j,positive[tuple(sl)].ravel())
        append_transport(j,i,negative[tuple(sl)].ravel())
        for side in [0,1]:
            cell=[slice(None)]*4;cell[axis]=0 if side==0 else -1
            index=ids[tuple(cell)].ravel();outgoing=(negative if side==0 else positive)[tuple(cell)].ravel()
            incoming=(positive if side==0 else negative)[tuple(cell)].ravel()
            temperatures=np.broadcast_to(prescribed[:,d,side].reshape((-1,1,1)),ids[tuple(cell)].shape).ravel()
            if np.any((~np.isfinite(temperatures)|((temperatures<=0) if strictly_positive else (temperatures<0)))&(incoming>0)):
                raise ValueError('Admissible scalar required on every incoming material face')
            enthalpy=incoming*cpnode[index]*np.where(incoming>0,temperatures,0.)
            np.add.at(rhs,index,enthalpy);incoming_energy+=float(enthalpy.sum())
            coeff=outgoing*cpnode[index];rows.append(index);cols.append(index);values.append(coeff)
            np.add.at(boundary_out,index,coeff);np.add.at(div,index,outgoing-incoming)
            np.add.at(through,index,outgoing+incoming)
    residual=mnf-mof+div
    # Relative to material actually stored/transported in each phase, not to the
    # much denser solid in another phase. No balancing source is inserted.
    scale=np.maximum(mo,mn).reshape(mo.shape[0],-1).max(axis=1)
    dynamic=(abs(mnf-mof)+through).reshape(mo.shape[0],-1).max(axis=1)
    scale=np.maximum(np.maximum(scale,dynamic),1e-300)
    phase_defect=np.max(abs(residual).reshape(mo.shape[0],-1),axis=1)/scale
    if np.max(phase_defect)>mass_relative_tolerance:
        raise ValueError(f'Moving phase mass/GCL mismatch: {phase_defect.tolist()}')

    source=np.zeros(n) if power_W is None else np.asarray(power_W,dtype=float).ravel()
    if source.size!=n or not np.isfinite(source).all():raise ValueError('Cell powers must be finite W per phase')
    rhs+=dt_s*source
    sink=np.zeros(n) if linear_sink is None else np.asarray(linear_sink,dtype=float).ravel()
    if sink.size!=n or not np.isfinite(sink).all() or np.any(sink<0):raise ValueError('Implicit linear sink must be finite and nonnegative')
    if np.any((mnf<=0)&(sink>0)):raise ValueError('End-time scalar sink cannot act on absent material')
    exchange_arrays=None
    if exchange is not None:
        if len(exchange)!=3:raise ValueError('Exchange requires node i, node j and G in W/K')
        i,j,g=[np.asarray(v) for v in exchange];g=g.astype(float)
        if i.ndim!=1 or j.shape!=i.shape or g.shape!=i.shape or not np.issubdtype(i.dtype,np.integer) or not np.issubdtype(j.dtype,np.integer):
            raise ValueError('Invalid conductive/contact edge arrays')
        if np.any(i<0) or np.any(j<0) or np.any(i>=n) or np.any(j>=n) or np.any(i==j) or not np.isfinite(g).all() or np.any(g<0):
            raise ValueError('Conductive/contact edges require distinct valid nodes and nonnegative G')
        if np.any((mnf[i]<=0)|(mnf[j]<=0)):
            raise ValueError('End-time conductive/contact edges cannot connect absent material')
        if len(set(zip(np.minimum(i,j),np.maximum(i,j))))!=len(i):
            raise ValueError('Duplicate conductive/contact edge; supply each pair once')
        exchange_arrays=(i,j,g);rate=dt_s*g
        rows.extend([i,j,i,j]);cols.extend([i,j,j,i]);values.extend([rate,rate,-rate,-rate])
    matrix=diags(mnf*cpnode+dt_s*sink)+coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
    active=np.asarray(abs(matrix).sum(axis=1)).ravel()>0
    if np.any((~active)&(rhs!=0)):raise ValueError('Heat/source remains in a cell with no material or outgoing transport')
    reduced=matrix[active][:,active]
    if reduced.shape[0]==0:raise ValueError('No material to advance')
    reference=float(np.average(oldf[mof>0],weights=(mof*cpnode)[mof>0])) if np.any(mof>0) else 300.
    if reference_value is not None:
        reference=float(reference_value)
        if not np.isfinite(reference):raise ValueError("Finite solve reference required")
    with warnings.catch_warnings():
        warnings.simplefilter('error',MatrixRankWarning)
        solve=spsolve if linear_solver is None else linear_solver
        solved=reference+solve(reduced,rhs[active]-reduced@np.full(reduced.shape[0],reference))
    if not np.isfinite(solved).all() or (np.any(solved<=0) if strictly_positive else np.any(solved<0)):raise RuntimeError('Invalid moving-material temperature')
    transport_temperature=np.zeros(n);transport_temperature[active]=solved
    outflow_J=float(boundary_out@transport_temperature)
    stored_J=float(np.sum(cpnode*(mnf*transport_temperature-mof*oldf)))
    sink_amount=float(dt_s*(sink@transport_temperature))
    supplied_J=float(dt_s*source.sum()+incoming_energy-outflow_J-sink_amount);defect=stored_J-supplied_J
    linear=matrix@transport_temperature-rhs
    scaled=float(np.max(abs(linear)/np.maximum(abs(matrix)@abs(transport_temperature)+abs(rhs),1e-300)))
    phase_heat=np.zeros(mo.shape[0])
    if exchange_arrays is not None:
        i,j,g=exchange_arrays;heat=g*(transport_temperature[j]-transport_temperature[i]);cells=int(np.prod(mo.shape[1:]))
        np.add.at(phase_heat,i//cells,heat);np.add.at(phase_heat,j//cells,-heat)
    result=transport_temperature.copy();result[mnf<=0]=np.nan
    return result.reshape(mo.shape),dict(physical_dt_s=float(dt_s),stored_quantity_change=stored_J,
        net_external_quantity=supplied_J,balance_defect=float(defect),energy_storage_change_J=stored_J,
        net_external_energy_J=supplied_J,energy_defect_J=float(defect),implicit_sink_amount=sink_amount,scaled_linear_residual=scaled,
        max_phase_mass_relative_defect=phase_defect.tolist(),max_phase_mass_defect_kg=np.max(abs(residual).reshape(mo.shape[0],-1),axis=1).tolist(),
        phase_exchange_heat_W=phase_heat.tolist(),newly_occupied_phase_cells=int(np.count_nonzero((mof==0)&(mnf>0))),
        newly_emptied_phase_cells=int(np.count_nonzero((mof>0)&(mnf==0))),
        scope='Old/new moving-phase mass and implicit upwind enthalpy, paired conduction/contact. Supplied conservative transport; no native momentum, EOS iteration or moving SST in this operator.')
