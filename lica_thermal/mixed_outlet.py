"""Perfect mixing at an outlet plenum, with conservative local re-entry."""
import numpy as np

def couple(rows,cols,values,index,out,cp):
    """Insert -m_back*cp*T_mix on the left using the outgoing flux weights."""
    incoming=out<0;exiting=out>0
    gross=float(out[exiting].sum())
    if gross<=0 or out.sum()<=0:raise ValueError('Nonpositive net outlet mass flow')
    if not incoming.any():return
    if int(incoming.sum())*int(exiting.sum())>3000000:raise ValueError('Large recirculation needs an explicit plenum unknown')
    rows.append(np.repeat(index[incoming],exiting.sum()))
    cols.append(np.tile(index[exiting],incoming.sum()))
    values.append((cp*out[incoming,None]*(out[exiting]/gross)[None,:]).ravel())

def balance(boundary,phase,T,Tin,cp,net):
    inlet_side=0 if phase==1 else 1
    items={side:(index,q) for ph,side,index,q,_ in boundary if ph==phase}
    if set(items)!={0,1}:raise ValueError('Both port planes required')
    _,qi=items[inlet_side];index,qo=items[1-inlet_side]
    if np.any(qi>0):raise ValueError('Mixed outlet assumes a unidirectional prescribed inlet')
    pos=qo>0;gross=float(qo[pos].sum());reverse=float(-qo[qo<0].sum())
    entering=float(-qi.sum());leaving=gross-reverse
    if not 0<net or gross<=0 or max(abs(entering/net-1),abs(leaving/net-1))>1e-8:
        raise ValueError('Inlet / net outlet mismatch')
    Tout=float(qo[pos]@T[index[pos]]/gross)
    power=float(cp*(qo[pos]@(T[index[pos]]-Tin)-reverse*(Tout-Tin)))
    mismatch=abs(power-cp*net*(Tout-Tin))
    if not np.isfinite([power,Tout,mismatch]).all() or mismatch>1e-7*max(1.,abs(power)):
        raise ValueError('Outlet mixing enthalpy mismatch')
    return dict(inlet_kg_s=entering,outlet_kg_s=leaving,inlet_K=Tin,outlet_K=Tout,heat_gained_W=power,
        prescribed_port_net_kg_s=net,total_boundary_reverse_inflow_kg_s=reverse,gross_exit_kg_s=gross,
        outlet_return_K=Tout,net_enthalpy_mismatch_W=mismatch,port_model='mixed_outlet_reentry_v1',
        bulk_scope='Outlet-only backflow enters at the mass-weighted exit temperature. External energy uses net mass.')

def verify(stream,cp):
    if stream.get('port_model')!='mixed_outlet_reentry_v1':return False
    net=stream['prescribed_port_net_kg_s'];rev=stream['total_boundary_reverse_inflow_kg_s']
    if not np.isfinite([net,rev,stream['gross_exit_kg_s'],stream['outlet_K'],stream['outlet_return_K'],stream['inlet_K'],
                        stream['heat_gained_W'],stream['net_enthalpy_mismatch_W'],stream['inlet_kg_s'],stream['outlet_kg_s']]).all():
        raise ValueError('Nonfinite outlet evidence')
    if net<=0 or rev<0 or max(abs(stream['gross_exit_kg_s']-rev-net),abs(stream['inlet_kg_s']-net),abs(stream['outlet_kg_s']-net))>1e-8*net:
        raise ValueError('Inconsistent outlet mixing mass')
    tolerance=1e-7*max(1.,abs(stream['heat_gained_W']))
    if (abs(stream['outlet_K']-stream['outlet_return_K'])>1e-8 or abs(stream['net_enthalpy_mismatch_W'])>tolerance or
        abs(cp*net*(stream['outlet_K']-stream['inlet_K'])-stream['heat_gained_W'])>tolerance):
        raise ValueError('Inconsistent outlet mixing energy')
    return True
