"""Steady component coupling for two isolated liquid circuits.

Component fields stay in their CFD drivers. This layer closes mixed-port energy
balances at fixed flow. It does not solve a pump operating point, a CPU package,
or transient thermal storage. A frozen HX point must not be scaled to new flow
or geometry. Heat-transfer conductance here is epsilon*C_min, NOT UA.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


def positive(value, name, zero=False):
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')
    return float(value)


@dataclass(frozen=True)
class FrozenHXPoint:
    hot_mass_kg_s: float
    cold_mass_kg_s: float
    cp_J_kgK: float
    heat_transfer_conductance_W_K: float
    temperature_range_K: tuple
    source: dict

    def __post_init__(self):
        for name in ('hot_mass_kg_s','cold_mass_kg_s','cp_J_kgK','heat_transfer_conductance_W_K'):
            positive(getattr(self,name),name)
        cap=min(self.hot_mass_kg_s,self.cold_mass_kg_s)*self.cp_J_kgK
        if self.heat_transfer_conductance_W_K > cap*(1+1e-9):
            raise ValueError('HX heat-transfer conductance exceeds the capacity-rate bound')
        lo,hi=self.temperature_range_K
        if not 0 < lo < hi or not math.isfinite(hi): raise ValueError('Invalid temperature support')

    @classmethod
    def from_gyroid(cls,path,cp_J_kgK):
        """Import an accepted constant-property point; preserve source identity."""
        path=Path(path); raw=path.read_bytes(); d=json.loads(raw)
        if d.get('passed') is not True or d.get('state')!='complete':
            raise ValueError('Only completed accepted Gyroid results may be coupled')
        balance=d.get('relative_heat_balance',float('inf'))
        if not math.isfinite(balance) or balance>1e-8: raise ValueError('Source thermal balance failed')
        h,c=d['streams']['hot'],d['streams']['cold']
        mh,mc=[v['prescribed_port_net_kg_s'] for v in (h,c)]
        reverse=max(v.get('total_boundary_reverse_inflow_kg_s',0)/m for v,m in ((h,mh),(c,mc)))
        if reverse>1e-4:
            from .mixed_outlet import verify
            if not all(verify(s,cp_J_kgK) for s in (h,c)):
                raise ValueError('Significant reverse port flow requires a richer port model')
        delta=h['inlet_K']-c['inlet_K']
        positive(delta,'reference inlet difference')
        g=d['heat_transfer_W']/delta
        # The archived effectiveness uses gross incoming (including tiny local
        # reverse) mass, while our external loop carries prescribed NET mass.
        epsilon=g/(min(h['inlet_kg_s'],c['inlet_kg_s'])*cp_J_kgK)
        if abs(epsilon-d['effectiveness'])>1e-7: raise ValueError('cp / source effectiveness mismatch')
        return cls(mh,mc,cp_J_kgK,g,(c['inlet_K'],h['inlet_K']),
                   {'kind':'accepted_fixed_flow_Gyroid_CHT','case':path.parent.name,
                    'result_sha256':hashlib.sha256(raw).hexdigest(),
                    'geometry':d['geometry'].get('design',{}),
                    'maximum_reverse_flow_fraction':reverse,
                    'temperature_reuse':'Constant-property linear response; net-flow mixed ports',
                    'pressure_scope':'Not imported; system pump/pressure solve is pending'})


def solve_fixed_flow(hx,*,cpu_heat_W,facility_inlet_K,it_mass_kg_s,facility_mass_kg_s,
                     pump_heat_to_it_W=0.):
    """CPU is a specified heat input until a cold-plate CHT response is supplied.

    The pump sits after the HX return, before the cold plate. Its optional heat
    input is therefore added before the CPU. All external surfaces are adiabatic.
    Temperatures are mixed bulk values; no fictitious CPU temperature is inferred.
    """
    cpu_heat_W=positive(cpu_heat_W,'CPU heat',zero=True)
    pump_heat_to_it_W=positive(pump_heat_to_it_W,'Pump heat',zero=True)
    positive(facility_inlet_K,'Facility temperature')
    for current,saved,name in ((it_mass_kg_s,hx.hot_mass_kg_s,'IT'),
                              (facility_mass_kg_s,hx.cold_mass_kg_s,'facility')):
        positive(current,name+' flow')
        if not math.isclose(current,saved,rel_tol=1e-8,abs_tol=1e-15):
            raise ValueError(f'{name} flow differs from the saved CFD point; no extrapolation')
    ch=it_mass_kg_s*hx.cp_J_kgK; cc=facility_mass_kg_s*hx.cp_J_kgK
    q=cpu_heat_W+pump_heat_to_it_W
    hot_in=facility_inlet_K+q/hx.heat_transfer_conductance_W_K
    hx_out=hot_in-q/ch
    cp_in=hx_out+pump_heat_to_it_W/ch
    cp_out=cp_in+cpu_heat_W/ch
    facility_out=facility_inlet_K+q/cc
    temperatures={'hx_hot_inlet_K':hot_in,'hx_hot_outlet_K':hx_out,
                  'cold_plate_inlet_K':cp_in,'cold_plate_outlet_K':cp_out,
                  'facility_inlet_K':facility_inlet_K,'facility_outlet_K':facility_out}
    lo,hi=hx.temperature_range_K
    if min(temperatures.values())<lo-1e-8 or max(temperatures.values())>hi+1e-8:
        raise ValueError('Loop temperature exceeds this point\'s declared support; new component data required')
    residual={'cpu_W':ch*(cp_out-cp_in)-cpu_heat_W,
              'hot_hx_W':ch*(hot_in-hx_out)-q,
              'cold_hx_W':cc*(facility_out-facility_inlet_K)-q,
              'port_temperature_K':cp_out-hot_in,
              'hx_response_W':hx.heat_transfer_conductance_W_K*(hot_in-facility_inlet_K)-q}
    if max(abs(v) for v in residual.values())>1e-8:
        raise RuntimeError('Component coupling failed its energy/temperature closure')
    return {'stage':'fixed_flow_coolant_network_only', 'temperature':temperatures,
            'cpu_heat_W':cpu_heat_W,'pump_heat_to_it_W':pump_heat_to_it_W,
            'heat_rejected_W':q,'cpu_peak_temperature_K':None,
            'cpu_temperature_status':'Requires separate cold-plate + package/contact CHT response',
            'pump_operating_point_solved':False,'external_heat_loss_W':0.,
            'residual':residual,'hx_source':hx.source,
            'assumptions':['Steady, single-phase, frozen constant properties',
                           'Fixed prescribed flows and mixed bulk interfaces',
                           'Adiabatic pipes/shell; no thermal storage',
                           'CPU heat is prescribed, not an assumed CPU temperature']}
