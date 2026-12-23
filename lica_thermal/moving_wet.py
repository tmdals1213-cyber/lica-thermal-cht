"""Two-way latent/sensible coupling in the physical moving fan loop.

A replenished film of negligible thickness wets named solids. The air is a
dilute carrier: vapor diffuses through it, but there is no phase-change source
in native continuity. Positive transfer is from vapor into liquid.
"""
import numpy as np
from .species import moving_species_step
from .wet_surface import vapor_fraction
from .moving_sst import scalar_diffusion
from .reused_sparse import ReusedSparseSolve


def validate(cfg):
    keys = {'initial_RH','inlet_RH','pressure_Pa','D_m2_s','Sc_t','hfg_J_kg','wet_solids'}
    if not isinstance(cfg,dict) or set(cfg)!=keys:
        raise ValueError('Wet case requires '+str(sorted(keys)))
    for key in keys-{'wet_solids'}:
        x = cfg[key]
        if type(x) not in (int,float) or not np.isfinite(x):
            raise ValueError('Nonfinite/non-numeric '+key)
        if not (0 <= x <= 1 if key.endswith('_RH') else x>0):
            raise ValueError('Invalid '+key)
    names = cfg['wet_solids']
    if not isinstance(names,list) or not names or not all(isinstance(x,str) for x in names) or len(set(names))!=len(names):
        raise ValueError('Select distinct wet solids')
    return cfg


def verify_checkpoint(state, fluid, time_s, enabled):
    names = {'vapor_Y','wet_time_s','net_condensed_kg','gross_condensed_kg','gross_evaporated_kg'}
    if not enabled:
        if names.intersection(state):
            raise ValueError('Unexpected wet phase state')
        return
    if not names.issubset(state):
        raise ValueError('Missing wet phase checkpoint fields')
    y = state['vapor_Y']
    if (y.shape != fluid.shape or not np.isnan(y[~fluid]).all() or
            not np.isfinite(y[fluid]).all() or np.any(y[fluid]<0) or np.any(y[fluid]>1)):
        raise ValueError('Vapor occupancy or values differ')
    clock, net, cond, evap = [float(state[k]) for k in
        ('wet_time_s','net_condensed_kg','gross_condensed_kg','gross_evaporated_kg')]
    if (not np.isfinite([clock,net,cond,evap]).all() or abs(clock-time_s)>1e-12 or
            min(cond,evap)<0 or abs(net-(cond-evap))>1e-12*max(cond,evap,1.e-24)):
        raise ValueError('Wet clock or mass totals differ')


class MovingWet:
    def __init__(self, config, geometry, active, tin, resume=None):
        cfg = self.cfg = validate(config)
        self.geo = geometry
        self.wet = []
        for name in cfg['wet_solids']:
            if name not in geometry.names[1:]:
                raise ValueError('Unknown wet solid '+name)
            self.wet.append(geometry.names.index(name))
        self.inlet = np.full((1,3,2), vapor_fraction(tin,cfg['inlet_RH'],cfg['pressure_Pa']))
        self.y = np.where(active,vapor_fraction(tin,cfg['initial_RH'],cfg['pressure_Pa']),np.nan)
        self.cond = self.evap = 0.
        if resume is not None:
            self.y = resume['vapor_Y']
            self.cond = float(resume['gross_condensed_kg'])
            self.evap = float(resume['gross_evaporated_kg'])

    def begin(self, state, graph, nu_t):
        self.state = state
        raw = graph['fluid_walls']
        use = np.isin(raw['solid_phase'],self.wet)
        self.facet = w = {k:v[use] for k,v in raw.items()}
        if not all(np.any(w['solid_phase']==p) for p in self.wet):
            raise ValueError('Selected solid has no exposed wet patches')
        self.g = w['cell']
        self.s = w['solid_node']
        self.gs = w['G_s_W_K']
        self.gg = w['G_f_W_K']
        self.solid_share = self.gs/(self.gs+self.gg)
        self.nu_t = nu_t
        self.prev_rate = np.zeros(len(self.g))
        self.linear = ReusedSparseSolve()

    def dry_temperature(self, temperature):
        f = temperature.ravel()
        return self.solid_share*f[self.s]+(1-self.solid_share)*f[self.g]

    def _refined(self, matrix, rhs):
        # A tiny vapor increment sits on a much larger old inventory. The
        # Krylov residual relative to the entire RHS may hide its error.
        # Defect-correct the CURRENT equation, with no change to balances.
        x = self.linear(matrix, rhs)
        defect = rhs-matrix@x
        if np.any(defect):
            dx = self.linear(matrix, defect)
            corrected = x+dx
            if np.linalg.norm(rhs-matrix@corrected, 1) <= np.linalg.norm(defect, 1):
                x = corrected
        return x

    def trial(self, guess, old_m, new_m, transport, rho, dt):
        """Iterate from the same OLD state. Eliminate latent surface feedback
        from the vapor Robin condition by a local saturation tangent."""
        c, w = self.cfg, self.facet
        L = c['hfg_J_kg']
        dry = self.dry_temperature(guess)
        resistance = L/(self.gs+self.gg)
        tw = dry + resistance*self.prev_rate
        sat = lambda t: vapor_fraction(t,1.,c['pressure_Pa'])
        yeq = sat(tw)
        slope = (sat(tw+.0001)-sat(tw-.0001))/.0002
        gamma = rho*(c['D_m2_s']+self.nu_t/c['Sc_t'])
        links = scalar_diffusion(self.geo,self.state,gamma)
        # Eddy diffusion vanishes at the film; molecular resistance only.
        k = rho.ravel()[self.g]*c['D_m2_s']*w['area_m2']/w['distance_m']
        ke = k/(1+k*slope*resistance)
        y0 = yeq + slope*(dry-tw)
        source = np.zeros_like(rho, order='C')
        sink = np.zeros_like(rho, order='C')
        np.add.at(source.ravel(),self.g,ke*y0)
        np.add.at(sink.ravel(),self.g,ke)
        solved, audit = moving_species_step(
            self.y[None],old_m[:1],new_m[:1],[q[:1] for q in transport],dt,
            inflow=self.inlet,exchange=links,linear_solver=self._refined,
            supply_kg_s=source[None],sink_kg_s=sink[None])
        self.trial_y = solved[0]
        rate = ke*(self.trial_y.ravel()[self.g]-y0)
        power = np.zeros_like(new_m, order='C')
        np.add.at(power.ravel(),self.s,L*rate*self.solid_share)
        np.add.at(power.ravel(),self.g,L*rate*(1.-self.solid_share))
        self.prev_rate, self.k = rate,k
        self.heat = power
        self.balance = audit
        self.inventory = float(np.nansum(new_m[0]*self.trial_y))
        self.dt = dt
        return power

    def evaluate(self, temperature):
        """Check actual saturation and heat after updating all material cells."""
        w, c, rate = self.facet,self.cfg,self.prev_rate
        L = c['hfg_J_kg']
        self.tw = self.dry_temperature(temperature)+L*rate/(self.gs+self.gg)
        sat = vapor_fraction(self.tw,1.,c['pressure_Pa'])
        err = self.trial_y.ravel()[self.g]-sat-rate/self.k
        self.plus = float(np.maximum(rate,0.).sum())
        self.minus = float(np.maximum(-rate,0.).sum())
        e = float(self.heat.sum()-L*rate.sum())
        return dict(condensation_kg_s=self.plus,evaporation_kg_s=self.minus,
                    to_liquid_kg_s=float(rate.sum()), latent_W=float(self.heat.sum()),
                    partition_error_W=e, max_wall_Y_residual=float(np.max(abs(err))),
                    vapor_min=float(np.nanmin(self.trial_y)),vapor_max=float(np.nanmax(self.trial_y)),
                    vapor_inventory_kg=self.inventory,
                    wall_min_K=float(self.tw.min()),wall_max_K=float(self.tw.max()),
                    transfer_by_solid_kg_s={self.geo.names[p]:float(rate[w['solid_phase']==p].sum()) for p in self.wet},
                    wet_area_m2=float(w['area_m2'].sum()), patch_count=int(len(rate)),
                    **self.balance)

    def accepted(self, record):
        exchanged = self.dt*(self.plus+self.minus)
        return (abs(record['defect_kg']) < 1e-9*max(exchanged,self.inventory*1e-5,1.e-20)
                and abs(record['partition_error_W']) < 1.e-10
                and record['max_wall_Y_residual'] < 1.e-10)

    def commit(self, clock, out, step):
        self.y = self.trial_y
        self.cond += self.dt*self.plus
        self.evap += self.dt*self.minus
        np.savez_compressed(out/f'wet_flux_{step:04d}.npz', time_s=clock,dt_s=self.dt,
            cell=self.g,solid_node=self.s,solid_phase=self.facet['solid_phase'],
            area_m2=self.facet['area_m2'],point_m=self.facet['point_m'],wall_K=self.tw,
            to_liquid_kg_s=self.prev_rate, latent_W=self.prev_rate*self.cfg['hfg_J_kg'])
        return dict(vapor_Y=self.y,wet_time_s=clock,net_condensed_kg=self.cond-self.evap,
                    gross_condensed_kg=self.cond,gross_evaporated_kg=self.evap)
