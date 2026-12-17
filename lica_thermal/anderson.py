"""Bounded-memory acceleration of an explicitly supplied fixed-point residual.

Used only inside one physical pressure/IBM coupling step. It does not advance
physical time and never changes conservation or convergence tolerances.
"""
import numpy as np


class AndersonIteration:
    def __init__(self, memory=6, damping=.7):
        if memory < 1 or not 0 < damping <= 1:
            raise ValueError('Positive history and damping in (0,1] required')
        self.memory=memory; self.damping=damping; self.history=[]

    def update(self, state, residual):
        x=np.asarray(state,dtype=float).ravel().copy()
        f=np.asarray(residual,dtype=float).ravel().copy()
        if x.shape!=f.shape or not np.isfinite(x).all() or not np.isfinite(f).all():
            raise ValueError('Finite, equally shaped fixed-point vectors required')
        # A changing nonlinear operator can invalidate old secants. Restart
        # history on a large residual increase; retain the original Picard step.
        reset=bool(self.history and np.linalg.norm(f)>3*np.linalg.norm(self.history[-1][1]))
        if reset:self.history=[]
        self.history.append((x,f)); self.history=self.history[-self.memory-1:]
        candidate=x+self.damping*f; accelerated=False; rank=0
        if len(self.history)>1:
            dx=np.column_stack([b[0]-a[0] for a,b in zip(self.history[:-1],self.history[1:])])
            df=np.column_stack([b[1]-a[1] for a,b in zip(self.history[:-1],self.history[1:])])
            coefficients,_,rank,_=np.linalg.lstsq(df,f,rcond=1e-10)
            trial=candidate-(dx+self.damping*df)@coefficients
            # Reject an ill-conditioned extrapolation, rather than clipping
            # either the solution or a physical residual to make a test pass.
            span=max(np.linalg.norm(x-h[0]) for h in self.history)
            safe_step=30*max(span,np.linalg.norm(self.damping*f),1e-14)
            if rank and np.isfinite(trial).all() and np.linalg.norm(trial-x)<=safe_step:
                candidate=trial; accelerated=True
        return candidate.reshape(np.shape(state)),dict(accelerated=accelerated,history=len(self.history),rank=int(rank),reset=reset)
