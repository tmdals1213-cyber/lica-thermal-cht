"""Conservative subcell displacement at the intersection of several face fronts."""
import numpy as np


def shared_displacement(front, liquid_flux, transfer_kg, density):
    """Allocate each cell's wet film or void at most once across incident faces.

    Condensation fills the adjacent liquid cell's void first. Evaporation
    consumes the available liquid on the gas side before drawing more.
    Signed competing rates remain separate. The outer solver still checks
    the final volume fractions and retries if bulk phase capacity runs out.
    """
    dm=np.asarray(transfer_kg,float)
    if (dm.shape!=front.area.shape or not np.isfinite(dm).all()
            or not np.isfinite(density) or density<=0.):
        raise ValueError('Invalid face transfer')
    if not dm.size:
        return liquid_flux
    def use(cell,volume,available):
        total=np.bincount(cell,weights=volume)[cell]
        part=np.divide(volume,total,out=np.zeros_like(volume),where=total>0.)
        return part*np.minimum(total,available)
    added=np.maximum(dm,0.)/density
    removed=np.maximum(-dm,0.)/density
    shift=(removed-use(front.r,removed,front.wet))-use(front.l,added,front.void)
    result=[v.copy() for v in liquid_flux]
    for d,q in enumerate(result):
        mask=front.axis==d
        q.flat[front.fi[mask]]+=front.sign[mask]*shift[mask]
    return result
