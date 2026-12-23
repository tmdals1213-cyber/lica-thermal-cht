"""Candidate closure for near-pure phase interfaces on the LICA cut grid.

The input PLIC routine must return its physical unit normal via the
normal_out argument.  The liquid/vapor and momentum operators stay intact.
"""
import numpy as np


def band_geometry(flow, a, FaceFront, plic, *, lower=1.e-4, upper=.125):
    """Partition the *source* between face and mixed-cell stencils.

    A single mixed cell and its pure neighbour can share one front. When
    two cells are mixed, their PLIC contributions fade by the same weight.
    The width of this numerical band is a sensitivity parameter.
    """
    if not 0.<lower<upper<.5:
        raise ValueError("Invalid switching interval")
    g=flow.grid
    face=FaceFront(g,a,tol=upper)
    l,r=face.l,face.r
    left=1.-a.flat[l]
    right=a.flat[r]
    dist=left+right
    z=np.clip((dist-lower)/(upper-lower),0.,1.)
    weight=(1.-z)**2*(1.+2.*z)
    # Sparse face transfer and heat scatter must see the same coefficient.
    face.area*=weight
    use=np.ones(g.shape)
    np.minimum.at(use.ravel(),l,1.-weight)
    np.minimum.at(use.ravel(),r,1.-weight)
    normals=np.zeros(g.shape+(3,))
    area=plic(flow,a,use<=0.,normal_out=normals)*use
    # RMS physical width along the reconstructed normal. Exact h_d for
    # coordinate directions, equal to h on any isotropic grid.
    gap=np.full(g.shape,.5*g.dx.min())
    selected=area>0.
    gap[selected]=.5*np.linalg.norm(normals[selected]*g.dx,axis=1)
    return face,area,gap
