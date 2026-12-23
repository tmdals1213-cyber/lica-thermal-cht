"""Optional conservative donor-cell momentum fluxes on uniform native grids.

The native centred scheme remains the default. This option adds exactly the
upwind face-flux difference, not a changed water viscosity or a turbulence model.
"""

def donor_cell(source):
    terms={
      'RK3X=-ANXX-ANX1-ANX2':'''RK3X=-ANXX-ANX1-ANX2 &
       +.5d0*(abs(ANXE)*(U(I+1,J,K)-U(I,J,K))-abs(ANXW)*(U(I,J,K)-U(I-1,J,K)))*VVDX(I) &
       +.5d0*(abs(VNX)*(U(I,J+1,K)-U(I,J,K))-abs(VSX)*(U(I,J,K)-U(I,J-1,K)))*SSDY(J) &
       +.5d0*(abs(WCX)*(U(I,J,K+1)-U(I,J,K))-abs(WFX)*(U(I,J,K)-U(I,J,K-1)))*SSDZ(K)''',
      'RK3Y=-ANYY-ANY1-ANY2':'''RK3Y=-ANYY-ANY1-ANY2 &
       +.5d0*(abs(UEY)*(V(I+1,J,K)-V(I,J,K))-abs(UWY)*(V(I,J,K)-V(I-1,J,K)))*SSDX(I) &
       +.5d0*(abs(ANYN)*(V(I,J+1,K)-V(I,J,K))-abs(ANYS)*(V(I,J,K)-V(I,J-1,K)))*VVDY(J) &
       +.5d0*(abs(WCY)*(V(I,J,K+1)-V(I,J,K))-abs(WFY)*(V(I,J,K)-V(I,J,K-1)))*SSDZ(K)''',
      'RK3Z=-ANZZ-ANZ1-ANZ2':'''RK3Z=-ANZZ-ANZ1-ANZ2 &
       +.5d0*(abs(UEZ)*(W(I+1,J,K)-W(I,J,K))-abs(UWZ)*(W(I,J,K)-W(I-1,J,K)))*SSDX(I) &
       +.5d0*(abs(VNZ)*(W(I,J+1,K)-W(I,J,K))-abs(VSZ)*(W(I,J,K)-W(I,J-1,K)))*SSDY(J) &
       +.5d0*(abs(ANZC)*(W(I,J,K+1)-W(I,J,K))-abs(ANZF)*(W(I,J,K)-W(I,J,K-1)))*VVDZ(K)'''}
    for old,new in terms.items():
        if source.count(old)!=1:raise ValueError('Native advection signature changed: '+old)
        source=source.replace(old,new)
    return source
