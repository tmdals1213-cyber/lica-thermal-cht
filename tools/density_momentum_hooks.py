"""Shared conservative mass-convection/local-density hook for original LICA RHS."""
import re
from build_native_solid import replace_once

def momentum(s):
    s=replace_once(s,'       USE MOD_COMMON','       USE MOD_COMMON\n       USE LICA_LOWMACH_STATE, ONLY: LM_FACE,LM_REFERENCE_DENSITY,LM_DILATION')
    # Original velocity interpolants carry momentum. The cross interpolants
    # below now carry mass; the uniform-grid restriction makes the dual-cell
    # flux balance the average of the two adjacent pressure-cell balances.
    for var,velocity,c in [('VNX','V',2),('VSX','V',2),('WCX','W',3),('WFX','W',3),
            ('UEY','U',1),('UWY','U',1),('WCY','W',3),('WFY','W',3),
            ('UEZ','U',1),('UWZ','U',1),('VNZ','V',2),('VSZ','V',2)]:
        pattern=r'(?m)^       '+var+r'=[^\n]+$'
        def mass_line(m):
            return re.sub(r'\b'+velocity+r'\(([^()]+)\)',lambda z:z[0]+f'*LM_FACE({c},{z[1]})',m[0])
        s,n=re.subn(pattern,mass_line,s)
        if n!=1:raise ValueError('Mass interpolant '+var)
    s=replace_once(s,'ANXX=(ANXE**2-ANXW**2)*VVDX(I)',
        'ANXX=(ANXE*.5d0*(U(I+1,J,K)*LM_FACE(1,I+1,J,K)+U(I,J,K)*LM_FACE(1,I,J,K)) &\n          -ANXW*.5d0*(U(I,J,K)*LM_FACE(1,I,J,K)+U(I-1,J,K)*LM_FACE(1,I-1,J,K)))*VVDX(I)')
    s=replace_once(s,'ANYY=VVDY(J)*(ANYN**2-ANYS**2)',
        'ANYY=VVDY(J)*(ANYN*.5d0*(V(I,J+1,K)*LM_FACE(2,I,J+1,K)+V(I,J,K)*LM_FACE(2,I,J,K)) &\n          -ANYS*.5d0*(V(I,J,K)*LM_FACE(2,I,J,K)+V(I,J-1,K)*LM_FACE(2,I,J-1,K)))')
    s=replace_once(s,'ANZZ=(ANZC**2-ANZF**2)*VVDZ(K)',
        'ANZZ=(ANZC*.5d0*(W(I,J,K+1)*LM_FACE(3,I,J,K+1)+W(I,J,K)*LM_FACE(3,I,J,K)) &\n          -ANZF*.5d0*(W(I,J,K)*LM_FACE(3,I,J,K)+W(I,J,K-1)*LM_FACE(3,I,J,K-1)))*VVDZ(K)')
    for c,v,normal in [(1,'X','ANXX+ANX1+ANX2'),(2,'Y','ANYY+ANY1+ANY2'),(3,'Z','ANZZ+ANZ1+ANZ2')]:
        old='RK3'+v+'=-'+normal.replace('+','-')
        s=replace_once(s,old,'RK3'+v+'=-('+normal+')/LM_FACE('+str(c)+',I,J,K)')
        s=replace_once(s,f'RK3{v}=RK3{v}+FLOAT(ILES)*RHS1(I,J,K,{c})',
            f'RK3{v}=RK3{v}+FLOAT(ILES)*RHS1(I,J,K,{c})*LM_REFERENCE_DENSITY/LM_FACE({c},I,J,K)')
        key=f'       RHS1(I,J,K,{c})=DT'
        s=replace_once(s,key,f'       AL{v}=(AL{v}+LM_DILATION({c},I,J,K))*LM_REFERENCE_DENSITY/LM_FACE({c},I,J,K)\n'+key)
    return s
