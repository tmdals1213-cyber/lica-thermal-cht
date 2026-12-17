"""Plot the actual analytic rotor/heatsink setup and measured startup history."""
from pathlib import Path
import argparse,json,os,sys,itertools
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from lica_thermal.fan_system import joined_history


def box_faces(vertices):
    return [[vertices[i] for i in indices] for indices in [(0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5)]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    s=json.loads((a.run/'input.json').read_text(encoding='utf-8'));r=s['rotor'];g=s['geometry'];h=joined_history(a.run)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(13,8));gs=fig.add_gridspec(2,2,height_ratios=[2.2,1],left=.065,right=.94,top=.88,bottom=.14,hspace=.18,wspace=.3)
    ax=fig.add_subplot(gs[0,:],projection='3d');faces=[]
    for b in g['heatsink_boxes_mm']:
        verts=np.array(list(itertools.product(*zip(b['lower_mm'],b['upper_mm']))))
        faces+=box_faces(verts[:,[0,2,1]])
    ax.add_collection3d(Poly3DCollection(faces,facecolors='#e8b448',edgecolors='#806323',linewidths=.4))
    faces=[];beta=np.deg2rad(r['pitch_deg']);r0=.5*(r['hub_radius_mm']+r['tip_radius_mm'])
    half=[.5*(r['tip_radius_mm']-r['hub_radius_mm']),.5*r['chord_mm'],.5*r['thickness_mm']]
    for n in range(r['blades']):
        alpha=2*np.pi*n/r['blades'];pts=[]
        for rr,c,t in itertools.product(*[[-v,v] for v in half]):
            rad=r0+rr;tan=c*np.cos(beta)-t*np.sin(beta);x=c*np.sin(beta)+t*np.cos(beta)-62.86
            y=rad*np.cos(alpha)-tan*np.sin(alpha);z=rad*np.sin(alpha)+tan*np.cos(alpha);pts.append([x,z,y])
        faces+=box_faces(np.asarray(pts))
    ax.add_collection3d(Poly3DCollection(faces,facecolors='#c9515b',edgecolors='#722d33',linewidths=.4))
    theta=np.linspace(0,2*np.pi,64)
    for x in [s['mesh']['lower_mm'][0],-62.86,s['mesh']['upper_mm'][0]]:
        ax.plot(np.full(theta.shape,x),g['casing_radius_mm']*np.sin(theta),g['casing_radius_mm']*np.cos(theta),color='#8797a1',alpha=.6,lw=.8)
    for angle in np.linspace(0,2*np.pi,8,endpoint=False):
        ax.plot([s['mesh']['lower_mm'][0],s['mesh']['upper_mm'][0]],[g['casing_radius_mm']*np.sin(angle)]*2,[g['casing_radius_mm']*np.cos(angle)]*2,color='#8797a1',alpha=.3,lw=.7)
    ax.set(xlim=(s['mesh']['lower_mm'][0],s['mesh']['upper_mm'][0]),ylim=(-12,12),zlim=(-12,12),xlabel='x [mm]',ylabel='z [mm]',zlabel='y [mm]')
    ax.set_box_aspect((3.5,1,1));ax.view_init(elev=24,azim=-65)
    ax.legend(handles=[Patch(color='#c9515b',label='Actual rotating pitched blades'),Patch(color='#e8b448',label='Fixed conducting base + fins'),Patch(color='#8797a1',label='Duct wall')],loc='upper left',fontsize=9)
    ax.text2D(.68,.90,'Equal ambient-pressure openings\nNo prescribed flow rate',transform=ax.transAxes,fontsize=10)
    ax=fig.add_subplot(gs[1,0]);ax.plot(h['time_s']*1000,abs(h['rpm']),color='#c9515b');ax.axhline(abs(r['rpm']),ls='--',lw=.7,color='#777')
    ax.set(xlabel='Physical time [ms]',ylabel='Rotation rate [rpm]',title='Computed startup: imposed rotation only');ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,1]);ax.plot(h['time_s']*1000,h['Q_inlet_m3_s']*1e6,label='Inlet');ax.plot(h['time_s']*1000,h['Q_outlet_m3_s']*1e6,label='Outlet')
    ax.set(xlabel='Physical time [ms]',ylabel='Calculated volume flow [mL/s]',title='Flow responds to rotor and fixed geometry');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('LICA | actual rotating fan + fixed heatsink integration',fontsize=17,weight='bold',y=.96)
    fig.text(.5,.055,'Analytic demonstration geometry, original moving IBM and pressure opening solver.\nStartup commissioning only: laminar, constant density; settled cooling and rotating-wall SST are not yet established.',ha='center',fontsize=9,color='#455661')
    fig.savefig(a.run/'fan_setup.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
