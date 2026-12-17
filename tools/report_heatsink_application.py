"""Schematic and source-traceable scientific plots for the three-fin CHT case."""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lica_thermal.model import build
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from plot_longitudinal_fin import polygons

STUDY=ROOT/'runs/heatsink_application_001'
REPORT=ROOT/'reports/heatsink_application_001'


def axes3d(ax):
    ax.set(xlim=(0,96),ylim=(0,16),zlim=(-2,12),xlabel='x [mm]',ylabel='z [mm]',zlabel='')
    ax.set_box_aspect((3.5,1.2,1));ax.view_init(elev=24,azim=-65)
    ax.tick_params(labelsize=8,pad=0)
    ax.text2D(.02,.80,'Height y [mm]',transform=ax.transAxes,fontsize=8,color='#536576')


def box_faces(lo,hi):
    faces=[]
    for d in range(3):
        other=[a for a in range(3) if a!=d]
        for side in [0,1]:
            verts=[]
            for u,v in [(0,0),(1,0),(1,1),(0,1)]:
                p=np.array(lo,dtype=float);p[d]=[lo,hi][side][d]
                p[other[0]]=[lo,hi][u][other[0]];p[other[1]]=[lo,hi][v][other[1]]
                verts.append(p[[0,2,1]])
            faces.append(verts)
    return faces


def schematic(plan):
    spec=json.loads(Path(plan['variants'][0]['case']).read_text())
    fig=plt.figure(figsize=(14,7.5),facecolor='#f6f8fb')
    ax=fig.add_axes([.025,.20,.64,.68],projection='3d',facecolor='#f6f8fb')
    faces=[];facecolors=[]
    for b in spec['geometry']['bodies']:
        g=b['geometry'];lo=np.array(g['lower_m'])*1000;hi=np.array(g['upper_m'])*1000
        bodyfaces=box_faces(lo,hi);faces.extend(bodyfaces)
        facecolors.extend(['#9aaab9' if b['name']=='base' else '#f5a45b']*len(bodyfaces))
    ax.add_collection3d(Poly3DCollection(faces,facecolors=facecolors,edgecolor='#3d5366',linewidth=.5))
    for z in [3,8,13]:ax.quiver(3,z,9,20,0,0,color='#11849a',arrow_length_ratio=.15,linewidth=2)
    for x in [16,40,64,88]:ax.quiver(x,8,-6,0,0,4,color='#cf4446',arrow_length_ratio=.3,linewidth=2)
    axes3d(ax);ax.set_zlim(-6,12)
    ax.text2D(.05,.87,'Air in: 300 K, 0.2 m/s',transform=ax.transAxes,color='#11849a',weight='bold')
    ax.text2D(.13,.02,'0.5 W applied beneath the base',transform=ax.transAxes,color='#b53437',weight='bold')
    fig.text(.07,.93,'LICA | What limits a heatsink?',fontsize=23,weight='bold',color='#153249')
    fig.text(.69,.79,'Same fins. Same flow. Same power.',fontsize=14,weight='bold',color='#153249')
    fig.text(.69,.67,'A  Ideal base-fin contact\nB  Contact resistance: 0.002 m² K/W',fontsize=12,linespacing=1.8)
    fig.text(.69,.43,'CALCULATE\nPeak base temperature\nHeat carried by each fin\nAir heating and pressure drop',fontsize=12,linespacing=1.8)
    fig.text(.07,.12,'3 fins: 32 × 6 × 2 mm  |  Solid k = 150 W/(m K)  |  24 × 14 × 16 cells',fontsize=11)
    fig.text(.07,.065,'Steady 3D flow + SST + conjugate heat transfer + density feedback.\nPrescribed fan-supply velocity; no rotor. Spanwise periodic unit, assumed inputs, coarse initial grid.',fontsize=10,color='#536576',linespacing=1.5)
    fig.savefig(REPORT/'setup.png',dpi=140);plt.close(fig)


def metrics(variant):
    run=Path(variant['run']);result=json.loads((run/'result.json').read_text())
    if not result['passed']:raise ValueError('Only converged accepted calculations may be reported')
    spec=json.loads((run/'input.json').read_text());model=build(spec['thermal_model'])
    with np.load(run/'fields.npz') as data:f={k:data[k].copy() for k in data.files}
    temp=f['temperature_K'];labels=f['body_ids'];flat=labels.ravel(order='F');tf=temp.ravel(order='F')
    fins=[]
    for name in ['fin_1','fin_2','fin_3']:
        bid=model.body_names.index(name);power=0.;area=0.;jump_sum=0.;centre_sum=0.;to_air=0.
        for face in model.internal:
            i,j=face['i'],face['j']
            wall=((flat[i]==0)&(flat[j]==bid))|((flat[j]==0)&(flat[i]==bid))
            to_air+=float(np.sum(face['g'][wall]*(tf[i[wall]]-tf[j[wall]])*np.where(flat[i[wall]]==bid,1.,-1.)))
            sel=((flat[i]==1)&(flat[j]==bid))|((flat[j]==1)&(flat[i]==bid))
            if not sel.any():continue
            q=face['g'][sel]*(tf[i[sel]]-tf[j[sel]])*np.where(flat[i[sel]]==1,1.,-1.)
            a=face['area'][sel];power+=float(q.sum());area+=float(a.sum())
            jump_sum+=float(np.sum(q*face['contact_R'][sel]))
            centre_sum+=float(np.sum((tf[i[sel]]-tf[j[sel]])*np.where(flat[i[sel]]==1,1.,-1.)*a))
        if abs(power-to_air)>1e-8:raise ValueError(f'{name} heat balance failed')
        fins.append(dict(name=name,heat_from_base_W=power,heat_to_air_W=to_air,heat_balance_defect_W=power-to_air,contact_area_m2=area,
            interface_temperature_jump_K=jump_sum/area,cell_centre_temperature_difference_K=centre_sum/area,
            max_temperature_K=float(temp[labels==bid].max())))
    # Area-mean static pressures on full-fluid x planes around the finite fins.
    xc=.5*(f['edges_x'][1:]+f['edges_x'][:-1]);pi=int(np.argmin(abs(xc-.026)));po=int(np.argmin(abs(xc-.070)))
    a=np.diff(f['edges_y'])[:,None]*np.diff(f['edges_z'])[None,:]
    p=[]
    for idx in [pi,po]:
        mask=f['fluid_mask'][idx];p.append(float(np.sum(f['p_dynamic_Pa'][idx]*a*mask)/np.sum(a*mask)))
    m=result['metrics'];peak=float(temp[labels==1].max());qsum=sum(v['heat_from_base_W'] for v in fins)
    summary=dict(name=variant['name'],contact_R_m2K_W=variant['resistance_m2K_W'],
        max_base_temperature_K=peak,max_base_temperature_C=peak-273.15,
        base_to_inlet_thermal_resistance_K_W=(peak-300.)/.5,
        outlet_bulk_temperature_K=m['outlet_bulk_temperature_K'],inlet_mass_kg_s=m['inlet_mass_kg_s'],
        inlet_volume_L_min=m['inlet_volume_m3_s']*60000.,
        static_pressure_drop_Pa=p[0]-p[1],pressure_planes_mm=[float(xc[pi]*1000),float(xc[po]*1000)],
        pressure_scope='Area-mean static difference, including duct and fins between stated planes; not fan operating point or isolated total-pressure loss.',
        fin_heat_W=qsum,base_direct_heat_W=m['heat_solid_to_fluid_W']-qsum,fin_heat_fraction=qsum/.5,fins=fins,
        relative_mass_defect=m['relative_boundary_mass_defect'],relative_heat_defect=m['relative_energy_imbalance'],
        heat_solid_to_fluid_W=m['heat_solid_to_fluid_W'],density_EOS_defect=m['density_relative_EOS_defect'],
        energy_balance_expected_outlet_K=300.+.5/(m['inlet_mass_kg_s']*1005.),
        max_nut_over_nu=float(np.max(f['nu_t_m2_s']*f['density_kg_m3']/1.8e-5)),
        outer_iterations=result['outer_iterations'],elapsed_s=result['elapsed_s'],
        source_files={str(run/n):sha(run/n) for n in ['input.json','result.json','fields.npz','code_provenance.json']})
    return summary,f


def compare(plan):
    cases=[metrics(v) for v in plan['variants']];a,b=[v[0] for v in cases]
    inputs=[json.loads(Path(v['case']).read_text()) for v in plan['variants']]
    for s in inputs:
        s.pop('name');s['geometry'].pop('contacts')
    if inputs[0]!=inputs[1]:raise ValueError('Comparison inputs differ beyond declared contact condition')
    for m,f in cases:
        if abs(m['heat_solid_to_fluid_W']-.5)>.5e-8:raise ValueError('Heat input/output does not balance')
        if abs(m['outlet_bulk_temperature_K']-m['energy_balance_expected_outlet_K'])>1e-6:raise ValueError('Outlet heating fails independent Q/(mass flow cp) balance')
        if not np.all(np.isfinite(f['temperature_K'])):raise ValueError('Nonfinite temperature')
    summary=dict(passed=True,case=STUDY.name,conditions=[a,b],
        change=dict(peak_base_K=b['max_base_temperature_K']-a['max_base_temperature_K'],
            thermal_resistance_K_W=b['base_to_inlet_thermal_resistance_K_W']-a['base_to_inlet_thermal_resistance_K_W'],
            fin_heat_W=b['fin_heat_W']-a['fin_heat_W']),
        accuracy_validated=False,scope=plan['fan_scope']+' '+plan['geometry_scope']+' '+plan['time_scope'])
    atomic_json(REPORT/'comparison.json',summary)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(16,9.4));gs=fig.add_gridspec(2,3,left=.045,right=.95,bottom=.15,top=.88,wspace=.35,hspace=.37)
    tlo=min(float(f['temperature_K'][f['body_ids']>0].min()) for _,f in cases)
    thi=max(float(f['temperature_K'][f['body_ids']>0].max()) for _,f in cases);norm=colors.Normalize(tlo,thi)
    for col,(m,f) in enumerate(cases):
        ax=fig.add_subplot(gs[0,col],projection='3d');verts,ts=polygons(f)
        ax.add_collection3d(Poly3DCollection([np.asarray(v)[:,[0,2,1]] for v in verts],facecolors=cm.inferno(norm(ts)),edgecolors='none'))
        axes3d(ax);ax.set_title(('Ideal contact' if col==0 else 'Finite contact resistance')+f" | base max {m['max_base_temperature_K']:.2f} K")
        fig.colorbar(cm.ScalarMappable(norm=norm,cmap='inferno'),ax=ax,shrink=.7,pad=.1,label='Solid temperature [K]')
    f=cases[0][1];ex,ey,ez=[f['edges_'+k]*1000 for k in 'xyz'];cx,cy,cz=[.5*(e[1:]+e[:-1]) for e in [ex,ey,ez]]
    ax=fig.add_subplot(gs[0,2]);iz=5;mask=f['fluid_mask'][:,:,iz]
    im=ax.pcolormesh(ex,ey,np.ma.masked_where(~mask,f['temperature_K'][:,:,iz]).T,cmap='inferno',vmin=300,vmax=thi,shading='flat')
    ax.set_facecolor('#d6dde5');ax.set(title=f'Ideal: fluid temperature | z={cz[iz]:g} mm',xlabel='x [mm]',ylabel='y [mm]')
    fig.colorbar(im,ax=ax,label='Fluid temperature [K]')
    ax=fig.add_subplot(gs[1,0]);iy=int(np.argmin(abs(cy-3.5)));mask=f['fluid_mask'][:,iy,:]
    speed=np.sqrt(f['u_m_s']**2+f['v_m_s']**2+f['w_m_s']**2)
    im=ax.pcolormesh(ex,ez,np.ma.masked_where(~mask,speed[:,iy,:]).T,cmap='viridis',vmin=0,shading='flat')
    xx,zz=np.meshgrid(cx,cz,indexing='ij');u=np.ma.masked_where(~mask,f['u_m_s'][:,iy,:]);w=np.ma.masked_where(~mask,f['w_m_s'][:,iy,:])
    qu=ax.quiver(xx[::2,::2],zz[::2,::2],u[::2,::2],w[::2,::2],color='white',angles='xy',scale_units='xy',scale=.06,width=.005)
    key=ax.quiverkey(qu,.90,.93,.2,'0.2 m/s',coordinates='axes',color='#263544',labelpos='W')
    key.text.set_bbox(dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
    ax.set_facecolor('#d6dde5');ax.set(title=f'Ideal: resolved flow | y={cy[iy]:g} mm',xlabel='x [mm]',ylabel='z [mm]')
    fig.colorbar(im,ax=ax,label='Speed [m/s]')
    ax=fig.add_subplot(gs[1,1]);xs=np.arange(2)
    ax.bar(xs,[a['base_direct_heat_W'],b['base_direct_heat_W']],color='#359bb5',label='Base directly to air')
    ax.bar(xs,[a['fin_heat_W'],b['fin_heat_W']],bottom=[a['base_direct_heat_W'],b['base_direct_heat_W']],color='#e69a4b',label='Through fins to air')
    ax.set(xticks=xs,xticklabels=['Ideal','Finite contact'],ylabel='Heat transfer [W]',title='Where the 0.5 W leaves',ylim=(0,.65));ax.legend(fontsize=8,loc='upper right')
    ax=fig.add_subplot(gs[1,2]);ax.axis('off')
    rows=[['Peak base [K]',f"{a['max_base_temperature_K']:.3f}",f"{b['max_base_temperature_K']:.3f}"],
          ['Rth to inlet [K/W]',f"{a['base_to_inlet_thermal_resistance_K_W']:.3f}",f"{b['base_to_inlet_thermal_resistance_K_W']:.3f}"],
          ['Outlet air [K]',f"{a['outlet_bulk_temperature_K']:.3f}",f"{b['outlet_bulk_temperature_K']:.3f}"],
          ['Static delta p [Pa]',f"{a['static_pressure_drop_Pa']:.5f}",f"{b['static_pressure_drop_Pa']:.5f}"],
          ['Heat through fins [%]',f"{100*a['fin_heat_fraction']:.1f}",f"{100*b['fin_heat_fraction']:.1f}"]]
    table=ax.table(cellText=rows,colLabels=['Metric','Ideal','Finite R'],cellLoc='center',colWidths=[.53,.235,.235],bbox=[0,.19,1,.72]);table.auto_set_font_size(False);table.set_fontsize(9)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#dae1e8');cell.set_facecolor('#e7eef5' if i==0 else '#ffffff')
    ax.set_title('Equal power and inlet flow');ax.text(.02,.03,'Static pressure planes: x = 26 and 70 mm',fontsize=8,transform=ax.transAxes)
    fig.suptitle('LICA | Contact resistance changes the cooling path',fontsize=20,weight='bold',y=.96)
    fig.text(.5,.09,f"0.5 W  |  300 K air at 0.2 m/s  |  Peak-base change: {summary['change']['peak_base_K']:+.3f} K",ha='center',fontsize=12,weight='bold')
    fig.text(.5,.04,'Calculated steady native 3D SST / low-Mach / CHT fields. Same geometry and colour scales for solid comparison.\nPrescribed fan-supply velocity; z-periodic repeated unit; coarse 5,376-cell mesh, no grid-independent performance claim.',ha='center',fontsize=9,color='#506174',linespacing=1.6)
    fig.savefig(REPORT/'comparison.png',dpi=150);plt.close(fig)
    atomic_json(REPORT/'manifest.json',dict(plan_sha256=sha(STUDY/'plan.json'),script_sha256=sha(Path(__file__)),
        outputs={n:sha(REPORT/n) for n in ['setup.png','comparison.json','comparison.png']},source='Accepted saved native fields; no synthetic flow or temperatures.'))
    print(json.dumps(dict(change=summary['change'],conditions=[{k:v for k,v in m.items() if k not in ['source_files','fins']} for m,_ in cases]),indent=2))


def main():
    global STUDY,REPORT
    p=argparse.ArgumentParser();p.add_argument('--setup-only',action='store_true')
    p.add_argument('--study',type=Path,default=STUDY);p.add_argument('--report',type=Path,default=REPORT);args=p.parse_args()
    STUDY=args.study.resolve();REPORT=args.report.resolve()
    REPORT.mkdir(parents=True,exist_ok=True);plan=json.loads((STUDY/'plan.json').read_text())
    schematic(plan)
    if not args.setup_only:compare(plan)


if __name__=='__main__':main()
