"""Prepare the first bounded nodal-Gyroid CHT case and audit its geometry.

No solver is launched. The continuous illustration and the actual cell mask are
shown separately. Level-set half width is dimensionless, not constant wall thickness.
"""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
from scipy.ndimage import label, generate_binary_structure
from lica_thermal.model import build, gyroid_field, inside
from lica_thermal.case_input import compile_case, geometry
from lica_thermal.runner import atomic_json
from run_cht_case import prepare


def make_case():
    case = json.loads((ROOT/'cases/cht_three_fin_ideal_segregated_001.json').read_text())
    case['name'] = 'Gyroid commissioning: 0.2 W heated base, resolved air passages and bypass'
    case['mesh'] = dict(lower_m=[0, -.002, 0], upper_m=[.040, .010, .012], cells=[60, 18, 18])
    case['materials']['core'] = case['materials'].pop('fin')
    case['geometry']['bodies'] = [
        dict(name='base', material='base', geometry=dict(type='box', lower_m=[0,-.002,0], upper_m=[.040,0,.012])),
        dict(name='gyroid', material='core', geometry=dict(type='gyroid_sheet',
             lower_m=[.008,0,.002], upper_m=[.024,.008,.010],
             origin_m=[.0072,-.0008,.0012], period_m=.008, level_half_width=.65))]
    case['geometry']['contacts'] = [dict(bodies=['base','gyroid'], resistance_m2K_W=0.)]
    case['boundaries']['xmin']['flow'].update(velocity_m_s=.1, k_m2_s2=3.75e-5)
    case['boundaries']['ymin']['thermal']['inward_W_m2'] = .2/(.040*.012)
    case['solve'].update(dt_s=.00125, max_steps=10000, wall_seconds=1200)
    case['coupling']['max_outer_iterations'] = 200
    return case


def geometry_audit(case, model):
    g = case['geometry']['bodies'][1]['geometry']
    rows=[]
    for n in (12,24,48,96):
        axes=[np.linspace(a,b,m+1) for a,b,m in zip(g['lower_m'],g['upper_m'],[2*n,n,n])]
        xyz=np.meshgrid(*[(a[1:]+a[:-1])/2 for a in axes],indexing='ij')
        solid=inside(g,xyz,ROOT)
        labels,count=label(solid,generate_binary_structure(3,1))
        anchored=set(np.unique(labels[:,0,:]))-{0}
        floating=int(np.count_nonzero((labels>0)&~np.isin(labels,list(anchored))))
        rows.append(dict(cells_per_period=n,solid_fraction=float(solid.mean()),
                         core_porosity=float(1-solid.mean()),solid_components=int(count),
                         solid_cells_not_connected_to_base=floating))
    if any(r['solid_cells_not_connected_to_base'] for r in rows):
        raise ValueError('Gyroid clipping leaves a floating solid fragment')
    allsolid=model.labels>0
    lab,count=label(allsolid,generate_binary_structure(3,1))
    if count!=1: raise ValueError('Actual base plus core must be face-connected')
    return dict(formula='F = sin(X)cos(Y) + sin(Y)cos(Z) + sin(Z)cos(X); solid: abs(F) <= 0.65',
        coordinates='(X,Y,Z) = 2*pi*(position-origin)/period',
        representation='Bounded trigonometric nodal approximation, not an exact minimal surface or signed distance',
        thickness='Constant dimensionless level width; physical wall thickness varies with the field gradient',
        sample_refinement=rows,actual_solid_components=count,
        pilot_porosity_absolute_error=abs(rows[0]['core_porosity']-rows[-1]['core_porosity']),
        limitation='Volume/connectivity audit only. Curved area, local heat flux and flow/thermal mesh independence remain unverified.')


def verify(case):
    """Independent identities and input rejection relevant to this extension."""
    g=case['geometry']['bodies'][1]['geometry']; checks=[]
    rng=np.random.default_rng(793)
    xyz=[rng.uniform(-.01,.03,257) for _ in range(3)]
    f=gyroid_field(g,xyz)
    for axis in range(3):
        shift=[x.copy() for x in xyz];shift[axis]+=g['period_m']
        assert np.allclose(gyroid_field(g,shift),f,atol=2e-14,rtol=0)
    checks.append('analytical period preserved on all three axes')
    origin=[np.asarray([v]) for v in g['origin_m']]
    assert abs(gyroid_field(g,origin)[0])<1e-15
    point=[np.asarray([v+g['period_m']/8]) for v in g['origin_m']]
    assert np.allclose(gyroid_field(g,point),1.5,atol=1e-14)
    checks.append('zero and analytic maximum of nodal field')
    for key,value in [('period_m',0),('level_half_width',1.5),('level_half_width',float('nan'))]:
        bad=dict(g);bad[key]=value
        try: geometry(bad,ROOT)
        except ValueError: pass
        else: raise AssertionError(f'invalid {key} accepted')
    checks.append('invalid geometry parameters rejected')
    old=json.loads((ROOT/'cases/cht_three_fin_ideal_segregated_001.json').read_text())
    oldspec,_=compile_case(old);current=build(oldspec['thermal_model'])
    archived=build(json.loads((ROOT/'runs/heatsink_segregated_001/ideal/thermal_model.json').read_text()))
    for key in ('labels','g','capacity','conductivity','source','bcdiag'):
        assert np.array_equal(getattr(current,key),getattr(archived,key)),key
    checks.append('archived planar-fin geometry and thermal operator unchanged')
    return checks


def plot_geometry(case,model,audit,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    local=json.loads((ROOT/'private/local_environment.json').read_text())
    sys.path.insert(0,local['vtk_module_dir'])
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    vtk.vtkSMPTools.Initialize(2)
    g=case['geometry']['bodies'][1]['geometry'];h=.0002
    lo=np.asarray(g['lower_m'])-h;hi=np.asarray(g['upper_m'])+h
    count=np.rint((hi-lo)/h).astype(int)+1
    axes=[np.linspace(a,b,n) for a,b,n in zip(lo,hi,count)]
    xyz=np.meshgrid(*axes,indexing='ij')
    phi=np.abs(gyroid_field(g,xyz))-g['level_half_width']
    for axis in range(3):
        phi=np.maximum(phi,(g['lower_m'][axis]-xyz[axis])/h)
        phi=np.maximum(phi,(xyz[axis]-g['upper_m'][axis])/h)
    volume=vtk.vtkImageData();volume.SetDimensions(*map(int,count));volume.SetOrigin(*lo);volume.SetSpacing(h,h,h)
    volume.GetPointData().SetScalars(numpy_to_vtk(phi.ravel(order='F'),deep=True))
    contour=vtk.vtkFlyingEdges3D();contour.SetInputData(volume);contour.SetValue(0,0);contour.Update()
    mesh=contour.GetOutput();pts=vtk_to_numpy(mesh.GetPoints().GetData())*1000
    triangles=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3)
    plt.rcParams.update({'font.size':10})
    fig=plt.figure(figsize=(14,6.8))
    for index,title in enumerate(['Intended nodal-Gyroid surface','Actual solver cells | 0.667 mm']):
        ax=fig.add_subplot(1,2,index+1,projection='3d')
        if index==0:
            ax.add_collection3d(Poly3DCollection(pts[triangles][:,:,[0,2,1]],facecolors='#d69642',linewidths=0,shade=True))
        else:
            # Crop to core and the local base; keep the actual cell faces.
            ix=np.flatnonzero((model.edges[0][:-1]>=.008-1e-12)&(model.edges[0][1:]<=.024+1e-12))
            iz=np.flatnonzero((model.edges[2][:-1]>=.002-1e-12)&(model.edges[2][1:]<=.010+1e-12))
            iy=np.flatnonzero(model.edges[1][1:]<=.008+1e-12)
            mask=model.labels[np.ix_(ix,iy,iz)]
            e=[model.edges[a][np.r_[v,v[-1]+1]]*1000 for a,v in enumerate([ix,iy,iz])]
            X,Z,Y=np.meshgrid(e[0],e[2],e[1],indexing='ij')
            colors=np.empty(mask.shape,dtype=object);colors[:]= '#d69642';colors[mask==1]='#7e8a99'
            ax.voxels(X,Z,Y,(mask>0).transpose(0,2,1),facecolors=colors.transpose(0,2,1),edgecolor='none')
        if index==0:
            ax.bar3d(8,2,-2,16,8,2,color='#7e8a99',shade=True)
        ax.set(xlim=(7,25),ylim=(1,11),zlim=(-2,9),xlabel='Flow direction x [mm]',ylabel='z [mm]',zlabel='Height y [mm]')
        ax.view_init(elev=26,azim=-62);ax.set_box_aspect((2,1,1.15));ax.set_title(title,pad=12)
    fig.suptitle('Gyroid CHT | first geometry and solver setup',fontsize=18,fontweight='bold',y=.98)
    fig.legend(handles=[Patch(color='#d69642',label='Conducting core'),Patch(color='#7e8a99',label='Heated base')],loc='lower center',bbox_to_anchor=(.5,.15),ncol=2,frameon=False)
    fig.text(.5,.105,'Air: 300 K, 0.1 m/s  |  Base heating: 0.2 W  |  Core: 16 x 8 x 8 mm; 2 x 1 x 1 periods',ha='center')
    fig.text(.5,.065,f"Pilot core porosity: {audit['sample_refinement'][0]['core_porosity']:.1%}; fine geometric sample: {audit['sample_refinement'][-1]['core_porosity']:.1%}. Side and top bypass included.",ha='center')
    fig.text(.5,.025,'Geometry preview only. The right panel is the actual whole-cell discretization; no temperature result or sharp thermal IBM is implied.',ha='center',fontsize=9,color='#46515c')
    fig.subplots_adjust(left=.025,right=.96,bottom=.22,top=.86,wspace=.08)
    fig.savefig(out/'geometry.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    proc=psutil.Process();proc.cpu_affinity([20,21])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    case=make_case();spec,preflight=compile_case(case);model=build(spec['thermal_model'])
    audit=geometry_audit(case,model);checks=verify(case)
    atomic_json(out/'case.json',case)
    atomic_json(out/'geometry_audit.json',audit)
    atomic_json(out/'verification.json',dict(passed=True,checks=checks,preflight=preflight))
    prepare(out/'case.json',out/'prepared')
    plot_geometry(case,model,audit,out)
    print(json.dumps(dict(output=str(out),shape=model.shape,fluid_cells=int(model.fluid.sum()),
          geometry_audit=audit,checks=checks),indent=2))


if __name__=='__main__':main()
