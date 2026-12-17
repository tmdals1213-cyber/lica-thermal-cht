"""Standalone scientific figures from the saved analysis summary."""
from pathlib import Path
import os,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'reports/gyroid_design_study';rows=json.loads((out/'summary.json').read_text())['rows'];by={r['id']:r for r in rows}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.5));fig.subplots_adjust(bottom=.23,top=.79,wspace=.3)
    short=[by[n] for n in ('A1','A2','A3','A4')];long=by['R_B2'];ax=axes[0]
    ax.plot([r['hydraulic_power_W']*1e6 for r in short],[r['heat_W'] for r in short],'o-',color='#247a9c',label='16 mm core; varying flow')
    ax.scatter([long['hydraulic_power_W']*1e6],[long['heat_W']],marker='s',color='#d27133',s=65,label='32 mm core; each 0.09 kg/h',zorder=4)
    for r in short:ax.annotate(str(r['mass_flow_kg_h'])+' kg/h',(r['hydraulic_power_W']*1e6,r['heat_W']),xytext=(5,-16) if r['id']=='A1' else (5,6),textcoords='offset points',fontsize=9)
    ax.set(xscale='log',xlabel='Two-stream ideal hydraulic power [microwatt]',ylabel='Heat transfer Q [W]',title='48 cells / period, constant-property water')
    ax.set_xlim(.015,5);ax.set_ylim(0,12);ax.grid(alpha=.2);ax.legend(loc='upper left',fontsize=9)
    ax=axes[1];grids=[by[k] for k in ('base24','base36','A1')];ref=grids[-1]
    for key,label,color in [('heat_W','Heat Q','#247a9c'),('sum_total_pressure_drop_Pa','Sum of total-pressure losses','#ad5840')]:
        ax.plot([r['n'] for r in grids],[100*(r[key]/ref[key]-1) for r in grids],'o-',color=color,label=label)
    ax.axhline(0,lw=.8,color='#667788');ax.set(xlabel='Cells / 8 mm reference period',ylabel='Difference relative to n48 [%]',title='Grid sensitivity: 16 mm core, each 0.09 kg/h',xticks=[24,36,48]);ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Heat transfer and hydraulic cost',fontsize=21,fontweight='bold',y=.98)
    fig.text(.5,.87,'Doubling core length: Q +21.1%, pressure loss +98.1%, Q / hydraulic power -38.9%',ha='center',fontsize=12)
    fig.text(.5,.065,'Pressure: signed flux-weighted total pressure between stations 2 mm inside each port.\nExternal plumbing and electrical pump losses excluded. Pressure predictions remain grid sensitive; n48 is a reference, not an exact solution.',ha='center',fontsize=9,color='#526174',linespacing=1.5)
    fig.savefig(out/'performance.png',dpi=160);fig.savefig(out/'performance.pdf');plt.close(fig)


if __name__=='__main__':main()
