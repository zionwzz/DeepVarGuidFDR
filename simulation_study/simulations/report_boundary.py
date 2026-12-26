"""Figure and table of the boundary experiment, used by report_boundary_signatures.py."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from simulations import report_style as rsty

ROOT=Path(__file__).resolve().parents[1]

def row(df,cell,calibration='NS',method='GS',q=.05):
    r=df[(df.cell==cell)&(df.calibration==calibration)&(df.method==method)&np.isclose(df.q,q)]
    assert len(r)==1,(cell,calibration,method,q)
    return r.iloc[0]


def boundary_style():
    rsty._style()
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'axes.titlesize':12,
                         'xtick.labelsize':10,'ytick.labelsize':10})

def save(fig,name):
    fig.savefig(ROOT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'figures'/f'{name}.png',bbox_inches='tight',dpi=160)
    plt.close(fig)


def direction_table(D):
    rows=[]
    for ratio in (.5,.8,1.,1.2,1.5,2.,3.):
        values=[f'{ratio:g}']
        for direction in ('level','scale','both'):
            cid=f'B_m2000_b0.5_x{ratio}'+('' if direction=='both' else '_'+direction)
            for method in ('GS','BH','Union'):values.append(f'{100*row(D,cid,"analytic",method,.1).power_mean:.1f}')
        rows.append(' & '.join(values)+r'\\')
    return rsty._table(r'Direction pooling at the $m=2000$, $\beta=0.5$ slice of the unified boundary grid. '
        r'Power (\%) at $q=0.10$, 500 repetitions per row and direction, '
        r'$\nu=\lceil10(\log m)^2\rceil$. GS and BH use the joint pair; Union fits the two coordinates at $q/2$ each. '
        r'All three methods share the data. GS and BH share the joint-score gains over Union.',
        'tab:task-directions','r'*9,[r' & \multicolumn{3}{c}{Level only} & \multicolumn{3}{c}{Scale only} & \multicolumn{3}{c}{Joint}\\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',r'$r/\beta$ & GS & BH & Union & GS & BH & Union & GS & BH & Union\\'],rows,first='l')


def boundary_figure(D):
    boundary_style();fig,axes=plt.subplots(2,3,figsize=(10,6.7),sharex=True)
    colors={500:'#548348',2000:'#3875ab',20000:'#b55a46'}
    for j,beta in enumerate((.3,.5,.7)):
        for i,metric in enumerate(('power','risk')):
            ax=axes[i,j]
            for m in (500,2000,20000):
                for method,ls in [('GS','-'),('BH','--'),('Union',':')]:
                    rr=[row(D,f'B_m{m}_b{beta}_x{x}','analytic',method,.1) for x in (.5,.8,1.,1.2,1.5,2.,3.)]
                    y=np.array([r[metric+'_mean'] for r in rr]);se=np.array([r[metric+'_mcse'] for r in rr])
                    ax.plot([.5,.8,1,1.2,1.5,2,3],y,color=colors[m],ls=ls,lw=1.25)
                    if method=='GS':ax.fill_between([.5,.8,1,1.2,1.5,2,3],y-1.96*se,y+1.96*se,color=colors[m],alpha=.12)
            ax.axvline(1,color='.5',ls='--',lw=.8);ax.grid(alpha=.15);ax.set_ylim(0,1.05 if metric=='power' else 1.18)
            ax.set_xlabel(r'Relative strength $r/\beta$')
            if i==0:ax.set_title(r'$\beta=$'+str(beta))
            if j==0:ax.set_ylabel('Power' if metric=='power' else 'Mean FDP + FNR')
    handles=[Line2D([0],[0],color=c,label=f'm = {m:,}') for m,c in colors.items()]
    handles += [Line2D([0],[0],color='.3',ls=ls,label=m) for m,ls in [('GS','-'),('BH','--'),('Union',':')]]
    fig.legend(handles=handles,loc='lower center',ncol=6,frameon=False,fontsize=11)
    fig.tight_layout(rect=(0,.055,1,1));save(fig,'task_boundary')
