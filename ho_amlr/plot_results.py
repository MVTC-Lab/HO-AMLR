"""Plot the archived QLIKE evidence without requiring raw provider data."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,npz


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/reference_figures')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    panels={period:npz(ROOT/f'results/reference/main_{period}.npz') for period in ['BPQ','VOLARE']}
    for ax,(period,d) in zip(axes,panels.items()):
        dates=d['dates'].astype('datetime64[D]');names=list(d['models'])
        for name,color in [('HAR','#737b87'),('HOAMLR','#006d9c')]:
            q=d['qlike'][:,:,names.index(name)].mean(1)
            ax.plot(dates,np.cumsum(q)/np.arange(1,len(q)+1),label='HO-AMLR' if name=='HOAMLR' else name,color=color,lw=1.3)
        ax.set(title=period,ylabel='Cumulative mean QLIKE',xlabel='Target date')
        ax.grid(alpha=.18);ax.legend(frameon=False)
    fig.savefig(a.output/'cumulative_qlike.pdf');fig.savefig(a.output/'cumulative_qlike.png',dpi=220);plt.close(fig)
    # Use a common stock order across both panels, retaining missing-period gaps.
    tickers=sorted(set().union(*(d['tickers'] for d in panels.values())))
    fig,axes=plt.subplots(1,2,figsize=(8.5,7.5),sharey=True,layout='constrained')
    for ax,(period,d) in zip(axes,panels.items()):
        names=list(d['models']);gain=100*(1-d['qlike'][:,:,names.index('HOAMLR')].mean(0)/d['qlike'][:,:,names.index('HAR')].mean(0))
        y=[tickers.index(t) for t in d['tickers']]
        ax.barh(y,gain,color=np.where(gain>=0,'#267da2','#bd6159'),height=.68)
        ax.axvline(0,color='#5b6470',lw=.7)
        ax.set(title=period,xlabel='HO-AMLR QLIKE improvement over HAR (%)',yticks=np.arange(len(tickers)),yticklabels=tickers)
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.savefig(a.output/'stock_improvements.pdf');fig.savefig(a.output/'stock_improvements.png',dpi=220);plt.close(fig)
    d=npz(ROOT/'results/reference/ablation_VOLARE.npz')
    q=d['qlike'].mean((0,1));fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    ax.bar(np.arange(len(q)),q,color=['#006d9c']+['#9fbcca']*(len(q)-1))
    ax.set(xticks=np.arange(len(q)),xticklabels=['Full','No projection','No asymmetry','One group + fusion','No Group','No Fused','No Ridge','One group'],ylabel='Mean QLIKE',title='VOLARE: controlled removals')
    ax.tick_params(axis='x',rotation=25);ax.set_ylim(0,max(q)*1.12)
    fig.savefig(a.output/'controlled_ablation.pdf');fig.savefig(a.output/'controlled_ablation.png',dpi=220);plt.close(fig)
    print('Figures written to',a.output)


if __name__=='__main__':main()
