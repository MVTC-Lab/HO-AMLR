"""Plot observed RV and selected HO-AMLR from complete local retraining outputs."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,npz,stocks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=ROOT/'outputs/retrain')
    p.add_argument('--period',choices=['BPQ','VOLARE'],required=True)
    p.add_argument('--tickers',nargs='+',default=['AXP','BA','IBM','MSFT'])
    p.add_argument('--output',type=Path,default=ROOT/'outputs/forecast_figures')
    a=p.parse_args()
    if not set(a.tickers)<=set(stocks(a.period)):p.error('Ticker outside the frozen universe')
    a.output.mkdir(parents=True,exist_ok=True)
    n=len(a.tickers);cols=2;rows=(n+1)//2
    fig,axes=plt.subplots(rows,cols,figsize=(9,2.7*rows),sharex=True,squeeze=False,layout='constrained')
    for ax,t in zip(axes.ravel(),a.tickers):
        d=npz(a.runs/f'predictions/{a.period}/{t}_test.npz')
        x=d['dates'].astype('datetime64[D]')
        ax.plot(x,d['truth'],color='#9ba3ad',lw=.55,label='Observed RV')
        ax.plot(x,d['prediction_selected_HOAMLR'],color='#006f9e',lw=.9,label='HO-AMLR')
        ax.set(title=t,yscale='log',ylabel='RV (native source units)')
        ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    for ax in axes.ravel()[n:]:ax.set_visible(False)
    axes.ravel()[0].legend(frameon=False,ncol=2,fontsize=9)
    fig.savefig(a.output/f'forecast_paths_{a.period}.pdf')
    fig.savefig(a.output/f'forecast_paths_{a.period}.png',dpi=220)
    plt.close(fig)
    print('Forecast panels written to',a.output)


if __name__=='__main__':main()
