"""Refit the original fixed-Train HO model and the raw timing contrasts."""
import argparse,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,read,write,stocks,transform,loss
from .data import load
from .experiments import masks,_save
from .external import compute_block


def legacy_inputs(d):
    """Rebuild the historical fixed-Train float32 feature/anchor interface."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    rv = d['raw_rv'];p=d['positions'];tr=d['split']=='train'
    log=pd.Series(np.log(rv));delta=log.diff().fillna(0).to_numpy()
    basic=np.column_stack((log,delta,log.rolling(5).mean(),log.rolling(22).mean()))
    eligible=np.isfinite(basic).all(1)&(np.arange(len(rv))<=p[np.flatnonzero(tr)[-1]])
    scaler=StandardScaler().fit(basic[eligible])
    basic32=scaler.transform(basic).astype('float32')
    signs=np.column_stack((np.maximum(delta,0),np.maximum(-delta,0)))
    signs=(signs-signs[eligible].mean(0))/signs[eligible].std(0)
    xx=np.stack([basic32[j-95:j+1] for j in p])
    ss=np.stack([signs[j-95:j+1] for j in p])
    x=np.concatenate((xx[:,:,:1],ss,xx[:,:,2:]),axis=-1).astype('float32')
    # The old fixed-Train interface used centered sklearn OLS, including prefixes.
    h=d['har_design'];ly=np.log(d['y']);ix=np.flatnonzero(tr)
    lp=np.log(rv)[p].copy()
    for j,i in enumerate(ix):
        if j>=60: lp[i]=LinearRegression().fit(h[ix[:j]],ly[ix[:j]]).predict(h[i:i+1])[0]
    reg=LinearRegression().fit(h[tr],ly[tr]);lp[~tr]=reg.predict(h[~tr])
    anchor=np.exp(lp);constant=float(np.mean(d['y'][tr]/anchor[tr]))
    return x,anchor,constant


def run(period,ticker,output,data_root=None,device='cpu'):
    d=load(period,ticker,data_root,True)
    tr=d['split']=='train';te=d['split']=='test';va=d['split']=='validation'
    hp=read(ROOT/'configs/linear_penalties.json')[f'{period}/{ticker}']['HOAMLR']
    config=read(ROOT/'configs/search_spaces.json')
    sy=float(np.std(np.log(d['y'][tr])))
    if period=='BPQ':
        from .fixed_objective import Objective,solve
        x,anchor,constant=legacy_inputs(d)
        phi=x[:,::-1,:].transpose(0,2,1).reshape(len(x),-1).astype(float)
        z,coord=transform(phi,d['har_design'],tr)
        protocol=config['BPQ_fixed_HO'];grid=protocol['grid']
        objective=Objective(z[tr],d['y'][tr],anchor[tr],sy,5,True,device,protocol['smoothing_epsilon'],active=coord['active'])
        start=np.zeros(481);start[-1]=np.log(constant)/sy
    else:
        from .ablation import checked_solve
        from .objectives import StructuredObjective
        x=d['asymmetric'];anchor=d['anchor'];constant=d['c']
        phi=x[:,::-1,:].transpose(0,2,1).reshape(len(x),-1)
        z,coord=transform(phi,d['har_design'],tr)
        grid=config['recent_and_2014']['structured_grid']
        objective=StructuredObjective(z[tr],d['y'][tr],anchor[tr],sy,5,active=coord['active'])
        start=np.zeros(480)
    candidates=sorted(itertools.product(grid['lambda_G'],grid['lambda_F'],grid['lambda_2']),reverse=True)
    logs=[]
    for penalties in candidates:
        if period=='BPQ':
            params,info=solve(objective,start,penalties,protocol['optimizer']);start=params
        else:
            params,info=checked_solve(objective,start,penalties);start=params[:-1]
        if not info['converged']:raise RuntimeError(info)
        logs.append(dict(lambdas=penalties,diagnostics=info))
        # Replay the original warm-start path to the published selected candidate.
        if tuple(penalties)==tuple(hp['lambdas']):break
    else:raise ValueError('Published candidate is absent from original grid')
    fixed=anchor[te]*np.exp(sy*(z[te]@params[:-1]+params[-1]))
    first=np.flatnonzero(te)[0];pretest=np.arange(len(te))<first
    once,_,_=compute_block(d,pretest,te,{'HOAMLR':hp},['HOAMLR'])
    quarterly=np.zeros(te.sum())
    for q,fit,pm in masks(d,'test','expanding'):
        pred,_,_=compute_block(d,fit,pm,{'HOAMLR':hp},['HOAMLR'])
        quarterly[pm[te]]=pred['HOAMLR']
    path=Path(output)/f'diagnostics/{period}/{ticker}_test.npz'
    _save(path,dates=d['dates'][te],truth=d['y'][te],
          prediction_fixed=fixed,prediction_once=once['HOAMLR'],prediction_quarterly=quarterly)
    write(path.with_suffix('.json'),dict(period=period,ticker=ticker,selected_lambdas=hp['lambdas'],
          fixed_original_float32_interface=period=='BPQ',warm_start_path=logs,
          timing_alpha=1,selected_by_new_test_losses=False))
    print(period,ticker,[(n,float(loss(d['y'][te],p)[0].mean())) for n,p in [('fixed',fixed),('once',once['HOAMLR']),('quarterly',quarterly)]],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--periods',nargs='+',choices=['BPQ','VOLARE'],default=['BPQ','VOLARE'])
    p.add_argument('--tickers',nargs='+')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/retrain')
    p.add_argument('--data-root',type=Path,default=ROOT/'data/raw')
    p.add_argument('--device',default='cpu',help='Original fixed BPQ objective only; requires torch')
    a=p.parse_args()
    from .verify_data import verify
    for period in a.periods:
        for t in a.tickers or stocks(period):
            verify(period,t,a.data_root)
            run(period,t,a.output,a.data_root,a.device)


if __name__=='__main__':main()
