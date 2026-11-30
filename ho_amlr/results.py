"""Recompute manuscript tables and paired intervals from daily loss panels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,npz,write,loss,stocks


def paired(full,reference,block=10,reps=5000,seed=1123,tie='loss'):
    """Synchronous circular date-block bootstrap, stocks weighted equally."""
    n = len(full)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0,n,(reps,int(np.ceil(n/block))))
    ix = ((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    weights = np.array([np.bincount(a,minlength=n) for a in ix],float)/n
    gains = 100*(1-full.mean(0)/reference.mean(0))
    boot = 100*np.mean(1-(weights@full)/(weights@reference),axis=1)
    lo,hi = np.quantile(boot,[.025,.975])
    if tie == 'gain': ties = np.abs(gains) <= 1e-7
    else: ties = np.isclose(full.mean(0),reference.mean(0),rtol=1e-10,atol=1e-12)
    return dict(improvement_pct=float(gains.mean()),ci_low=float(lo),ci_high=float(hi),
                wins=int(((gains>0)&~ties).sum()),ties=int(ties.sum()),
                losses=int(((gains<0)&~ties).sum()),stocks=full.shape[1],block=block)


def tables(panel,period):
    q,m = panel['qlike'],panel['mse']
    assert q.shape == m.shape and q.ndim == 3
    assert np.isfinite(q).all() and np.isfinite(m).all()
    assert (q >= -1e-12).all() and (m >= 0).all()
    names,tickers = panel['models'].astype(str),panel['tickers'].astype(str)
    rows,stocks_rows = [],[]
    for j,name in enumerate(names):
        for i,t in enumerate(tickers):
            stocks_rows.append(dict(period=period,ticker=t,model=name,n=len(q),qlike=q[:,i,j].mean(),mse=m[:,i,j].mean()))
        rows.append(dict(period=period,model=name,qlike=q[:,:,j].mean(0).mean(),mse=m[:,:,j].mean(0).mean()))
    return pd.DataFrame(rows),pd.DataFrame(stocks_rows)


def _panels_from_retraining(source,period,kind):
    qs,ms = [],[]
    dates = None
    expected = npz(ROOT/('results/reference/external_2014.npz' if kind == 'external' else f'results/reference/{kind}_{period}.npz'))
    models = expected['models'].astype(str)
    for t in stocks(period):
        path = source/(f'ablation/{period}/{t}_test.npz' if kind == 'ablation' else f'predictions/{period}/{t}_test.npz')
        a = npz(path)
        np.testing.assert_array_equal(a['dates'],expected['dates'])
        q,m = [],[]
        for name in models:
            if name in ['LSTM','iTransformer']:
                neural = npz(source/f'neural/{period}/{t}/{name}_test.npz')
                np.testing.assert_array_equal(neural['dates'],a['dates'])
                np.testing.assert_array_equal(neural['truth'],a['truth'])
                np.testing.assert_array_equal(neural['seeds'],np.arange(2021,2026))
                qq,mm = loss(neural['truth'][None,:],neural['prediction'])
                qq,mm = qq.mean(0),mm.mean(0)
            else: qq,mm = loss(a['truth'],a['prediction_selected_'+name])
            q.append(qq);m.append(mm)
        qs.append(np.stack(q,-1));ms.append(np.stack(m,-1))
        dates = a['dates']
    return dict(qlike=np.stack(qs,1),mse=np.stack(ms,1),dates=dates,tickers=np.array(stocks(period)),models=models)


def reproduce(output,reference=True,source=None,bootstrap=True):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    main,stock_rows,intervals,ablation,ablation_intervals = [],[],[],[],[]
    for period in ['BPQ','VOLARE']:
        a = npz(ROOT/f'results/reference/main_{period}.npz') if reference else _panels_from_retraining(source,period,'main')
        frame,detail = tables(a,period)
        main.append(frame);stock_rows.append(detail)
        if reference:
            for metric in ['qlike','mse']:
                for k,name in enumerate(['LSTM','iTransformer']):
                    j=list(a['models']).index(name)
                    np.testing.assert_allclose(a['neural_'+metric][:,:,:,k].mean(0),a[metric][:,:,j],rtol=1e-13,atol=1e-15)
        full = a['qlike'][:,:,list(a['models']).index('HOAMLR')]
        if bootstrap:
            for ref in ['HAR','Static','LASSO_Q','ElasticNet_Q','OrderedLasso_Q','LSTM','iTransformer']:
                other = a['qlike'][:,:,list(a['models']).index(ref)]
                for block in [10,20]: intervals.append(dict(period=period,reference=ref,**paired(full,other,block)))
        aa = npz(ROOT/f'results/reference/ablation_{period}.npz') if reference else _panels_from_retraining(source,period,'ablation')
        frame,_ = tables(aa,period)
        ablation.append(frame)
        # The manuscript's primary ablation is VOLARE only; BPQ is archived context.
        if bootstrap and period == 'VOLARE':
            for j,name in enumerate(aa['models'][1:],start=1):
                for block in [10,20]:
                    ablation_intervals.append(dict(period=period,removed=str(name),**paired(aa['qlike'][:,:,0],aa['qlike'][:,:,j],block,tie='gain')))
    main = pd.concat(main,ignore_index=True)
    main['mse_display_multiplier'] = np.where(main.period.eq('VOLARE'),1e7,1.)
    main['mse_display'] = main.mse*main.mse_display_multiplier
    main.to_csv(output/'main_comparison.csv',index=False)
    pd.concat(stock_rows).to_csv(output/'stock_level.csv',index=False)
    pd.DataFrame(intervals).to_csv(output/'paired_intervals.csv',index=False)
    pd.concat(ablation).to_csv(output/'controlled_ablation.csv',index=False)
    pd.DataFrame(ablation_intervals).to_csv(output/'ablation_intervals.csv',index=False)
    ext = npz(ROOT/'results/reference/external_2014.npz') if reference else _panels_from_retraining(source,'RISKLAB2014','external')
    frame,detail = tables(ext,'RISKLAB2014')
    frame.to_csv(output/'external_2014.csv',index=False)
    detail.to_csv(output/'external_stock_level.csv',index=False)
    ext_intervals = []
    if bootstrap:
        for j,ref in enumerate(ext['models'][1:],start=1):
            for block in [10,20]:
                ext_intervals.append(dict(reference=str(ref),**paired(ext['qlike'][:,:,0],ext['qlike'][:,:,j],block,tie='gain')))
    pd.DataFrame(ext_intervals).to_csv(output/'external_intervals.csv',index=False)
    errors = {}
    if reference:
        expected = pd.read_csv(ROOT/'results/reference/main_expected.csv')
        matched = main.merge(expected,on=['period','model'],suffixes=['','_expected'])
        assert len(matched) == 20
        for metric in ['qlike','mse']:
            np.testing.assert_allclose(matched[metric],matched[metric+'_expected'],rtol=1e-11,atol=1e-14)
            errors[metric] = float(np.max(abs(matched[metric]-matched[metric+'_expected'])))
        expected_ab = pd.read_csv(ROOT/'results/reference/ablation_expected.csv').query("period == 'VOLARE' and evaluation == 'controlled'")
        got_ab = pd.concat(ablation).merge(expected_ab,on=['period','model'],suffixes=['','_expected'])
        assert len(got_ab) == 8
        np.testing.assert_allclose(got_ab[['qlike','mse']],got_ab[['qlike_expected','mse_expected']],rtol=1e-10,atol=1e-14)
        if bootstrap:
            expected_pair = pd.read_csv(ROOT/'results/reference/main_intervals_expected.csv').query("scheme == 'selected' and model == 'HOAMLR'")
            got_pair = pd.DataFrame(intervals).merge(expected_pair,on=['period','reference','block'],suffixes=['','_expected'])
            assert len(got_pair) == 20
            for col in ['improvement_pct','ci_low','ci_high']:
                np.testing.assert_allclose(got_pair[col],got_pair[col+'_expected'],rtol=1e-9,atol=1e-10)
            expected_ab_pair = pd.read_csv(ROOT/'results/reference/ablation_intervals_expected.csv').query("period == 'VOLARE' and evaluation == 'controlled'")
            got_ab_pair = pd.DataFrame(ablation_intervals).merge(expected_ab_pair,on=['period','removed','block'],suffixes=['','_expected'])
            assert len(got_ab_pair) == 14
            for col in ['improvement_pct','ci_low','ci_high']:
                np.testing.assert_allclose(got_ab_pair[col],got_ab_pair[col+'_expected'],rtol=1e-9,atol=1e-10)
            expected_ext = pd.read_csv(ROOT/'results/reference/external_intervals_expected.csv')
            got = pd.DataFrame(ext_intervals).merge(expected_ext,on=['reference','block'],suffixes=['','_expected'])
            for col in ['ci_low','ci_high']:
                np.testing.assert_allclose(got[col],got[col+'_expected'],rtol=1e-10,atol=1e-10)
        timing=[]
        for period in ['BPQ','VOLARE']:
            a=npz(ROOT/f'results/reference/timing_{period}.npz')
            for k,stage in enumerate(a['stages']):
                for j,name in enumerate(a['models']):
                    timing.append(dict(period=period,stage=str(stage),model=str(name),qlike=a['qlike'][:,:,j,k].mean(0).mean(),mse=a['mse'][:,:,j,k].mean(0).mean()))
        timing=pd.DataFrame(timing)
        timing.to_csv(output/'timing_diagnosis.csv',index=False)
        expected_t=pd.read_csv(ROOT/'results/reference/timing_expected.csv')
        got=timing.merge(expected_t,on=['period','stage','model'],suffixes=['','_expected'])
        np.testing.assert_allclose(got[['qlike','mse']],got[['qlike_expected','mse_expected']],rtol=1e-10,atol=1e-13)
    else:
        timing=[]
        for period in ['BPQ','VOLARE']:
            daily={k:[] for k in ['fixed','once','quarterly']}
            mse={k:[] for k in daily}
            for t in stocks(period):
                a=npz(source/f'diagnostics/{period}/{t}_test.npz')
                expected=npz(ROOT/f'results/reference/main_{period}.npz')
                np.testing.assert_array_equal(a['dates'],expected['dates'])
                for k in daily:
                    q,m=loss(a['truth'],a['prediction_'+k]);daily[k].append(q.mean());mse[k].append(m.mean())
            for k in daily:timing.append(dict(period=period,stage=k,model='HOAMLR',qlike=float(np.mean(daily[k])),mse=float(np.mean(mse[k]))))
        pd.DataFrame(timing).to_csv(output/'timing_diagnosis.csv',index=False)
    write(output/'VERIFIED.json',dict(passed=True,mode='archived daily losses' if reference else 'retrained predictions',
          bootstrap_reps=5000 if bootstrap else 0,blocks=[10,20],seed=1123,main_rows=20,
          neural_loss_average_not_prediction_ensemble=True,max_main_errors=errors,
          full_training_was_run_by_this_command=False))
    print(main.query("model == 'HOAMLR'")[['period','model','qlike','mse_display']].to_string(index=False))
    print('Verified; tables written to',output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--reference',action='store_true',help='Recompute using bundled derived daily losses')
    g.add_argument('--from-runs',type=Path,help='Require complete newly retrained predictions for all three datasets')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/tables')
    p.add_argument('--no-bootstrap',action='store_true')
    a=p.parse_args()
    reproduce(a.output,a.reference,a.from_runs,not a.no_bootstrap)


if __name__=='__main__': main()
