"""Portable quarterly experiments using the manuscript's frozen selections."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .common import ROOT, read, write, npz, loss, sha, stocks, transform
from .data import load
from . import linear


def masks(d, part, scheme, quarter=None):
    quarters = pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy()
    target = d['split'] == part
    if quarter: target &= quarters == quarter
    if not target.any(): raise ValueError(f'No {part} observations in {quarter}')
    for q in pd.unique(quarters[target]):
        pm = target & (quarters == q)
        first = np.flatnonzero(pm)[0]
        ix = np.arange(first)
        if scheme == 'rolling1000': ix = ix[-1000:]
        tr = np.zeros(len(target), bool)
        tr[ix] = True
        assert d['dates'][tr][-1] < d['dates'][pm][0]
        yield q, tr, pm


def blend(raw, static, alpha):
    return static*np.exp(alpha*np.log(raw/static))


def _save(file, **arrays):
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **arrays)


def run_linear(period, ticker, output, data_root=None, part='test', quarter=None):
    if period == 'RISKLAB2014':
        return run_external(ticker, output, data_root, part, quarter)
    d = load(period, ticker, data_root, include_test=(part == 'test'))
    hp = read(ROOT/'configs/linear_penalties.json')[f'{period}/{ticker}']
    choices = read(ROOT/'configs/linear_selections.json')[f'{period}/{ticker}']
    target = d['split'] == part
    if quarter:
        target &= pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy() == quarter
    raw = {}
    for scheme in ['expanding','rolling1000']:
        predictions = {n: np.zeros(target.sum()) for n in linear.MODELS}
        for q, tr, pm in masks(d, part, scheme, quarter):
            path = Path(output)/f'checkpoints/{period}/{ticker}/{part}/{scheme}/{q}.npz'
            if path.exists():
                meta = read(path.with_suffix('.json'))
                if sha(path) != meta['checkpoint_sha256']: raise ValueError(f'Changed checkpoint: {path}')
                cp = npz(path)
                np.testing.assert_array_equal(cp['fit_dates'], d['dates'][tr])
                np.testing.assert_array_equal(cp['predict_dates'], d['dates'][pm])
                pred = {n:cp['prediction_'+n] for n in linear.MODELS}
            else:
                pred = linear.fit_block(d, tr, pm, hp, path)
            for n in linear.MODELS: predictions[n][pm[target]] = pred[n]
            print(f'{period}/{ticker} {part} {scheme} {q}', flush=True)
        raw[scheme] = predictions
    arrays = {f'prediction_{s}_{n}': raw[s][n] for s in raw for n in linear.MODELS}
    if part == 'test':
        for n in linear.MODELS:
            c = choices[n]['selected']
            p = raw[c['scheme']][n]
            if n in ['HOAMLR','HO_Compact']: p = blend(p, raw[c['scheme']]['Static'], c['alpha'])
            arrays['prediction_selected_'+n] = p
    suffix = '_'+quarter if quarter else ''
    path = Path(output)/f'predictions/{period}/{ticker}_{part}{suffix}.npz'
    _save(path, dates=d['dates'][target], truth=d['y'][target], **arrays)
    return path


def run_external(ticker, output, data_root=None, part='test', quarter=None):
    from .external import compute_block
    d = load('RISKLAB2014', ticker, data_root, include_test=(part == 'test'))
    config = read(ROOT/'configs/external_selections.json')
    hp = config['penalties'][ticker]
    choices = config['choices'][ticker]
    models = ['HAR','Static','HOAMLR','OrderedLasso_Q']
    schemes = ['expanding','rolling1000'] if part == 'validation' else sorted({c['selected']['scheme'] for c in choices.values()})
    target = d['split'] == part
    if quarter: target &= pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy() == quarter
    raw = {}
    for scheme in schemes:
        pred = {n:np.zeros(target.sum()) for n in models}
        for q, tr, pm in masks(d, part, scheme, quarter):
            pp, diag, params = compute_block(d, tr, pm, hp, models)
            for n in models: pred[n][pm[target]] = pp[n]
            path = Path(output)/f'checkpoints/RISKLAB2014/{ticker}/{part}/{scheme}/{q}.npz'
            _save(path, fit_dates=d['dates'][tr], predict_dates=d['dates'][pm],
                  **params, **{'prediction_'+n:p for n,p in pp.items()})
            write(path.with_suffix('.json'), dict(last_realized_target=d['dates'][tr][-1],
                  first_prediction_target=d['dates'][pm][0], diagnostics=diag, sha256=sha(path)))
            print(f'RISKLAB2014/{ticker} {scheme} {q}', flush=True)
        raw[scheme] = pred
    arrays = {f'prediction_{s}_{n}': raw[s][n] for s in raw for n in models}
    if part == 'test':
        for n in models:
            c = choices[n]['selected']
            p = raw[c['scheme']][n]
            if n == 'HOAMLR': p = blend(p, raw[c['scheme']]['Static'], c['alpha'])
            arrays['prediction_selected_'+n] = p
    suffix = '_'+quarter if quarter else ''
    path = Path(output)/f'predictions/RISKLAB2014/{ticker}_{part}{suffix}.npz'
    _save(path, dates=d['dates'][target], truth=d['y'][target], **arrays)
    return path


def run_ablation(period, ticker, output, data_root=None, quarter=None):
    from . import ablation as a
    d = load(period, ticker, data_root, include_test=True)
    hp = read(ROOT/'configs/linear_penalties.json')[f'{period}/{ticker}']['HOAMLR']
    c = read(ROOT/'configs/linear_selections.json')[f'{period}/{ticker}']['HOAMLR']['selected']
    target = d['split'] == 'test'
    if quarter: target &= pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy() == quarter
    pred = {n:np.zeros(target.sum()) for n in a.MODELS}
    for q, tr, pm in masks(d, 'test', c['scheme'], quarter):
        anchor, constant, coef = linear.anchors(d, tr)
        sy = float(np.std(np.log(d['y'][tr])))
        zz, cc = a.coordinates(a.features(d,'HOAMLR'), d['har_design'], tr)
        lam = np.asarray(hp['lambdas'],float)
        obj = linear.math.StructuredObjective(zz[tr],d['y'][tr],anchor[tr],sy,5,active=cc['active'])
        full, info = a.checked_solve(obj,np.zeros(480),lam)
        values = {'HOAMLR': anchor[pm]*np.exp(sy*(zz[pm]@full[:-1]+full[-1]))}
        diagnostic = {'HOAMLR':info}
        params = {'parameters_HOAMLR':full}
        for name in a.MODELS[1:]:
            cfg = a.CONFIG[name]
            penalties = lam.copy()
            for index,removed in enumerate(['NoGroup','NoFused','NoRidge']):
                if name == removed: penalties[index] = 0.
            if name == 'NoFused' and lam[1] == 0:
                values[name] = values['HOAMLR'].copy()
                diagnostic[name] = dict(converged=True,exact_full_reuse=True)
                params['parameters_'+name] = full.copy()
                continue
            if name in ['NoOrthogonal','NoAsym']:
                z, coord = a.coordinates(a.features(d,name),d['har_design'],tr,cfg['orthogonal'])
            else: z, coord = zz, cc
            obj = linear.math.StructuredObjective(z[tr],d['y'][tr],anchor[tr],sy,
                    5 if cfg['asymmetric'] else 4,multiscale=cfg['multiscale'],
                    tv_multiscale=cfg['tv_multiscale'],active=coord['active'])
            p, info = a.checked_solve(obj,np.zeros(z.shape[1]),penalties)
            values[name] = anchor[pm]*np.exp(sy*(z[pm]@p[:-1]+p[-1]))
            params['parameters_'+name] = p
            diagnostic[name] = info
        for n in a.MODELS:
            pred[n][pm[target]] = blend(values[n],anchor[pm]*constant,c['alpha'])
        path = Path(output)/f'ablation_checkpoints/{period}/{ticker}/{q}.npz'
        _save(path,fit_dates=d['dates'][tr],predict_dates=d['dates'][pm],**params)
        write(path.with_suffix('.json'),dict(diagnostics=diagnostic,scheme=c['scheme'],alpha=c['alpha'],sha256=sha(path)))
        print(f'ablation {period}/{ticker} {q}',flush=True)
    suffix = '_'+quarter if quarter else ''
    path = Path(output)/f'ablation/{period}/{ticker}_test{suffix}.npz'
    _save(path,dates=d['dates'][target],truth=d['y'][target],**{'prediction_selected_'+n:p for n,p in pred.items()})
    return path


def run_neural(period,ticker,output,data_root=None,quarter=None,device='cpu',save_models=False):
    from . import neural
    d = load(period,ticker,data_root,include_test=True)
    target = d['split'] == 'test'
    if quarter: target &= pd.to_datetime(d['dates']).to_period('Q').astype(str).to_numpy() == quarter
    all_hp = read(ROOT/'configs/neural_hyperparameters.json')
    all_choices = read(ROOT/'configs/neural_selections.json')
    paths = []
    for model in ['LSTM','iTransformer']:
        key = f'{period}/{ticker}/{model}'
        hp, choice = all_hp[key],all_choices[key]
        predictions = np.zeros((5,target.sum()))
        for q,tr,pm in masks(d,'test',choice['scheme'],quarter):
            path = Path(output)/f'neural_checkpoints/{period}/{ticker}/{model}/{q}.npz'
            if path.exists():
                meta = read(path.with_suffix('.json'))
                if sha(path) != meta['sha256']: raise ValueError('Changed neural checkpoint')
                saved = npz(path)
                np.testing.assert_array_equal(saved['fit_dates'],d['dates'][tr])
                np.testing.assert_array_equal(saved['predict_dates'],d['dates'][pm])
                pp = saved['prediction']
            else:
                pp, logs = [], []
                for seed in neural.SEEDS:
                    p,state,info,mean,scale = neural.run_fit(d,tr,pm,model,seed,hp['learning_rate'],device,epochs=hp['epochs'][str(seed)])
                    pp.append(p);logs.append(info)
                    if save_models:
                        import torch
                        destination = path.parent/f'{q}_{seed}.pt'
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        torch.save(dict(state=state,mean=mean,scale=scale),destination)
                pp = np.stack(pp)
                _save(path,fit_dates=d['dates'][tr],predict_dates=d['dates'][pm],prediction=pp)
                write(path.with_suffix('.json'),dict(seeds=logs,sha256=sha(path),scheme=choice['scheme'],device=device))
            predictions[:,pm[target]] = pp
            print(f'neural {period}/{ticker}/{model} {q}',flush=True)
        suffix = '_'+quarter if quarter else ''
        path = Path(output)/f'neural/{period}/{ticker}/{model}_test{suffix}.npz'
        _save(path,dates=d['dates'][target],truth=d['y'][target],prediction=predictions,seeds=np.array(neural.SEEDS))
        paths.append(path)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=['linear','neural','ablation','external'])
    p.add_argument('--periods',nargs='+',choices=['BPQ','VOLARE'],default=['BPQ','VOLARE'])
    p.add_argument('--tickers',nargs='+',help='Default: every frozen stock in each period')
    p.add_argument('--data-root',type=Path,default=ROOT/'data/raw')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/retrain')
    p.add_argument('--part',choices=['validation','test'],default='test',help='Linear/external experiments only')
    p.add_argument('--quarter',help='Pilot only, e.g. 2023Q1; writes separately named partial outputs')
    p.add_argument('--device',default='cpu',help='Neural only: cpu or cuda:0')
    p.add_argument('--save-models',action='store_true',help='Also retain neural state dictionaries')
    a = p.parse_args()
    if a.experiment in ['neural','ablation'] and a.part != 'test':
        p.error('--part validation is supported for linear/external only')
    from .verify_data import verify
    periods = ['RISKLAB2014'] if a.experiment == 'external' else a.periods
    for period in periods:
        chosen = a.tickers or stocks(period)
        if not set(chosen) <= set(stocks(period)): p.error(f'Unknown ticker for {period}')
        for t in chosen:
            verify(period,t,a.data_root,include_test=a.part=='test')
            contract=dict(experiment=a.experiment,period=period,ticker=t,
                code={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'ho_amlr').rglob('*.py')},
                settings={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'configs').rglob('*') if f.is_file()},
                device=a.device if a.experiment=='neural' else None,
                save_models=a.save_models if a.experiment=='neural' else None)
            contract_path=a.output/f'contracts/{a.experiment}_{period}_{t}.json'
            if contract_path.exists():
                if read(contract_path)!=contract:
                    raise ValueError('Code, device or settings changed. Choose a fresh --output directory.')
            else: write(contract_path,contract)
            if a.experiment == 'linear': run_linear(period,t,a.output,a.data_root,a.part,a.quarter)
            elif a.experiment == 'external': run_external(t,a.output,a.data_root,a.part,a.quarter)
            elif a.experiment == 'ablation': run_ablation(period,t,a.output,a.data_root,a.quarter)
            else: run_neural(period,t,a.output,a.data_root,a.quarter,a.device,a.save_models)


if __name__ == '__main__': main()
