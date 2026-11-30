"""Causal, one-day data adapters. No interpolation or cross-source splicing."""
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT, read, stocks


def _finish(rv, dates, p, split, windows, levels, *, y=None, rs=None, rq=None):
    from .linear import anchors
    if y is None:
        y = rv[p+1]
    basic = windows[:, :, [0, 1, 3, 4]].copy()
    basic[:, :, 1] -= windows[:, :, 2]
    d = dict(x=basic, asymmetric=windows, har_design=np.log(levels[p]),
             har_level=levels[p], y=y, dates=dates[p+1],
             state_dates=dates[p], target_end_dates=dates[p+1], positions=p,
             split=split, raw_dates=dates, raw_rv=rv)
    if rs is not None:
        d['rs'] = np.column_stack((rs[p], levels[p, 1:]))
        d['rq_daily'] = np.sqrt(rq[p])
    tr = split == 'train'
    anchor, c, coef = anchors(d, tr)
    d.update(anchor=anchor, static=anchor*c, c=c,
             sy=float(np.std(np.log(y[tr]))), har_coef=coef)
    assert np.isfinite(windows).all() and np.isfinite(y).all() and (y > 0).all()
    assert (d['state_dates'] < d['dates']).all()
    return d


def _channels(rv, fill_first=True):
    log = pd.Series(np.log(rv))
    delta = log.diff().fillna(0).to_numpy() if fill_first else log.diff().to_numpy()
    x = np.column_stack((log, np.maximum(delta, 0), np.maximum(-delta, 0),
                         log.rolling(5).mean(), log.rolling(22).mean()))
    s = pd.Series(rv)
    levels = np.column_stack((rv, s.rolling(5).mean(), s.rolling(22).mean()))
    return x, levels


def load(period, ticker, data_root=None, include_test=True):
    if ticker not in stocks(period):
        raise ValueError(f'{ticker} is not in the frozen {period} universe')
    root = Path(data_root) if data_root else ROOT/'data/raw'
    path = root/period/f'{ticker}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. See data/README.md and python -m ho_amlr.data_access --help.')
    raw = pd.read_csv(path, float_precision='round_trip')
    raw['date'] = pd.to_datetime(raw.date).dt.strftime('%Y-%m-%d')
    if period == 'RISKLAB2014':
        return _risklab(raw, include_test)
    if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing:
        raise ValueError(f'Dates must be unique and sorted: {path}')
    config = read(ROOT/'configs/data_protocol.json')
    if period == 'VOLARE':
        c = config['recent']
        cutoff = c['test_end'] if include_test else c['validation_end']
        raw = raw[raw.date.le(cutoff)].reset_index(drop=True)
    rv = raw.rv5.to_numpy(float)
    dates = raw.date.to_numpy(dtype='U10')
    if not (np.isfinite(rv).all() and (rv > 0).all()):
        raise ValueError('RV must be positive and finite; do not impute source observations.')
    x, levels = _channels(rv)
    if period == 'BPQ':
        schedule = pd.read_csv(ROOT/f'configs/schedules/BPQ_{ticker}.csv')
        if not include_test:
            schedule = schedule[schedule.split.ne('test')]
        p = schedule.position.to_numpy(int)
        split = schedule.split.to_numpy(dtype='U10')
        np.testing.assert_array_equal(dates[p+1], schedule.target_date.to_numpy(dtype='U10'))
        # Match the original adapter's causal truncation, not a different sample.
        rv = rv[:p.max()+2]
        dates = dates[:len(rv)]
        y = rv[p+1]
    else:
        p = np.arange(116, len(raw)-1)
        first = dates[p+1]
        split = np.full(len(p), '', dtype='U10')
        split[first <= c['train_target_end']] = 'train'
        split[(first >= c['validation_start']) & (first <= c['validation_end'])] = 'validation'
        if include_test:
            split[(first >= c['test_start']) & (first <= c['test_end'])] = 'test'
        use = split != ''
        p, split = p[use], split[use]
        # Preserve the published adapter's arithmetic, even at horizon one.
        cum = np.r_[0., np.cumsum(rv)]
        y = cum[p+2]-cum[p+1]
    windows = np.stack([x[j-95:j+1] for j in p])
    return _finish(rv, dates, p, split, windows, levels, y=y,
                   rs=raw[['rsp5','rsn5']].to_numpy(float), rq=raw.rq5.to_numpy(float))


def _risklab(raw, include_test):
    cutoff = '2014-12-31' if include_test else '2010-08-30'
    raw = raw[raw.date.le(cutoff)].copy()
    if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing:
        raise ValueError('Risk Lab dates in the evaluation history must be unique and sorted')
    usable = raw.measurement_usable
    if usable.dtype != bool:
        usable = usable.astype(str).str.lower().eq('true')
    rv = (raw.rv5_trade_annual_vol**2).where(usable)
    s = pd.Series(rv.to_numpy(), index=raw.date)
    cal = pd.read_csv(ROOT/'configs/nyse_calendar.csv', usecols=['date'])
    dates = cal.loc[cal.date.between('1997-01-01', cutoff), 'date'].to_numpy(dtype='U10')
    rv = s.reindex(dates).to_numpy(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        x, levels = _channels(rv, fill_first=False)
    p = np.arange(116, len(dates)-1)
    windows = np.stack([x[j-95:j+1] for j in p])
    y = rv[p+1]
    valid = np.isfinite(windows).all((1,2)) & np.isfinite(y) & (y > 0) & (dates[p+1] >= '1997-10-07')
    p, windows = p[valid], windows[valid]
    target = dates[p+1]
    split = np.full(len(p), 'history', dtype='U12')
    split[target <= '2007-05-01'] = 'train'
    split[(target >= '2007-05-02') & (target <= '2010-08-30')] = 'validation'
    if include_test:
        split[(target >= '2014-01-02') & (target <= '2014-12-31')] = 'test'
        expected = dates[(dates >= '2014-01-02') & (dates <= '2014-12-31')]
        assert len(expected) == 252
        np.testing.assert_array_equal(target[split == 'test'], expected)
    return _finish(rv, dates, p, split, windows, levels)
