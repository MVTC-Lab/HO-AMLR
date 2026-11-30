"""Download public sources or import the user's own authorized provider exports."""
import argparse, io, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from .common import ROOT, stocks, write

BPQ_URL = 'https://public.econ.duke.edu/~ap172/BPQ_replication_code_data_20170703.zip'
BPQ_SHA = 'f3717cf109e263ff9ed362e51fe8113881db21e13cafd99e8cad435aadee4ca2'


def get(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def import_bpq(archive, destination):
    import openpyxl
    content = Path(archive).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != BPQ_SHA:
        raise ValueError('Wrong BPQ archive version/checksum. Use the dated 20170703 archive.')
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        nested = z.read('BPQ_replication_code_data/BPQ2016_Data.zip')
    out = Path(destination)/'BPQ'
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(nested)) as z:
        for t in stocks('BPQ'):
            blob = z.read(f'BPQ2016_Data/Data_5min/{t}_RV_5min.xlsx')
            w = openpyxl.load_workbook(io.BytesIO(blob), read_only=True, data_only=True)
            rows = list(w['1'].values)
            w.close()
            f = pd.DataFrame(rows[1:], columns=rows[0])
            f['date'] = pd.to_datetime(f.Date.astype(str), format='%Y%m%d').dt.strftime('%Y-%m-%d')
            f = f.rename(columns={'RV':'rv5','RVp':'rsp5','RVn':'rsn5','RQ':'rq5'})
            f[['date','rv5','rsp5','rsn5','rq5']].to_csv(out/f'{t}.csv', index=False)
    write(out/'SOURCE.json', dict(url=BPQ_URL, archive_sha256=digest, version='20170703'))


def import_volare(source, destination):
    source = Path(source)
    if source.is_dir():
        paths = sorted(source.glob('*.csv'))
        frames = []
        for p in paths:
            f = pd.read_csv(p, float_precision='round_trip')
            if 'symbol' not in f:
                f['symbol'] = p.name.split('_')[0].upper()
            frames.append(f)
    elif source.suffix.lower() == '.zip':
        with zipfile.ZipFile(source) as z:
            frames = [pd.read_csv(z.open(n), float_precision='round_trip') for n in z.namelist() if n.endswith('.csv')]
    else:
        frames = [pd.read_csv(source, float_precision='round_trip')]
    f = pd.concat(frames, ignore_index=True).rename(columns={'observation_date':'date'})
    f['date'] = pd.to_datetime(f.date).dt.strftime('%Y-%m-%d')
    out = Path(destination)/'VOLARE'
    out.mkdir(parents=True, exist_ok=True)
    for t in stocks('VOLARE'):
        sub = f[f.symbol.eq(t) & f.date.between('2015-01-02','2026-10-30')].copy()
        sub = sub[['date','rv5','rsp5','rsn5','rq5']].drop_duplicates().sort_values('date')
        if sub.date.duplicated().any() or len(sub) != 2975:
            raise ValueError(f'{t}: expected 2,975 unique daily observations. Export all frozen stocks, including INTC and PFE.')
        if not np.isfinite(sub.iloc[:,1:].to_numpy()).all():
            raise ValueError(f'{t}: missing/nonfinite required measures')
        sub.to_csv(out/f'{t}.csv', index=False)


def fetch_risklab(destination, selected=None):
    out = Path(destination)/'RISKLAB2014'
    out.mkdir(parents=True, exist_ok=True)
    special = {'DD':'11703','UTX':'17830','JPM':'47896','TRV':'59459'}
    cols = ['permno','yyyymmdd','qmle_trade_annual_vol','qmle_trade_ma_order','qmle_trade_ci',
            'rv5_trade_annual_vol','rv15_trade_annual_vol','qmle_quote_annual_vol',
            'qmle_quote_ma_order','qmle_quote_ci','rv5_quote_annual_vol','rv15_quote_annual_vol']
    manifest = {}
    for t in selected or stocks('RISKLAB2014'):
        matches = requests.get('https://dachxiu.chicagobooth.edu/symbol.php', params={'s':t}, timeout=60)
        matches.raise_for_status()
        exact = [r for r in matches.json() if r[1] == t and (t not in special or str(r[0]) == special[t])]
        if len(exact) != 1:
            raise ValueError(f'Ambiguous security {t}: {exact}')
        permno = str(exact[0][0])
        url = 'https://dachxiu.chicagobooth.edu/data.php?ticker='+permno
        blob = get(url)
        lines = blob.decode().splitlines()
        if lines[1] != permno:
            raise ValueError(f'Wrong provider security: {t}')
        f = pd.DataFrame([r.split() for r in lines[6:] if r.strip()], columns=cols)
        f['date'] = pd.to_datetime(f.yyyymmdd, format='%Y%m%d').dt.strftime('%Y-%m-%d')
        f['rv5_trade_annual_vol'] = pd.to_numeric(f.rv5_trade_annual_vol, errors='raise')
        duplicate = f.date.duplicated(keep=False)
        valid = np.isfinite(f.rv5_trade_annual_vol) & f.rv5_trade_annual_vol.gt(0) & ~duplicate
        # Only the original security's era is eligible, even if the symbol is reused.
        if t == 'DD': valid &= f.date.le('2017-08-31')
        if t == 'UTX': valid &= f.date.le('2020-04-02')
        f['measurement_usable'] = valid
        f = f[~duplicate & f.date.between('1997-01-01','2014-12-31')].sort_values('date')
        f[['date','rv5_trade_annual_vol','measurement_usable']].to_csv(out/f'{t}.csv', index=False)
        manifest[t] = dict(permno=permno, url=url, response_sha256=hashlib.sha256(blob).hexdigest())
        print(f'{t}: {len(f)} observations', flush=True)
    write(out/'SOURCE.json', manifest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['fetch-bpq','import-bpq','import-volare','fetch-risklab'])
    p.add_argument('--source', type=Path)
    p.add_argument('--data-root', type=Path, default=ROOT/'data/raw')
    p.add_argument('--tickers', nargs='+', help='Optional Risk Lab download subset')
    a = p.parse_args()
    if a.command == 'fetch-bpq':
        cache = a.data_root/'downloads'
        cache.mkdir(parents=True, exist_ok=True)
        file = cache/'BPQ_replication_code_data_20170703.zip'
        if not file.exists(): file.write_bytes(get(BPQ_URL))
        import_bpq(file, a.data_root)
    elif a.command == 'import-bpq':
        if not a.source: p.error('--source is required')
        import_bpq(a.source, a.data_root)
    elif a.command == 'import-volare':
        if not a.source: p.error('--source is required')
        import_volare(a.source, a.data_root)
    else:
        if a.tickers and not set(a.tickers) <= set(stocks('RISKLAB2014')): p.error('Unknown ticker')
        fetch_risklab(a.data_root, a.tickers)
    print('Data prepared. Run python -m ho_amlr.verify_data before training.')


if __name__ == '__main__': main()
