"""Portable IO and the original numerical transforms."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a))+'\n')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():return datetime.now(timezone.utc).isoformat()


def npz(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def loss(y,p):
    assert np.isfinite(p).all() and (p>0).all()
    r=np.log(y)-np.log(p)
    return np.expm1(r)-r,(y-p)**2


def transform(phi,h,fit):
    hm=h[fit].mean(0);hs=np.maximum(h[fit].std(0),1e-12)
    H=np.column_stack((np.ones(len(h)),(h-hm)/hs))
    B=np.linalg.lstsq(H[fit],phi[fit],rcond=1e-10)[0]
    u=phi-H@B;center=u[fit].mean(0);sd=u[fit].std(0)
    active=sd>1e-6;scale=np.where(active,sd,1.)
    z=(u-center)/scale;z[:,~active]=0
    return z,dict(hmean=hm,hscale=hs,projection=B,center=center,scale=scale,active=active)


def apply(phi,h,c):
    H=np.column_stack((np.ones(len(h)),(h-c['hmean'])/c['hscale']))
    z=(phi-H@c['projection']-c['center'])/c['scale'];z[:,~c['active']]=0
    return z


def stocks(period): return read(ROOT/'configs/universe.json')[period]
def basis(d,kind='Compact_Fixed3'):
    if kind!='Compact_Fixed3': raise ValueError(kind)
    lag=d['asymmetric'][:,::-1,:]
    phi=np.concatenate([lag[:,a:b,:].mean(1) for a,b in [(0,5),(5,22),(22,96)]],axis=1)
    groups=[np.arange(j*5,j*5+5) for j in range(3)]
    return phi,groups,None,None
