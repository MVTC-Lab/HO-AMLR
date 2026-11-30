"""Original controlled-removal feature maps and solver fallback."""
import numpy as np
from scipy.optimize import minimize
from . import linear as source
from .common import transform,apply
MODELS=['HOAMLR','NoOrthogonal','NoAsym','NoScale','NoGroup','NoFused','NoRidge','NoScaleGroupOnly']
CONFIG={n:dict(orthogonal=n!='NoOrthogonal',asymmetric=n!='NoAsym',
    multiscale=n not in ['NoScale','NoScaleGroupOnly'],tv_multiscale=n!='NoScale') for n in MODELS}
def features(d,name):
    x=d['asymmetric']
    if name=='NoAsym':
        x=np.stack((x[:,:,0],x[:,:,1]-x[:,:,2],x[:,:,3],x[:,:,4]),axis=-1)
    return x[:,::-1,:].transpose(0,2,1).reshape(len(x),-1)


def coordinates(phi,h,tr,orthogonal=True):
    z,c=transform(phi,h,tr)
    if not orthogonal:
        c['projection']=np.zeros_like(c['projection'])
        c['center']=phi[tr].mean(0);sd=phi[tr].std(0)
        c['active']=sd>1e-6;c['scale']=np.where(c['active'],sd,1.)
        z=apply(phi,h,c)
    return z,c


def checked_solve(obj,start,penalties):
    p,info=source.math.solve_structured(obj,start,penalties)
    if not info['converged']:
        initial=info;obj.penalties=penalties
        res=minimize(obj.evaluate,p[:-1],jac=True,hessp=obj.hessp,method='Newton-CG',
            options=dict(maxiter=2000,xtol=1e-13))
        v,g=obj.evaluate(res.x);obj.loss.evaluate(res.x*obj.active)
        p=np.r_[res.x*obj.active,obj.loss.bias]
        info=dict(converged=bool(np.isfinite(v) and np.abs(g).max()<=1e-5),
            gradient_inf=float(np.abs(g).max()),objective=v,message=str(res.message),initial=initial)
    if not info['converged']: raise RuntimeError(info)
    return p,info

