"""Original quarterly estimator; portable imports and output paths only."""
import time
import numpy as np
from .common import *
from . import objectives as math, sparse_solver as sparse
from .compact_solver import Objective,solve
MODELS=['HAR','Static','HAR_RS','HARQ','LASSO_Q','ElasticNet_Q','OrderedLasso_Q','HOAMLR','HO_Compact']
def anchors(d,train):
    h=d['har_design'];X=np.column_stack((np.ones(len(h)),h));ix=np.flatnonzero(train);n=len(ix)
    A=np.cumsum(np.einsum('ni,nj->nij',X[ix],X[ix]),axis=0)
    B=np.cumsum(X[ix]*np.log(d['y'][ix])[:,None],axis=0)
    out=np.zeros(len(h));out[ix]=d['raw_rv'][d['positions'][ix]]
    # One-day labels at earlier sample indices are fully realized by the origin.
    coeff=np.linalg.solve(A[59:n-1],B[59:n-1,:,None])[...,0]
    out[ix[60:]]=np.exp(np.einsum('ni,ni->n',X[ix[60:]],coeff))
    final=np.linalg.lstsq(X[train],np.log(d['y'][train]),rcond=None)[0]
    out[~train]=np.exp(X[~train]@final)
    c=float(np.mean(d['y'][train]/out[train]));return out,c,final


def fit_block(d,tr,pm,hyp,outfile):
    anchor,c,harcoef=anchors(d,tr);sy=float(np.std(np.log(d['y'][tr])))
    out={'HAR':anchor[pm],'Static':anchor[pm]*c};checkpoint=dict(har_coef=harcoef,c=np.array(c),sy=np.array(sy))
    diagnostics={};y=d['y'];tick=time.perf_counter()
    for name in ['HAR_RS','HARQ']:
        x=d['rs'] if name=='HAR_RS' else np.column_stack((d['har_level'],d['har_level'][:,0]*(d['rq_daily']-d['rq_daily'][tr].mean())))
        center=x[tr].mean(0);scale=np.maximum(x[tr].std(0),1e-12);z=(x-center)/scale
        X=np.column_stack((z,np.ones(len(z))));params=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0];pred=X[pm]@params
        mode=hyp[name].get('prediction_filter','positive_only');lo=y[tr].min();hi=y[tr].max()
        bad=pred<=0 if mode=='positive_only' else ((pred<lo)|(pred>hi));out[name]=np.where(bad,y[tr].mean(),pred)
        checkpoint.update({name+'_parameters':params,name+'_center':center,name+'_scale':scale})
        diagnostics[name]=dict(converged=True,replacements=int(bad.sum()),filter_mode=mode)
    phi=d['asymmetric'][:,::-1,:].transpose(0,2,1).reshape(len(y),480)
    z,config=transform(phi,d['har_design'],tr)
    obj=math.StructuredObjective(z[tr],y[tr],anchor[tr],sy,5,active=config['active'])
    params,info=math.solve_structured(obj,np.zeros(480),hyp['HOAMLR']['lambdas'])
    if not info['converged']:raise RuntimeError(('HO',outfile,info))
    out['HOAMLR']=anchor[pm]*np.exp(sy*(z[pm]@params[:-1]+params[-1]));diagnostics['HOAMLR']=info
    checkpoint.update({'HOAMLR_'+k:v for k,v in config.items()});checkpoint['HOAMLR_parameters']=params
    # Original sparse baselines use the same 480 raw columns, without orthogonalization.
    raw_center=phi[tr].mean(0);sd=phi[tr].std(0);active=sd>1e-6;scale=np.where(active,sd,1.)
    zz=(phi-raw_center)/scale;zz[:,~active]=0
    checkpoint.update(sparse_center=raw_center,sparse_scale=scale,sparse_active=active)
    for name in ['LASSO_Q','ElasticNet_Q','OrderedLasso_Q']:
        hp=hyp[name];ordered=name.startswith('Ordered');obj=math.SparseObjective(zz[tr],y[tr],anchor[tr],sy,ordered=ordered)
        total=obj.lambda_max*hp['ratio']/hp['l1_ratio'];l1=total*hp['l1_ratio'];l2=.5*total*(1-hp['l1_ratio'])
        params,theta,pos,neg,info=sparse.working_set(obj,np.zeros(960),l1,l2)
        if not info['converged']:params,theta,pos,neg,info=math.solve_sparse(obj,theta,l1,l2)
        if not info['converged']:raise RuntimeError((name,outfile,info))
        out[name]=anchor[pm]*np.exp(sy*(zz[pm]@params[:-1]+params[-1]));diagnostics[name]=info
        checkpoint.update({name+'_parameters':params,name+'_positive':pos,name+'_negative':neg})
    compact,groups,_,_=basis(d,'Compact_Fixed3');zc,cc=transform(compact,d['har_design'],tr)
    obj=Objective(zc[tr],y[tr],anchor[tr],sy,groups)
    params,info=solve(obj,np.zeros(15),obj.lambda_max*hyp['HO_Compact']['ratio'])
    if not info['converged']:raise RuntimeError(('Compact',outfile,info))
    out['HO_Compact']=anchor[pm]*np.exp(sy*(zc[pm]@params[:-1]+params[-1]));diagnostics['HO_Compact']=info
    checkpoint.update({'HO_Compact_'+k:v for k,v in cc.items()});checkpoint['HO_Compact_parameters']=params
    outfile.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(outfile,fit_dates=d['dates'][tr],predict_dates=d['dates'][pm],**checkpoint,**{'prediction_'+k:v for k,v in out.items()})
    write(outfile.with_suffix('.json'),dict(last_realized_target=d['dates'][tr][-1],first_prediction_target=d['dates'][pm][0],
        fit_n=int(tr.sum()),seconds=time.perf_counter()-tick,diagnostics=diagnostics,checkpoint_sha256=sha(outfile),
        all_fits_converged=True,only_prior_realized_labels=True))
    assert d['dates'][tr][-1]<d['dates'][pm][0]
    return out

