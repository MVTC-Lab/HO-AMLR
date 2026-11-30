"""Original four-model single-source 2014 block fit."""
import numpy as np
from . import linear as quarterly
class initial:
    @staticmethod
    def flat(x): return x[:,::-1,:].transpose(0,2,1).reshape(len(x),-1).astype(float)
def compute_block(d,tr,pm,hyp,models):
 anchor,c,hcoef=quarterly.anchors(d,tr);sy=float(np.std(np.log(d['y'][tr])))
 pred={'HAR':anchor[pm],'Static':anchor[pm]*c};diag={};params=dict(har_coef=hcoef,c=np.array(c),sy=np.array(sy))
 phi=initial.flat(d['asymmetric'])
 if 'HOAMLR' in models:
  z,cfg=quarterly.transform(phi,d['har_design'],tr)
  obj=quarterly.math.StructuredObjective(z[tr],d['y'][tr],anchor[tr],sy,5,active=cfg['active'])
  pp,info=quarterly.math.solve_structured(obj,np.zeros(480),hyp['HOAMLR']['lambdas'])
  assert info['converged'],info
  pred['HOAMLR']=anchor[pm]*np.exp(sy*(z[pm]@pp[:-1]+pp[-1]));diag['HOAMLR']=info
  params.update({'HOAMLR_'+k:v for k,v in cfg.items()});params['HOAMLR_parameters']=pp
 if 'OrderedLasso_Q' in models:
  center=phi[tr].mean(0);sd=phi[tr].std(0);active=sd>1e-6;scale=np.where(active,sd,1.)
  z=(phi-center)/scale;z[:,~active]=0
  obj=quarterly.math.SparseObjective(z[tr],d['y'][tr],anchor[tr],sy,ordered=True)
  hp=hyp['OrderedLasso_Q'];total=obj.lambda_max*hp['ratio']/hp['l1_ratio'];l1=total*hp['l1_ratio'];l2=.5*total*(1-hp['l1_ratio'])
  pp,theta,pos,neg,info=quarterly.sparse.working_set(obj,np.zeros(960),l1,l2)
  if not info['converged']:pp,theta,pos,neg,info=quarterly.math.solve_sparse(obj,theta,l1,l2)
  assert info['converged'],info
  assert (np.diff(pos.reshape(5,96),axis=1)<=1e-10).all() and (np.diff(neg.reshape(5,96),axis=1)<=1e-10).all()
  pred['OrderedLasso_Q']=anchor[pm]*np.exp(sy*(z[pm]@pp[:-1]+pp[-1]));diag['OrderedLasso_Q']=info
  params.update(OrderedLasso_Q_parameters=pp,sparse_center=center,sparse_scale=scale,sparse_active=active)
 for v in pred.values():assert np.isfinite(v).all() and (v>0).all()
 return pred,diag,params

