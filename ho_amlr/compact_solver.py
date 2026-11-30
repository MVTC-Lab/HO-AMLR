"""Convex profiled-QLIKE solver with exact group proximal steps."""
import numpy as np
from scipy.special import logsumexp

class Objective:
    def __init__(self,x,y,anchor,sy,groups,ridge=1e-4):
        self.x=x;self.r=np.log(y)-np.log(anchor);self.sy=sy;self.groups=groups;self.ridge=ridge
        self.mx=x.mean(0);self.n=len(y)
        _,g=self.smooth(np.zeros(x.shape[1]))
        self.lambda_max=max(float(np.linalg.norm(g[j])/np.sqrt(len(j))) for j in groups)
    def smooth(self,beta):
        g=self.x@beta;t=self.r-self.sy*g;n=logsumexp(t)
        weights=np.exp(t-n);self.bias=(n-np.log(self.n))/self.sy
        value=n-np.log(self.n)+self.sy*g.mean()-self.r.mean()+self.ridge*np.sum(beta**2)
        grad=self.sy*(self.mx-self.x.T@weights)+2*self.ridge*beta
        return float(value),grad
    def penalty(self,beta,lam):return lam*sum(np.sqrt(len(j))*np.linalg.norm(beta[j]) for j in self.groups)
    def prox(self,value,step,lam):
        out=value.copy()
        for j in self.groups:
            norm=np.linalg.norm(out[j]);threshold=step*lam*np.sqrt(len(j))
            out[j]*=max(0.,1-threshold/norm) if norm else 0.
        return out

def solve(obj,start,lam,tol=2e-6,maxiter=12000):
    beta=start.copy();v=beta.copy();acc=1.;L=10.
    previous=obj.smooth(beta)[0]+obj.penalty(beta,lam)
    for iteration in range(maxiter):
        value,grad=obj.smooth(v)
        while True:
            candidate=obj.prox(v-grad/L,1/L,lam);delta=candidate-v
            new,_=obj.smooth(candidate)
            if new<=value+grad@delta+.5*L*(delta@delta)+1e-13:break
            L*=2
        total=new+obj.penalty(candidate,lam)
        if total>previous+1e-12:
            v=beta.copy();acc=1.
            continue
        old=beta;beta=candidate
        _,g=obj.smooth(beta)
        residual=float(np.max(np.abs(L*(beta-obj.prox(beta-g/L,1/L,lam)))))
        if residual<=tol:break
        updated=(1+np.sqrt(1+4*acc*acc))/2
        v=beta+(acc-1)/updated*(beta-old);acc=updated;previous=total
    obj.smooth(beta)
    return np.r_[beta,obj.bias],dict(converged=residual<=1e-5,proximal_gradient_inf=residual,
        iterations=iteration+1,objective=float(obj.smooth(beta)[0]+obj.penalty(beta,lam)),
        retained_groups=int(sum(np.linalg.norm(beta[j])>1e-10 for j in obj.groups)))
