"""Convex QLIKE/MSE residual solvers and genuine signed ordered-lasso cones.

The intercept is profiled analytically; this leaves the mathematical objective
unchanged, and stabilizes optimization without any forecast clipping.
"""
import time
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

SCALES=((0,5),(5,22),(22,96))


class ProfileLoss:
    def __init__(self,x,y,anchor,sy,training_loss='qlike'):
        self.x=np.ascontiguousarray(x,dtype=float)
        self.sy=float(sy);self.n=len(y);self.kind=training_loss
        self.r=np.log(y)-np.log(anchor)
        self.meanx=self.x.mean(0)
        self.meanr=self.r.mean()
        self.last=None

    def evaluate(self,beta):
        g=self.x@beta
        if self.kind=='qlike':
            t=self.r-self.sy*g
            normalizer=logsumexp(t)
            weights=np.exp(t-normalizer)
            bias=(normalizer-np.log(self.n))/self.sy
            value=normalizer-np.log(self.n)+self.sy*np.mean(g)-self.meanr
            gradient=self.sy*(self.meanx-self.x.T@weights)
            self.weights=weights
        else:
            error=g-self.r/self.sy
            bias=-error.mean();error=error+bias
            value=.5*np.mean(error**2)
            gradient=self.x.T@error/self.n
        self.last=np.array(beta,copy=True);self.bias=float(bias)
        return float(value),gradient

    def hessp(self,beta,v):
        self.evaluate(beta)
        u=self.x@v
        if self.kind=='qlike':
            w=self.weights
            return self.sy**2*(self.x.T@(w*u)-self.x.T@w*np.sum(w*u))
        return self.x.T@(u-u.mean())/self.n


class StructuredObjective:
    def __init__(self,x,y,anchor,sy,channels,*,multiscale=True,epsilon=1e-4,active=None,tv_multiscale=None):
        self.loss=ProfileLoss(x,y,anchor,sy)
        self.channels=channels;self.epsilon=epsilon
        self.active=np.ones(x.shape[1],bool) if active is None else np.asarray(active)
        self.blocks=SCALES if multiscale else ((0,96),)
        self.tvblocks=SCALES if (multiscale if tv_multiscale is None else tv_multiscale) else ((0,96),)
        self.penalties=(0.,0.,0.)

    def evaluate(self,p):
        beta=p*self.active
        cost,grad=self.loss.evaluate(beta)
        b=beta.reshape(self.channels,96);g=grad.reshape(self.channels,96)
        lg,lf,l2=self.penalties;e=self.epsilon
        cost+=l2*np.sum(beta**2);g+=2*l2*b
        if lg:
            for a,z in self.blocks:
                v=b[:,a:z];den=np.sqrt(np.sum(v*v)+e*e)
                factor=lg*np.sqrt(v.size)
                cost+=factor*(den-e);g[:,a:z]+=factor*v/den
        if lf:
            for a,z in self.tvblocks:
                d=b[:,a+1:z]-b[:,a:z-1];den=np.sqrt(d*d+e*e)
                cost+=lf*np.sum(den-e);q=lf*d/den
                g[:,a+1:z]+=q;g[:,a:z-1]-=q
        return float(cost),g.ravel()*self.active

    def hessp(self,p,v):
        beta=p*self.active;vb=(v*self.active).reshape(self.channels,96)
        result=self.loss.hessp(beta,v*self.active).reshape(self.channels,96)
        b=beta.reshape(self.channels,96);lg,lf,l2=self.penalties;e=self.epsilon
        result+=2*l2*vb
        if lg:
            for a,z in self.blocks:
                block=b[:,a:z];vv=vb[:,a:z];den=np.sqrt(np.sum(block*block)+e*e)
                result[:,a:z]+=lg*np.sqrt(block.size)*(vv/den-block*np.sum(block*vv)/den**3)
        if lf:
            for a,z in self.tvblocks:
                d=b[:,a+1:z]-b[:,a:z-1];vd=vb[:,a+1:z]-vb[:,a:z-1]
                q=lf*e*e*vd/(d*d+e*e)**1.5
                result[:,a+1:z]+=q;result[:,a:z-1]-=q
        return result.ravel()*self.active


def solve_structured(objective,start,penalties):
    tick=time.perf_counter();objective.penalties=penalties;trace=[]
    def callback(p):
        if len(trace)%25==0:
            val,grad=objective.evaluate(p)
            trace.append(dict(objective=val,gradient_inf=float(np.max(np.abs(grad)))))
        else:trace.append({})
    result=minimize(objective.evaluate,start,jac=True,method='L-BFGS-B',callback=callback,
        options=dict(maxiter=2000,maxls=50,gtol=1e-7,ftol=1e-13,maxcor=20))
    value,gradient=objective.evaluate(result.x);fallback=False
    if np.max(np.abs(gradient))>1e-5:
        fallback=True
        result=minimize(objective.evaluate,result.x,jac=True,hessp=objective.hessp,method='Newton-CG',
            options=dict(maxiter=300,xtol=1e-10))
        value,gradient=objective.evaluate(result.x)
    objective.loss.evaluate(result.x*objective.active)
    return np.r_[result.x*objective.active,objective.loss.bias],dict(
        converged=bool(np.isfinite(value) and np.max(np.abs(gradient))<=1e-5),
        gradient_inf=float(np.max(np.abs(gradient))),objective=value,
        iterations=int(result.nit),fallback=fallback,seconds=time.perf_counter()-tick,
        message=str(result.message),trace=[v for v in trace if v])


def ordered_design(x,channels):
    # Positive increments theta_j=(j+1)(beta_j-beta_{j+1}) >= 0.
    # This invertible cone parametrization is the signed ordered lasso,
    # not an unconstrained lasso with a new label.
    return np.cumsum(x.reshape(len(x),channels,96),axis=2).reshape(len(x),-1)/np.tile(np.arange(1,97),channels)


def ordered_coefficients(theta,channels):
    increments=theta.reshape(channels,96)/np.arange(1,97)
    return np.cumsum(increments[:,::-1],axis=1)[:,::-1].ravel()


class SparseObjective:
    def __init__(self,x,y,anchor,sy,*,ordered=False,channels=5,training_loss='qlike'):
        self.original_x=x;self.ordered=ordered;self.channels=channels;self.p=x.shape[1]
        self.design=ordered_design(x,channels) if ordered else x
        self.loss=ProfileLoss(self.design,y,anchor,sy,training_loss)
        self.l1=0.;self.l2=0.
        _,g=self.loss.evaluate(np.zeros(self.p));self.lambda_max=max(float(np.max(np.abs(g))),1e-12)

    def evaluate(self,theta):
        net=theta[:self.p]-theta[self.p:]
        value,grad=self.loss.evaluate(net)
        value+=self.l1*np.sum(theta)
        if self.l2:
            assert not self.ordered
            value+=self.l2*np.sum(net**2);grad+=2*self.l2*net
        return float(value),np.r_[grad+self.l1,-grad+self.l1]

    def coefficients(self,theta):
        positive=theta[:self.p];negative=theta[self.p:]
        self.loss.evaluate(positive-negative)
        if self.ordered:
            positive=ordered_coefficients(positive,self.channels)
            negative=ordered_coefficients(negative,self.channels)
        return np.r_[positive-negative,self.loss.bias],positive,negative


def solve_sparse(objective,start,l1,l2):
    tick=time.perf_counter();objective.l1=l1;objective.l2=l2
    result=minimize(objective.evaluate,start,jac=True,method='L-BFGS-B',
        bounds=[(0,None)]*len(start),options=dict(maxiter=6000,maxls=60,maxcor=30,gtol=1e-7,ftol=1e-13))
    value,g=objective.evaluate(result.x)
    pg=result.x-np.maximum(0.,result.x-g)
    retry=False
    if np.max(np.abs(pg))>1e-5:
        retry=True
        result=minimize(objective.evaluate,result.x,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(start),
            options=dict(maxiter=16000,maxls=100,maxcor=50,gtol=1e-8,ftol=1e-15))
        value,g=objective.evaluate(result.x);pg=result.x-np.maximum(0.,result.x-g)
    params,positive,negative=objective.coefficients(result.x)
    return params,result.x.copy(),positive,negative,dict(
        converged=bool(np.isfinite(value) and np.max(np.abs(pg))<=1e-5),
        projected_gradient_inf=float(np.max(np.abs(pg))),objective=value,iterations=int(result.nit),
        retry=retry,seconds=time.perf_counter()-tick,message=str(result.message))

