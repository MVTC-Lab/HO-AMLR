"""Original float64 torch objective/optimizer for the fixed-Train BPQ diagnostic."""
import numpy as np
import torch,time
from scipy.optimize import minimize
SCALES=((0,5),(5,22),(22,96))
def log_forecast(log_anchor,residual,target_scale): return log_anchor.double()+target_scale*residual.double()
def qlike_from_log(log_prediction,target):
    z=target.double().log()-log_prediction.double()
    return torch.expm1(z)-z
class Objective:
    def __init__(self,z,y,anchor,sy,channels,multiscale,device,epsilon,active=None):
        self.x=torch.tensor(z,dtype=torch.float64,device=device)
        self.y=torch.tensor(y,dtype=torch.float64,device=device)
        self.la=torch.tensor(np.log(anchor),dtype=torch.float64,device=device)
        self.sy,self.channels,self.multiscale,self.epsilon=sy,channels,multiscale,epsilon
        self.n=len(y)
        self.active=torch.tensor(np.ones(z.shape[1],dtype=bool) if active is None else active,device=device)
        self.blocks=SCALES if multiscale else ((0,96),)
        self.lambdas=(0.,0.,0.)
        self.calls=0
        self.last_x=None

    def set_penalty(self,values):
        self.lambdas=values
        self.last_x=None
        self.calls=0

    def evaluate(self,theta):
        if self.last_x is not None and np.array_equal(theta,self.last_x):return self.last_value,self.last_gradient.copy()
        with torch.no_grad():
            p=torch.as_tensor(theta,dtype=torch.float64,device=self.x.device)
            beta=p[:-1]*self.active
            g=self.x@beta+p[-1]
            logf=log_forecast(self.la,g,self.sy)
            cost=qlike_from_log(logf,self.y).mean()
            ratio=torch.exp(self.y.log()-logf)
            derivative=self.sy*(1-ratio)/self.n
            grad_beta=self.x.T@derivative
            grad_bias=derivative.sum()
            lg,lf,l2=self.lambdas
            cost=cost+l2*beta.square().sum()
            gp=grad_beta.reshape(self.channels,96)
            b=beta.reshape(self.channels,96)
            gp.add_(2*l2*b)
            for a,z in self.blocks:
                block=b[:,a:z]
                if lg:
                    den=torch.sqrt(block.square().sum()+self.epsilon**2)
                    factor=lg*np.sqrt(block.numel())
                    cost=cost+factor*(den-self.epsilon)
                    gp[:,a:z].add_(factor*block/den)
                if lf:
                    diff=b[:,a+1:z]-b[:,a:z-1]
                    den=torch.sqrt(diff.square()+self.epsilon**2)
                    cost=cost+lf*(den-self.epsilon).sum()
                    value=lf*diff/den
                    gp[:,a+1:z].add_(value)
                    gp[:,a:z-1].sub_(value)
            gradient=torch.cat((gp.flatten()*self.active,grad_bias.reshape(1)))
            value=float(cost)
            gradient=gradient.cpu().numpy()
            self.cached_ratio=ratio
            self.cached_beta=b.clone()
        self.calls+=1
        self.last_x=np.array(theta,copy=True)
        self.last_value,self.last_gradient=value,gradient.copy()
        return value,gradient

    def hessp(self,theta,vector):
        self.evaluate(theta)
        with torch.no_grad():
            v=torch.tensor(vector,dtype=torch.float64,device=self.x.device)
            vb=(v[:-1]*self.active).reshape(self.channels,96)
            u=self.x@(v[:-1]*self.active)+v[-1]
            q=(self.sy**2)*self.cached_ratio*u/self.n
            result=(self.x.T@q).reshape(self.channels,96)
            lg,lf,l2=self.lambdas
            result.add_(2*l2*vb)
            b=self.cached_beta
            for a,z in self.blocks:
                block=b[:,a:z]
                vv=vb[:,a:z]
                if lg:
                    den=torch.sqrt(block.square().sum()+self.epsilon**2)
                    result[:,a:z].add_(lg*np.sqrt(block.numel())*(vv/den-block*(block*vv).sum()/den**3))
                if lf:
                    diff=b[:,a+1:z]-b[:,a:z-1]
                    vd=vb[:,a+1:z]-vb[:,a:z-1]
                    value=lf*self.epsilon**2*vd/(diff.square()+self.epsilon**2)**1.5
                    result[:,a+1:z].add_(value)
                    result[:,a:z-1].sub_(value)
            return torch.cat((result.flatten()*self.active,q.sum().reshape(1))).cpu().numpy()


def solve(objective,start,lambdas,settings):
    objective.set_penalty(lambdas)
    trace=[]
    tick=time.perf_counter()
    steps=0
    def callback(x):
        nonlocal steps
        steps+=1
        if steps%25==0:
            value,gradient=objective.evaluate(x)
            trace.append(dict(iteration=steps,objective=value,gradient_inf=float(np.max(np.abs(gradient)))))
    value,g=objective.evaluate(start)
    trace.append(dict(iteration=0,objective=value,gradient_inf=float(np.max(np.abs(g)))))
    result=minimize(objective.evaluate,start,jac=True,method='L-BFGS-B',callback=callback,
        options=dict(maxiter=settings['max_iterations'],maxls=settings['max_line_search'],
                     gtol=settings['gtol'],ftol=settings['ftol'],maxcor=20))
    value,gradient=objective.evaluate(result.x)
    fallback=False
    if np.max(np.abs(gradient))>settings['accept_gradient_inf']:
        fallback=True
        result=minimize(objective.evaluate,result.x,jac=True,hessp=objective.hessp,method='Newton-CG',
            callback=callback,options=dict(maxiter=300,xtol=1e-10))
        value,gradient=objective.evaluate(result.x)
    finite=np.isfinite(result.x).all() and np.isfinite(value) and np.isfinite(gradient).all()
    converged=bool(finite and np.max(np.abs(gradient))<=settings['accept_gradient_inf'])
    trace.append(dict(iteration=steps,objective=value,gradient_inf=float(np.max(np.abs(gradient)))))
    return result.x.copy(),dict(converged=converged,solver_success=bool(result.success),message=str(result.message),
        objective=value,gradient_inf=float(np.max(np.abs(gradient))),iterations=steps,
        evaluations=objective.calls,fallback=fallback,seconds=time.perf_counter()-tick,trace=trace)

