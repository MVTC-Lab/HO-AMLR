import time
import numpy as np
from scipy import sparse
import osqp

def working_set(obj,theta,l1,l2):
    tick=time.perf_counter();theta=theta.copy();p=obj.p;obj.l1=l1;obj.l2=l2;history=[]
    for outer in range(100):
        cancelled=np.minimum(theta[:p],theta[p:]);theta[:p]-=cancelled;theta[p:]-=cancelled
        value,g=obj.evaluate(theta);pg=theta-np.maximum(0,theta-g);err=np.abs(pg).max()
        history.append(dict(iteration=outer,objective=value,projected_gradient_inf=err))
        if err<=1e-5:break
        # KKT-violating coordinates enter; zero coordinates with positive gradients leave.
        free=np.flatnonzero((theta>1e-9)|(g<-1e-7))
        if not len(free):break
        signs=np.where(free<p,1.,-1.);indices=free%p
        A=obj.design[:,indices]*signs
        if obj.loss.kind=='qlike':
            w=obj.loss.weights;mean=w@A
            h=obj.loss.sy**2*(A.T@(w[:,None]*A)-np.outer(mean,mean))
        else:
            centered=A-A.mean(0);h=centered.T@centered/len(A)
        if l2:h+=2*l2*(indices[:,None]==indices[None,:])*(signs[:,None]*signs[None,:])
        h+=np.eye(len(free))*1e-9
        solver=osqp.OSQP();solver.setup(P=sparse.csc_matrix(h),q=g[free]-h@theta[free],A=sparse.eye(len(free),format='csc'),
            l=np.zeros(len(free)),u=np.full(len(free),np.inf),eps_abs=1e-9,eps_rel=1e-9,max_iter=30000,verbose=False,polish=True)
        solver.warm_start(x=theta[free]);solution=solver.solve()
        if solution.x is None:break
        proposed=np.zeros_like(theta);proposed[free]=np.maximum(0,solution.x);step=proposed-theta
        slope=g@step;rate=1.
        while rate>1e-10:
            candidate=theta+rate*step;v,_=obj.evaluate(candidate)
            if v<=value+1e-4*rate*slope+1e-14:break
            rate*=.5
        theta+=rate*step
        # Exact bound values eliminate accumulated subnormal active coordinates.
        theta[theta<1e-12]=0
    value,g=obj.evaluate(theta);err=np.abs(theta-np.maximum(0,theta-g)).max()
    params,pos,neg=obj.coefficients(theta)
    return params,theta,pos,neg,dict(converged=bool(err<=1e-5),projected_gradient_inf=float(err),objective=value,
        iterations=len(history),seconds=time.perf_counter()-tick,solver='KKT working-set projected Newton with OSQP subproblems',history=history)

