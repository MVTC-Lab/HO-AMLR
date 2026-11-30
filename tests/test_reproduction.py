import unittest
import numpy as np
from ho_amlr.common import ROOT,loss,transform,apply,npz
from ho_amlr.objectives import ProfileLoss,StructuredObjective
from ho_amlr.results import paired,tables


class ReproductionChecks(unittest.TestCase):
    def test_profiled_loss_matches_direct_qlike(self):
        rng=np.random.default_rng(18)
        x=rng.normal(size=(90,8));y=np.exp(rng.normal(size=90));anchor=np.exp(rng.normal(size=90));sy=.8
        b=rng.normal(size=8)*.03;obj=ProfileLoss(x,y,anchor,sy)
        value,gradient=obj.evaluate(b)
        pred=anchor*np.exp(sy*(x@b+obj.bias))
        self.assertAlmostEqual(value,loss(y,pred)[0].mean(),places=12)
        self.assertAlmostEqual(np.mean(y/pred),1.,places=12)
        direction=rng.normal(size=8);eps=1e-6
        numerical=(obj.evaluate(b+eps*direction)[0]-obj.evaluate(b-eps*direction)[0])/(2*eps)
        self.assertAlmostEqual(numerical,gradient@direction,places=7)

    def test_penalized_gradient_and_curvature(self):
        rng=np.random.default_rng(19);x=rng.normal(size=(100,480));y=np.exp(rng.normal(size=100));a=np.ones(100)
        obj=StructuredObjective(x,y,a,.7,5);obj.penalties=(.001,.0001,.0001)
        b=rng.normal(size=480)*.01;v=rng.normal(size=480);v/=np.linalg.norm(v);eps=1e-6
        f,g=obj.evaluate(b)
        numerical=(obj.evaluate(b+eps*v)[0]-obj.evaluate(b-eps*v)[0])/(2*eps)
        self.assertAlmostEqual(numerical,g@v,places=7)
        numerical_h=(obj.evaluate(b+eps*v)[1]-obj.evaluate(b-eps*v)[1])/(2*eps)
        np.testing.assert_allclose(obj.hessp(b,v),numerical_h,rtol=1e-5,atol=1e-7)

    def test_future_values_do_not_fit_projection_or_scaling(self):
        rng=np.random.default_rng(20);h=rng.normal(size=(300,3));phi=rng.normal(size=(300,20));phi[:,0]=h[:,0]
        train=np.arange(300)<220;z,c=transform(phi,h,train)
        hh=h.copy();pp=phi.copy();hh[~train]+=100;pp[~train]-=300
        zz,cc=transform(pp,hh,train)
        for k in c:np.testing.assert_array_equal(c[k],cc[k])
        np.testing.assert_array_equal(z[train],zz[train])
        self.assertFalse(c['active'][0])
        self.assertLess(np.max(abs(z[train].mean(0))),1e-12)
        np.testing.assert_array_equal(z,apply(phi,h,c))

    def test_qlike_unit_invariance(self):
        y=np.array([.01,.3,2.,4.]);p=np.array([.02,.4,1.,3.])
        np.testing.assert_allclose(loss(y,p)[0],loss(252*y,252*p)[0],rtol=1e-12,atol=1e-14)

    def test_bootstrap_constant_stock_gains(self):
        ref=np.tile([1.,20.],(30,1));full=ref*np.array([.9,.8])
        stat=paired(full,ref,reps=100)
        self.assertAlmostEqual(stat['improvement_pct'],15.,places=10)
        self.assertAlmostEqual(stat['ci_low'],15.,places=10)
        self.assertEqual(stat['wins'],2)

    def test_main_snapshot_and_neural_loss_aggregation(self):
        for period,n in [('BPQ',27),('VOLARE',25)]:
            a=npz(ROOT/f'results/reference/main_{period}.npz')
            self.assertEqual(a['qlike'].shape[1:],(n,11))
            self.assertEqual(a['neural_qlike'].shape[0],5)
            for j,name in enumerate(['LSTM','iTransformer']):
                k=list(a['models']).index(name)
                np.testing.assert_allclose(a['neural_qlike'][:,:,:,j].mean(0),a['qlike'][:,:,k],rtol=1e-13,atol=1e-15)
            f,_=tables(a,period)
            expected={'BPQ':.136827,'VOLARE':.199896}[period]
            self.assertAlmostEqual(float(f[f.model.eq('HOAMLR')].qlike.iloc[0]),expected,places=6)


if __name__=='__main__':unittest.main()
