"""Shared-output gradient and causal pooling checks."""
import copy
import unittest
import numpy as np
import test_qualifier as qtest
from train_multitask import fit,predict,objective,WIDTH
from train_qualifier import normalizers,prepare,source_weights,labels,fit_prior,prior_logit


class MultiTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qtest.Tests.setUpClass();cls.rows=qtest.Tests.rows

    def test_multioutput_gradient(self):
        cache=prepare(normalizers(self.rows),self.rows)
        Y,y=labels(self.rows);w=source_weights(self.rows)
        scale=np.sqrt(np.average(Y*Y,axis=0,weights=w));scale[scale<1e-12]=1.
        p=fit_prior(self.rows,w,y);offset=prior_logit(p,self.rows)
        g,d=cache["x"].shape[1],cache["z"].shape[1]
        rng=np.random.default_rng(42);theta=rng.normal(0.,.03,g*4+d*WIDTH+9*WIDTH)
        def f(q):return objective(q,cache,offset,y,Y/scale,w,10.,.5)
        loss,grad=f(theta)
        for j in (0,5,g*4+2,len(theta)-1,len(theta)-WIDTH-1):
            e=np.zeros(len(theta));e[j]=1e-5
            fd=(f(theta+e)[0]-f(theta-e)[0])/2e-5
            self.assertAlmostEqual(fd,grad[j],places=5)

    def test_permutation_and_training_only(self):
        m=fit(self.rows,10.,2.)
        a=self.rows[0];b=copy.deepcopy(a)
        for k in b["zone_features"]:b["zone_features"][k].reverse()
        z,risk=predict(m,[a]);z2,risk2=predict(m,[b])
        np.testing.assert_allclose(z,z2,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(risk,risk2,rtol=1e-10,atol=1e-10)
        rr=copy.deepcopy(self.rows);rr[-1]["split"]="holdout"
        with self.assertRaisesRegex(ValueError,"development rows"):fit(rr,10.,2.)


if __name__=="__main__":
    unittest.main()
