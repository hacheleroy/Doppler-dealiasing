import csv
import unittest
import numpy as np
from scipy.special import logsumexp,softmax
import spectra as s

class Checks(unittest.TestCase):
    def test_limit(self):
        y = s.synth('original')[0][:9]
        x = s.pack(y[:,:,None]*y[:,None,:].conj())
        scores = []
        for u in s.U:
            p,ld = s.bank(u,0,30)
            scores.append(-x@p.T-ld)
        actual = softmax(logsumexp(scores,axis=0),axis=1)
        np.testing.assert_allclose(actual,s.ref.posterior(s.A,y),atol=2e-8)

    def test_density(self):
        y = s.synth('strong',n=9)[0]
        x = s.pack(y[:,:,None]*y[:,None,:].conj())
        g = s.GRID[::400]
        for w in (0,1,16,-.3):
            p,ld = s.bank(.008,w,40,g)
            c = s.components(.008,w,40,g)
            direct = [np.linalg.slogdet(a)[1]+np.sum(y.conj()*np.linalg.solve(a,y.T).T,1).real for a in c]
            np.testing.assert_allclose(x@p.T+ld,np.array(direct).T,atol=1e-6,rtol=1e-7)

    def test_covariance(self):
        # Independent simulation check with tissue demodulated at the true centroid.
        y,v,u,w,db,r = s.synth('w4',n=25000)
        z = y*s.A.phasor(u).conj()/np.sqrt(1000)
        np.testing.assert_allclose(z.T@z.conj()/len(z),s.kernel(4),atol=.025)

    def test_reference(self):
        with (s.ROOT/'results/metrics.csv').open() as f:
            rows = {r['case']:r for r in csv.DictReader(f)}
        self.assertEqual(len(rows),30)
        y,v,*_ = s.synth('original')
        p = s.ref.posterior(s.A,y)
        np.testing.assert_allclose(s.ref.rmse(p@s.GRID-v),float(rows['dual45_16']['mean_rmse']))

    def test_replay(self):
        # Check the finite mixture against the published packet-level estimates.
        y,v,*_ = s.synth('original')
        x = s.pack(y[:,:,None]*y[:,None,:].conj())
        terms = []
        for u in s.U:
            prec,ld = s.bank(u,0,30)
            terms.append(-x@prec.T-ld)
        for ll,case in [(logsumexp(terms,axis=0),'dual45_16'),(terms[1],'wrong_tissue')]:
            d = s.score(ll,v)
            data = np.genfromtxt(s.ROOT/'results'/(case+'.csv'),names=True,delimiter=',')
            for k,field in [('mean','mean'),('order','k_mode'),('lo95','q025'),('hi95','q975')]:
                np.testing.assert_allclose(d[k],data[field],atol=2e-7)

if __name__=='__main__':
    unittest.main()
