import unittest
import numpy as np
from revised_vmd import decompose


class RevisedVMDChecks(unittest.TestCase):
    def test_batch_and_amplitude_invariance(self):
        x=np.random.default_rng(41).normal(100,10,(3,60))
        bands,info=decompose(x)
        self.assertTrue(info["converged"].all())
        one,diag=decompose(x[1:2])
        np.testing.assert_allclose(one[0],bands[1],atol=1e-10)
        amplified,_=decompose(x*100)
        np.testing.assert_allclose(amplified/100,bands,atol=1e-8)
        self.assertEqual(diag["iterations"][0],info["iterations"][1])

    def test_zero_and_constant(self):
        x=np.array([[0.]*60,[35.]*60])
        bands,info=decompose(x)
        self.assertTrue(info["converged"].all())
        np.testing.assert_allclose(bands[:,:,0],x,atol=1e-10)
        np.testing.assert_allclose(bands[:,:,1:],0,atol=1e-10)

    def test_iteration_cap_is_visible(self):
        x=np.random.default_rng(9).normal(100,8,(1,60))
        _,info=decompose(x,max_iterations=1)
        self.assertFalse(info["converged"][0])
        self.assertEqual(info["iterations"][0],1)
