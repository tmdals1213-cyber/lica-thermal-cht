import unittest,importlib.util
import numpy as np
from scipy.sparse import diags
from lica_thermal.pressure_direct import factorize
class DirectTests(unittest.TestCase):
 @unittest.skipUnless(importlib.util.find_spec('pypardiso'),'optional PyPardiso not installed')
 def test_same_symmetric_and_nonsymmetric_equations(self):
  for lower in (-.25,-.4):
   A=diags([np.full(95,lower),np.full(96,2.),np.full(95,-.25)],[-1,0,1],format='csr');original=A.copy();b=np.column_stack([np.sin(np.arange(96)),np.cos(np.arange(96))])
   reference=factorize(A);candidate=factorize(A,'pardiso',4)
   try:
    for rhs in (b,b[:,0],b*2):
     x=candidate.solve(rhs);expected=reference.solve(rhs)
     self.assertLess(np.max(abs(A@x-rhs)),1e-12);self.assertLess(np.max(abs(x-expected)),1e-12)
    self.assertEqual((A!=original).nnz,0);self.assertEqual(candidate.threads,4)
   finally:candidate.close()
 def test_default_is_superlu(self):
  A=diags([2.,3.],format='csc');self.assertTrue(np.allclose(factorize(A).solve(np.array([2.,6.])),[1.,2.]))
if __name__=='__main__':unittest.main()
