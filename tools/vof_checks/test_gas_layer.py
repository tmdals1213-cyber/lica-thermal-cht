"""Regression tests for finite and limiting vapor links on the existing strip."""
import unittest
import numpy as np
from scipy.sparse import diags
from .gas_layer_frozen import parameters,frozen_flux
from .gas_layer_probe import PlanarLayer,replay,base,MODES
WIDTHS=(.0625,.125,.25)
FLUX='flux_kg_m2_s'


class GasLayerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj=base.fixture()
        cls.pc,cls.alpha=base.setup(cls.obj,.125,'liquid',.06,282.,.8)
        cls.runs={mode:replay(cls.obj,mode=mode,steps=4) for mode in MODES}

    def test_planar_distance_and_reversal(self):
        g=self.pc.g
        for d in range(3):
            for sign in (1,-1):
                j=sign*(np.indices(g.shape)[d]-g.shape[d]//2)
                gas=np.where(j<0,0.,np.where(j>0,1.,.06))
                layer=PlanarLayer(g,gas,d)
                self.assertEqual(layer.sign,sign)
                original=self.pc.flow.zeros()
                k=layer.coefficient(original,'centroid',2.e-9)
                np.testing.assert_allclose(k[d][layer.face],layer.area*2.e-9/(.53*g.dx[d]))
                self.assertEqual(np.count_nonzero(k[d]),layer.eps.size)
                self.assertEqual(np.count_nonzero(original[d]),0)

    def test_geometry_guards(self):
        gas=1.-self.alpha
        bad=gas.copy()
        bad[1,2,1]=.05
        with self.assertRaises(ValueError):
            PlanarLayer(self.pc.g,bad,1)
        bad=gas.copy()
        bad[:,3,:]=.85
        with self.assertRaises(ValueError):
            PlanarLayer(self.pc.g,bad,1)
        with self.assertRaises(ValueError):
            PlanarLayer(self.pc.g,np.zeros_like(gas),1)

    def test_pooled_solution_conserves_pair_mass(self):
        gas=1.-self.alpha
        layer=PlanarLayer(self.pc.g,gas,1)
        store=np.where(gas>0.,gas,1.)
        y=np.arange(gas.size).reshape(gas.shape)/gas.size
        solved=layer.pool(diags(store.ravel()),(store*y).ravel()).reshape(gas.shape)
        i,j=layer.strip,layer.bulk
        np.testing.assert_array_equal(solved[i],solved[j])
        np.testing.assert_allclose(solved[i]*(store[i]+store[j]),y[i]*store[i]+y[j]*store[j])
        np.testing.assert_allclose(solved[:,4:,:],y[:,4:,:])

    def test_frozen_response_vs_existing_scalar_step(self):
        g=self.pc.g
        mod=base.operators(.125)[1]
        layer=PlanarLayer(g,1.-self.alpha,1)
        i,j=layer.strip,layer.bulk
        for u in WIDTHS:
            p=parameters(self.obj,u)
            count=layer.eps.size
            m=np.zeros(g.shape)
            m[i],m[j]=np.array(p['mass_kg'])/count
            k=np.zeros_like(m)
            k[i],k[j]=np.array(p['surface_kg'])/count
            f=self.pc.flow.zeros()
            diff=self.pc.flow.zeros()
            diff[1][layer.face]=p['link_kg']/count
            y=np.full_like(m,p['Y0'])
            yy,out=mod.implicit_scalar(y,m,m,f,diff,0.,k*p['Ysat'],k)
            self.assertEqual(out,0.)
            flux=np.sum((y-yy)*m)/(p['area_m2']*p['duration_s'])
            np.testing.assert_allclose(flux,frozen_flux(p,steps=1),rtol=1.e-11)

    def test_frozen_limit_and_refinement(self):
        for u in WIDTHS:
            p=parameters(self.obj,u)
            k=np.array(p['surface_kg'])
            m=np.array(p['mass_kg'])
            gain=np.sum(m*(-np.expm1(-k/m)))*(p['Y0']-p['Ysat'])
            np.testing.assert_allclose(frozen_flux(p,no_link=True),
                gain/(p['area_m2']*p['duration_s']),rtol=1.e-13)
            err=[abs(frozen_flux(p,steps=n)-frozen_flux(p)) for n in (1,2,4,8,16)]
            self.assertTrue(all(a>b for a,b in zip(err,err[1:])))

    def test_row_budgets_and_pair_constraint(self):
        for mode,r in self.runs.items():
            self.assertLess(r['maxima']['pair_residual_kg'],1.e-22)
            self.assertLess(abs(r['target_minus_transfer_kg']),1.e-18)
            self.assertLess(abs(r['energy_J']),1.e-11)
            self.assertLess(abs(r['water_kg']),1.e-17)
            if mode=='pooled':
                self.assertEqual(r['maxima']['contrast'],0.)
                self.assertGreater(r['maxima']['strip_residual_kg'],1.e-16)
            else:
                self.assertLess(r['maxima']['strip_residual_kg'],1.e-22)
                self.assertLess(r['sampling_flux'],0.)
        self.assertEqual(self.runs['isolated']['summed_link_kg'],0.)
        self.assertGreater(self.runs['centroid']['summed_link_kg'],
                           self.runs['reference']['summed_link_kg'])

    def test_sign_and_saturation(self):
        for mode in MODES:
            self.assertGreater(self.runs[mode][FLUX],0.)
            for rh in (.3,1.):
                row=replay(self.obj,mode=mode,steps=2,liquid_K=298.15,rh=rh)
                if rh==1.:
                    self.assertLess(abs(row[FLUX]),1.e-13)
                else:
                    self.assertLess(row[FLUX],0.)

    def test_isolation_from_prior_solver(self):
        before=base.operators(.125)[1]
        scalar,links,solver=before.implicit_scalar,before.links,before.spsolve
        r=base.run(self.obj,side='liquid',frac=.06,steps=4,duration=.0001)
        np.testing.assert_allclose(r[FLUX],self.runs['reference'][FLUX],rtol=1.e-12)
        replay(self.obj,mode='pooled')
        self.assertIs(before.implicit_scalar,scalar)
        self.assertIs(before.links,links)
        self.assertIs(before.spsolve,solver)


if __name__=='__main__':
    unittest.main()
