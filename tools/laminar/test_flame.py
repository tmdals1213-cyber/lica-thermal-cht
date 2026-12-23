"""Coupling checks, including CVODES state reset and restart equivalence."""
from pathlib import Path
import tempfile,unittest
import json
import numpy as np
import cantera as ct
from lica_thermal.reacting_column import FlameColumn, fractions, exchange_step
from .case import run_case,sha

ROOT=Path('verification/laminar_001')
LE=ROOT/'le1'
MIX=ROOT/'mix'


class LaminarTests(unittest.TestCase):
    def test_reference_and_resolution(self):
        for ref in (LE,MIX):
            report=json.loads((ref/'result.json').read_text())
            self.assertTrue(report['passed'])
            self.assertEqual(report['cantera'],ct.__version__)
            self.assertEqual(report['species'],53)
            self.assertEqual(report['reactions'],325)
            for level in report['levels']:
                self.assertEqual(sha(ref/level['file']),level['sha256'])
                self.assertLess(level['mass_flux_relative'],5.e-5)
                self.assertLess(level['max_reaction_mass_defect_kg_m3_s'],1.e-8)
            self.assertLess(report['levels'][-1]['relative_speed_change'],.02)

    def test_no_hidden_negative_or_unbalanced_inputs(self):
        for y in (np.array([[.99,0.]]),np.array([[1.1,-.1]]),np.array([[np.nan,1.]])):
            with self.assertRaises(ValueError):fractions(y)
        np.testing.assert_array_equal(fractions(np.array([[1.,-1.e-14]])),[[1.,0.]])

    def test_diffusion_is_conservative(self):
        m=np.array([.02,.004,.01])
        g=np.array([.3,.7])
        y=np.array([[.7,.3],[.4,.6],[.1,.9]])
        h=np.array([-5.e5,2.e4,3.e5])[:,None]
        for data,is_y in ((y,True),(h,False)):
            z,_=exchange_step(data,m,g,.01,species=is_y)
            np.testing.assert_allclose(m@z,m@data,rtol=1.e-12)
            self.assertLess(z.max(),data.max())
            self.assertGreater(z.min(),data.min())
            if is_y:np.testing.assert_allclose(z.sum(axis=1),1.,atol=1.e-13)

    def test_chemistry_reset(self):
        # Compare the shared reactor against independent fresh reactor networks.
        a=FlameColumn.from_reference(LE/'grid_0.npz')
        t=a.T.copy()
        y=a.Y.copy()
        dt=1.e-6
        a.react(dt)
        gas=ct.Solution('gri30.yaml')
        for temp in (350.,1000.,1600.,2050.,2200.):
            i=int(np.argmin(abs(t-temp)))
            gas.TPY=t[i],a.P,y[i]
            r=ct.IdealGasConstPressureReactor(gas,clone=True)
            net=ct.ReactorNet([r])
            net.rtol=1.e-9
            net.atol=1.e-17
            net.advance(dt)
            self.assertAlmostEqual(a.T[i],r.T,places=5)
            np.testing.assert_allclose(a.Y[i],r.phase.Y,atol=2.e-10,rtol=2.e-7)

    def test_split_refinement(self):
        rates=[]
        for n in (8,16,32,64):
            folder=ROOT/('split_'+str(n))
            result=json.loads((folder/'result.json').read_text())
            self.assertTrue(result['passed'])
            self.assertEqual(result['output_sha256'],sha(folder/'state.npz'))
            for path,digest in result['signature']['code'].items():
                self.assertEqual(sha(path),digest)
            d=result['final']
            self.assertAlmostEqual(d['time_s'],16.e-6,places=13)
            self.assertLess(d['element_mass_relative'],1.e-10)
            self.assertLess(abs(d['enthalpy_defect_J_m2']),1.e-4)
            rates.append(d['mean_consumption_m_s'])
        self.assertTrue(np.all(np.diff(abs(np.diff(rates)))<0.))
        self.assertLess(abs(rates[-1]/rates[-2]-1.),.002)
        self.assertLess(abs(rates[-1]/result['initial']['consumption_m_s']-1.),.01)

    def test_no_mismatched_transport(self):
        with tempfile.TemporaryDirectory() as p:
            with self.assertRaises(ValueError):run_case(p,MIX,.25,3)

    def test_checkpoint_restart(self):
        with tempfile.TemporaryDirectory() as p:
            a,b=Path(p)/'a',Path(p)/'b'
            run_case(a,LE,.5,3,index=0,save_every=1)
            partial=run_case(b,LE,.5,3,index=0,save_every=1,stop=lambda:(b/'progress.json').exists())
            self.assertIsNone(partial)
            with self.assertRaises(ValueError):run_case(b,LE,.25,3,index=0,save_every=1)
            run_case(b,LE,.5,3,index=0,save_every=1)
            with np.load(a/'state.npz') as left,np.load(b/'state.npz') as right:
                for k in ('T_K','Y','rho_kg_m3','mass_kg_m2','time_s'):
                    np.testing.assert_allclose(left[k],right[k],rtol=1.e-11,atol=1.e-12)
