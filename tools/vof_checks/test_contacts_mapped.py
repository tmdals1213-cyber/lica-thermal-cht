"""Small chord and read-only panel-history regressions. No new flow solve."""
import unittest
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import tracemalloc
from .stage_contacts import candidate
from lica_thermal.fwh import surface_signal
from lica_thermal.contact_precision import exact_contact
from lica_thermal.gyroid_cut import SHELL
import numpy as np
from lica_thermal.gyroid_cut import GyroidCut,WIDTH
from lica_thermal.particles import first_contact

def ridge(n=2048,shift=0.,axes=(0,1)):
    g=GyroidCut.__new__(GyroidCut)
    g.h=.001
    g.shape=(6,6,6)
    a,b=axes
    idx=np.indices((7,7,7))
    g.node_field=(WIDTH+shift)+2.*np.abs(idx[a]-idx[b])
    rnd=np.random.default_rng(111)
    p=rnd.uniform(1.1,1.65,(n,3))
    p[:,b]=p[:,a]+rnd.uniform(.002,.18,n)
    dx=rnd.uniform(-.06,.06,p.shape)
    dx[:,a]=.28
    p*=g.h
    dx*=g.h
    t=(p[:,b]-p[:,a])/(dx[:,a]-dx[:,b])
    return g,p,dx,t


def replay(kind, blocks, profile=False):
    # NPZ itself is not a memory map. Materialize each history once in a
    # temporary NPY, close the writer and reopen with read-only mappings.
    path=Path('verification/fwh_002')/(kind+'.npz')
    with np.load(path, allow_pickle=False) as data:
        arrays={'t':data['t']}
        if kind=='loads':
            L=data['L']
            arrays.update(x=data['xyz'],F=L-L.mean(axis=0))
            del L
            observer=data['observer']
            ref=data['loading']
        elif kind=='kinematics':
            x=data['x']
            arrays.update(x=x,F=np.zeros_like(x),m=data['m'])
            del x
            observer=np.array([.5,.8,.2])
            ref=data['thickness']
        else:
            raise ValueError(kind)
        tref=data['to']
    results=[]
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        maps={}
        for key in list(arrays):
            f=Path(tmp)/(key+'.npy')
            np.save(f,arrays.pop(key),allow_pickle=False)
            a=np.load(f,mmap_mode='r',allow_pickle=False)
            stack.callback(a._mmap.close)
            if not isinstance(a,np.memmap) or a.flags.writeable:
                raise AssertionError('Expected a read-only file mapping')
            maps[key]=a
        def hashes():
            return {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(tmp).glob('*.npy')}
        before=hashes()
        for block in blocks:
            if profile:
                tracemalloc.start()
            try:
                t,v,h=surface_signal(maps['t'],maps['x'],maps['F'],observer,
                                     mass_rate=maps.get('m'),panel_block=block)
                peak=tracemalloc.get_traced_memory()[1] if profile else None
            finally:
                if profile:
                    tracemalloc.stop()
            actual,silent=(v,h) if kind=='loads' else (h,v)
            np.testing.assert_array_equal(t,tref)
            np.testing.assert_array_equal(actual,ref)
            np.testing.assert_array_equal(silent,np.zeros_like(t))
            results.append(dict(block=block,peak_traced_bytes=peak,
                                max_abs_error_Pa=float(np.max(abs(actual-ref)))))
        if before!=hashes():
            raise AssertionError('Panel history modified')
        return dict(mapped_bytes=sum(x.nbytes for x in maps.values()),
                    panels=maps['F'].shape[1],frames=len(maps['t']),
                    samples=len(ref),signal_peak_Pa=float(max(abs(ref))),
                    unchanged=True,blocks=results)


class Contacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial=candidate()

    def test_exact_touch_and_one_ulp_gap(self):
        for axes in [(0,1),(0,2),(1,2)]:
            for sign in (-1,0,1):
                g,p,dx,t=ridge(64,sign*np.spacing(WIDTH),axes)
                for x,v,truth in [(p,dx,t),(p+dx,-dx,1.-t)]:
                    ft,hit=self.trial.first_contact(g,x,v,np.ones_like(t))
                    np.testing.assert_array_equal(hit,np.full_like(hit,sign<=0))
                    np.testing.assert_allclose(ft,truth if sign<=0 else 1.,atol=8.e-15,rtol=0)

    def test_outlet_precedes_contact(self):
        g,p,dx,t=ridge(50)
        for off in [-1.e-10,1.e-10]:
            stop=t+off
            res,hit=self.trial.first_contact(g,p,dx,stop)
            np.testing.assert_array_equal(hit,np.full_like(hit,off>0))
            np.testing.assert_allclose(res,np.minimum(stop,t),atol=2.e-15,rtol=0)

    def test_coincident_planes_and_reverse(self):
        g,p,dx,t=ridge(1)
        g.h=2.**-10
        p=np.array([[1.875,2.125,2.]])*g.h
        dx=np.array([[.25,-.25,0.]])*g.h
        for x,v in [(p,dx),(p+dx,-dx)]:
            for e,hit in [(np.nextafter(.5,0.),False),(.5,True),(1.,True)]:
                f,touched=self.trial.first_contact(g,x,v,np.array([e]))
                self.assertEqual(touched[0],hit)
                self.assertEqual(f[0],min(.5,e))

    def test_wall_before_tangent_and_zero_duration(self):
        g,p,dx,t=ridge(1)
        p=np.array([[1.5*g.h,1.65*g.h,SHELL+.02*g.h]])
        dx=np.array([[.3,0.,-.1]])*g.h
        f,hit=self.trial.first_contact(g,p,dx,np.ones(1))
        self.assertTrue(hit[0])
        # The earlier planar wall masks the diagonal in the minimum.
        # A resolved sign change uses the tracker's 40 bisections.
        self.assertLessEqual(abs(f[0]-.2),2.**-40)
        self.assertAlmostEqual(exact_contact(g,p[0],dx[0],1.)[0],.2,14)
        self.assertEqual(exact_contact(g,p[0],dx[0],0.),(0.,False))
        p[0,2]=SHELL
        self.assertEqual(exact_contact(g,p[0],dx[0],0.),(0.,True))

    def test_ordinary_bracket_and_chord_limit(self):
        g,p,dx,t=ridge(64,-.01)
        old=first_contact(g,p,dx,np.ones_like(t))
        new=self.trial.first_contact(g,p,dx,np.ones_like(t))
        np.testing.assert_array_equal(new,old)
        with self.assertRaises(ValueError):
            self.trial.first_contact(g,p,dx*2.,np.ones_like(t))


class MappedAcoustics(unittest.TestCase):
    def test_saved_loads(self):
        replay('loads',[64,None])

    def test_saved_moving_surface(self):
        replay('kinematics',[1,7,None])
