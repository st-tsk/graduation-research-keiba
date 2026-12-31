import unittest
import numpy as np
from marker_v3 import select_points, quality, LEGS, IDS
from fixed35_core import run
from pathlib import Path
class Tests(unittest.TestCase):
    def test_left_priority(self):
        m=np.ones((240,39),bool);m[0:10,24]=False
        self.assertEqual(select_points(m,[24,25,26],30)['status'],'left')
    def test_whole_feature_fallback(self):
        m=np.ones((240,39),bool);m[:,25]=False
        r=select_points(m,[24,25,26],30)
        self.assertEqual(r['status'],'right_fallback');self.assertEqual(r['points'],[27,28,29])
    def test_no_mixing(self):
        m=np.ones((240,39),bool);m[:,25]=False;m[:,29]=False
        self.assertEqual(select_points(m,[24,25,26],30)['status'],'unavailable')
    def test_bilateral_no_substitution(self):
        m=np.ones((240,39),bool)
        self.assertEqual(select_points(m,[26,29],30,True)['status'],'bilateral_no_substitution')
    def test_template_missing(self):
        ref=np.load(Path(__file__).with_name('reference_pose.npz'))
        x=np.repeat(ref['xy'][None],60,axis=0);x[:,26]=np.nan
        box=np.tile([0,0,float(ref['width']),400],(60,1))
        q,obs,_=run(x,box,30,45,6,(ref['xy'],float(ref['width'])))
        self.assertTrue(np.isfinite(q[:,IDS]).all());self.assertFalse(obs[:,26].any())
if __name__=='__main__':unittest.main()
