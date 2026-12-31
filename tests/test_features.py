import unittest
import numpy as np
from src.keiba_research.build_features import jra_frame,course,means,rates
class TestFeatures(unittest.TestCase):
    def test_frames(self):
        self.assertEqual([jra_frame(18,i) for i in range(1,19)],[1,1,2,2,3,3,4,4,5,5,6,6,7,7,7,8,8,8])
        self.assertEqual([jra_frame(9,i) for i in range(1,10)],[1,2,3,4,5,6,7,8,8])
    def test_course(self):
        self.assertEqual(course("芝","直線",None,"新潟"),course("芝","左",None,"新潟"))
        self.assertEqual(course("ダート","左",None,"東京"),("ダート","左","大","内"))
        self.assertEqual(course("芝","右","外","阪神"),("芝","右","大","外"))
    def test_mid_race_dnf(self):
        self.assertEqual(means([1,np.nan,3]),2)
        self.assertEqual(rates([1,np.nan,3]),[1/3,0,1/3])
if __name__=="__main__":unittest.main()
