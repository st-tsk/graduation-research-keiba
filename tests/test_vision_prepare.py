import unittest
import numpy as np
from src.keiba_research.vision_prepare import rank_visible

class TestFrameSelection(unittest.TestCase):
    def test_no_markers_or_bbox(self):
        raw=np.full((11,39,3),np.nan);boxes=np.full((11,4),np.nan)
        self.assertEqual(rank_visible(raw,boxes,(100,100))[0],5)
    def test_visibility_preferred(self):
        raw=np.full((11,39,3),np.nan);boxes=np.full((11,4),np.nan)
        boxes[3]=[10,10,60,70];boxes[6]=[-40,10,60,70]
        self.assertEqual(rank_visible(raw,boxes,(100,100))[0],3)
