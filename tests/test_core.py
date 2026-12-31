import unittest
import numpy as np
from src.keiba_research.core import (features,rank_target,normalize_by_race,
    fuse,fit_alpha,rank_labels,metrics,ResidualRidge,cosine_rows,FractionalLogit)
from src.keiba_research.vlm import combine

class TestCore(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(features()),30)
        self.assertNotIn("horse_id",features())
    def test_rank(self):
        np.testing.assert_allclose(rank_target([1,2,18],[18]*3),[1,16/17,0])
        with self.assertRaises(ValueError): rank_target([2],[1])
    def test_fusion(self):
        races=["r"]*4
        a=normalize_by_race([[4,3,2],[3,2,2],[2,4,2],[1,1,4]],races)
        q=normalize_by_race([2,4.5,2.5,1],races)
        c=fuse(a,q,[.1,.4,.7])
        np.testing.assert_allclose(c.sum(axis=0),[1,1,1])
        np.testing.assert_allclose(fuse(a,q,[1]*3),a)
        with self.assertRaises(ValueError): normalize_by_race([0,0],["r","r"])
        with self.assertRaises(ValueError): normalize_by_race([0,np.nan],["r","r"])
    def test_coefficients(self):
        a=np.array([[1,0,0],[0,1,0],[0,0,1]])
        q=np.ones(3)/3
        y=rank_labels([1,2,3])
        np.testing.assert_allclose(fit_alpha(a,q,y,"brier"),[1,1,1])
        np.testing.assert_allclose(fit_alpha(a,q,y,"logloss"),[1,1,1])
        self.assertEqual(metrics(a,y,["r"]*3)["max_column_sum_error"],0)
    def test_coherence_diagnostic(self):
        p=np.array([[.8,.8,.8],[.1,.1,.1],[.1,.1,.1]])
        self.assertEqual(metrics(p,rank_labels([1,2,3]),["r"]*3)["horses_row_sum_over_1"],1)
    def test_residual_and_fractional(self):
        x=np.array([[1.,0],[0,1],[1,1]])
        y=np.array([[0.,1],[1,0],[1,1]])
        m=ResidualRidge().fit(x,y,.01)
        self.assertGreater(cosine_rows(m.transform(x),y).mean(),cosine_rows(x,y).mean())
        reg=FractionalLogit().fit(np.array([[-1.],[0.],[1.]]),[.1,.5,.9],.01)
        pred=reg.predict(np.array([[-1.],[0.],[1.]]))
        self.assertTrue(np.all(np.diff(pred)>0))
    def test_vlm(self):
        obs={"region":"首","fact":"上下動","interpretation":"規則性","relation":"支持","uncertainty":"短い"}
        b={"view":"behavior","observations":[obs],"judgment":"落ち着いている"}
        a={"view":"appearance","observations":[dict(obs,source="skeleton")],"judgment":"判断困難"}
        self.assertEqual(combine(b,a),"様子は「落ち着いている」、見た目は「判断困難」。")
        with self.assertRaises(ValueError): combine(a,b)

if __name__=="__main__": unittest.main()
