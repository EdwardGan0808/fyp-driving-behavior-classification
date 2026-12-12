import json
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data_utils import normalize_rows, split_indices
from features import process_with_features

class ReleaseTests(unittest.TestCase):
    def test_row_scaling_and_constant_input(self):
        x=np.vstack([np.arange(300),np.ones(300)])
        n=normalize_rows(x)
        self.assertTrue(np.isfinite(n).all())
        self.assertEqual(n[0,0],0);self.assertEqual(n[0,-1],1)
        self.assertTrue((n[1]==0).all())
    def test_reject_invalid_features(self):
        for x in [np.zeros((4,2)),np.full((2,300),np.nan),np.empty((0,300))]:
            with self.assertRaises(ValueError):normalize_rows(x)
    def test_three_disjoint_partitions(self):
        y=np.tile([0,1,2],100)
        a,b,c=split_indices(y)
        self.assertEqual([len(a),len(b),len(c)],[180,60,60])
        self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
        self.assertEqual(len(set(a)|set(b)|set(c)),len(y))
    def test_groups_do_not_cross_partitions(self):
        groups=np.repeat(np.arange(30),9);y=np.tile([0,1,2],90)
        a,b,c=split_indices(y,groups)
        ga,gb,gc=map(lambda p:set(groups[p]),[a,b,c])
        self.assertFalse(ga&gb or ga&gc or gb&gc)
    def test_invalid_labels(self):
        with self.assertRaises(ValueError):split_indices(np.zeros(100))
    def test_synthetic_feature_output(self):
        points=[(float(t),float(np.sin(t/10)**2)) for t in range(100)]
        v=process_with_features(points,{'base_value':0.,'downsample_size':300})
        self.assertEqual(v.shape,(300,));self.assertTrue(np.isfinite(v).all())
    def test_recorded_aggregate_consistency(self):
        runs=json.loads((ROOT/'results/aggregate_metrics.json').read_text())['runs']
        self.assertEqual(len(runs),4)
        for r in runs:
            cm=np.array(r['confusion_matrix']);self.assertEqual(int(cm.sum()),r['support'])
            self.assertAlmostEqual(float(cm.trace()/cm.sum()),r['reported_accuracy'],delta=.0001)
            f=[]
            for i in range(3):
                p=cm[i,i]/cm[:,i].sum();rec=cm[i,i]/cm[i].sum();score=2*p*rec/(p+rec)
                recorded=r['classification_report']['class_'+str(i)]
                self.assertEqual(int(cm[i].sum()),recorded['support'])
                self.assertAlmostEqual(score,recorded['f1'],delta=.0001);f.append(score)
            self.assertAlmostEqual(float(np.mean(f)),r['classification_report']['macro_avg']['f1'],delta=.0001)
if __name__=='__main__':unittest.main()
