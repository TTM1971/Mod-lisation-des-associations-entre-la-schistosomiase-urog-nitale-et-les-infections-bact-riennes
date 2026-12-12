import unittest, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from validation_utils import metriques_binaires, permutation_signes_par_groupe

class TestEvaluation(unittest.TestCase):
    def test_metric_perfect(self):
        d = metriques_binaires([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertTrue(all(abs(float(v)-1) < 1e-12 for v in d.values()))

    def test_metric_imbalanced(self):
        d=metriques_binaires([0,0,0,1],[0.1,0.1,0.1,0.1])
        self.assertAlmostEqual(d['Accuracy'],0.75)
        self.assertAlmostEqual(d['Balanced accuracy'],0.5)
        self.assertAlmostEqual(d['Sensibilité'],0)
        self.assertAlmostEqual(d['Spécificité'],1)

    def test_nan_auc_single_class(self):
        self.assertTrue(np.isnan(metriques_binaires([1,1],[0.7,0.8])['ROC-AUC']))

    def test_signflip(self):
        self.assertAlmostEqual(permutation_signes_par_groupe([.7,.8],[.5,.6]),.5)
        with self.assertRaises(ValueError): permutation_signes_par_groupe([.7],[.5])

if __name__ == '__main__': unittest.main()
