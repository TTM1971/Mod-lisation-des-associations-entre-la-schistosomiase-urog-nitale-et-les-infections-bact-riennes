"""Tests numériques du protocole b2 sans lancer les expériences longues."""
import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from graph_utils import norm_adj, avec_boucles, knn_inductif_par_pli


def charger_fonctions():
    arbre = ast.parse((ROOT / 'src' / 'b2_ablation_graphe.py').read_text(encoding='utf-8'))
    fonctions = [n for n in arbre.body if (isinstance(n, ast.ClassDef) and n.name == 'GNN') or
                 (isinstance(n, ast.FunctionDef) and n.name == 'entraine')]
    scope = {'np': np, 'torch': torch, 'Fn': Fn, 'StandardScaler': StandardScaler,
             'norm_adj': norm_adj, 'avec_boucles': avec_boucles,
             'roc_auc_score': roc_auc_score, 'MAX_EPOCHS': 6, 'PATIENCE': 5}
    exec(compile(ast.Module(body=fonctions, type_ignores=[]), 'b2_fonctions', 'exec'), scope)
    return scope


class TestB2Entrainement(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.X = rng.normal(size=(26, 3)).astype(float)
        self.y = np.tile([0, 1], 13)
        self.fit = np.arange(0, 14)
        self.val = np.arange(14, 20)
        self.te = np.arange(20, 26)
        self.tr = np.arange(20)
        self.ei = knn_inductif_par_pli(self.X, self.fit, np.arange(14, 26), 3)

    def test_modeles_apprennent_et_predisent(self):
        scope = charger_fonctions()
        torch.set_num_threads(1)
        for kind in ('GCN', 'GraphSAGE', 'GAT'):
            with self.subTest(modele=kind):
                auc, pred = scope['entraine'](kind, self.ei, self.X, self.y,
                    self.fit, self.val, self.tr, self.te, (8, 0.01))
                self.assertTrue(np.isfinite(auc))
                self.assertEqual(pred.shape, (len(self.te),))
                self.assertTrue(np.all((pred >= 0) & (pred <= 1)))

    def test_standardisation_ignore_validation_et_test(self):
        scope = charger_fonctions()
        calls = []
        original = StandardScaler.fit
        def spy(estimator, values, *a, **kw):
            calls.append(np.asarray(values).copy())
            return original(estimator, values, *a, **kw)
        with patch.object(StandardScaler, 'fit', spy):
            scope['entraine']('GCN', self.ei, self.X, self.y,
                self.fit, self.val, self.tr, self.te, (8, 0.01))
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(calls[0], self.X[self.fit])

    def test_invariants_partitions(self):
        scope = charger_fonctions()
        with self.assertRaisesRegex(ValueError, 'i_fit doit être disjoint'):
            scope['entraine']('GCN', self.ei, self.X, self.y,
                self.fit, self.fit[:2], self.tr, self.te, (8, 0.01))

if __name__ == '__main__':
    unittest.main()
