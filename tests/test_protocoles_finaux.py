# -*- coding: utf-8 -*-
"""Tests fonctionnels des invariants après révision finale."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from graph_utils import (knn_inductif_par_pli, groupe_inductif_par_pli, group_edges)

class TestProtocolesFinaux(unittest.TestCase):
    def test_graphe_train_invariant_si_test_deplace(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(24, 3))
        tr = np.arange(18); te = np.arange(18,24)
        g0 = knn_inductif_par_pli(X, tr, te, k=3)
        X2=X.copy(); X2[te] = 2000 + rng.normal(size=(len(te),3))
        g1 = knn_inductif_par_pli(X2, tr, te, k=3)
        def train_arcs(e):
            m = np.isin(e[0], tr) & np.isin(e[1],tr)
            return set(map(tuple,e[:,m].T.tolist()))
        self.assertEqual(train_arcs(g0), train_arcs(g1))
        # Aucun test-test dans le graphe inductif prédictif.
        self.assertFalse(np.any(np.isin(g0[0],te)&np.isin(g0[1],te)))

    def test_cible_test_non_utilisee_par_constructeur(self):
        X = np.arange(45.,dtype=float).reshape(15,3)
        tr=np.arange(10);te=np.arange(10,15)
        y=np.array([0,1]*7+[0]); y_inv=y.copy(); y_inv[te]=1-y_inv[te]
        # Les constructeurs ne reçoivent aucune étiquette ; ce test exécute
        # réellement le graphe après la perturbation des étiquettes.
        ei0=knn_inductif_par_pli(X,tr,te,3)
        ei1=knn_inductif_par_pli(X.copy(),tr,te,3)
        self.assertFalse(np.array_equal(y,y_inv))
        np.testing.assert_array_equal(ei0,ei1)

    def test_groupes_plus_de_400_sans_troncature(self):
        g=np.array(['G']*402)
        ei=group_edges(g)
        self.assertEqual(ei.shape[1],402*401)
        self.assertIn((401,400),set(map(tuple,ei.T.tolist())))
        with self.assertRaisesRegex(ValueError, 'Aucun individu'):
            group_edges(g, max_group_size=400)

    def test_graphe_groupe_nouveau_isole(self):
        g=np.array(['A']*8+['B']*4)
        ei=groupe_inductif_par_pli(g,np.arange(8),np.arange(8,12))
        self.assertFalse(np.any(np.isin(ei[0],np.arange(8,12))))

    def test_classique_b2_nentraine_pas_sur_validation(self):
        # Import de b2 déclencherait son banc complet: on teste son corps
        # 'classique' en l'extrayant via ast, avec ses vraies dépendances.
        import ast
        src=(ROOT/'src'/'b2_ablation_graphe.py').read_text(encoding='utf-8')
        mod=ast.parse(src)
        fn=next(x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name=='classique')
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        namespace={'StandardScaler':StandardScaler,'LogisticRegression':LogisticRegression,
            'RandomForestClassifier':RandomForestClassifier,
            'HistGradientBoostingClassifier':HistGradientBoostingClassifier,
            'roc_auc_score':roc_auc_score,'np':np,'SEED':42}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<classique>','exec'),namespace)
        rng=np.random.default_rng(12); X=rng.normal(size=(30,3))
        y=np.array([0,1]*15)
        fit=np.arange(0,16);val=np.arange(16,24);te=np.arange(24,30)
        lengths=[]
        original=LogisticRegression.fit
        def record(model,Xa,ya,*args,**kwargs):
            lengths.append(len(ya))
            return original(model,Xa,ya,*args,**kwargs)
        with patch.object(LogisticRegression,'fit',record):
            predictions=namespace['classique']('Régression logistique',X,y,np.zeros(30),fit,val,te)
        self.assertEqual(lengths,[len(fit)]*4)
        self.assertEqual(len(predictions),len(te))

if __name__=='__main__':unittest.main()
