# -*- coding: utf-8 -*-
"""Tests numériques de l'encodage hors groupe et de l'analyse ajustée."""
from pathlib import Path
import unittest
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from b1_banc_homophilie import prevalence_groupe_hors_pli, classiques
from e4_pr_ajuste_groupes import preparer, estimation_ajustee

class TestCorrectifs(unittest.TestCase):
    def test_auc_encoding_exclut_son_groupe(self):
        y=np.array([1,1,0,0,1,1,0,1,0])
        g=np.array(['A']*3+['B']*3+['C']*3)
        tr=np.arange(6); te=np.arange(6,9)
        a,b=prevalence_groupe_hors_pli(y,g,tr,te)
        self.assertTrue(np.allclose(a[:3], y[3:6].mean()))
        self.assertTrue(np.allclose(a[3:], y[:3].mean()))
        self.assertTrue(np.allclose(b, y[:6].mean()))
        # Changer les étiquettes du groupe A ne change jamais son encodage.
        y2=y.copy(); y2[:3]=1-y2[:3]
        a2,b2=prevalence_groupe_hors_pli(y2,g,tr,te)
        np.testing.assert_array_equal(a[:3],a2[:3])
        # Changer toutes les étiquettes TEST ne doit rien changer.
        y3=y.copy();y3[te]=1-y3[te]
        a3,b3=prevalence_groupe_hors_pli(y3,g,tr,te)
        np.testing.assert_array_equal(a,a3);np.testing.assert_array_equal(b,b3)

    def test_reference_logistique_avec_groupes_exclus(self):
        r=np.random.default_rng(20)
        X=r.normal(size=(60,3)); y=np.array([0,1]*30)
        g=np.repeat(np.array(['A','B','C','D','E','F']),10)
        tr=np.arange(50);te=np.arange(50,60)
        out=classiques(X,y,g,tr,te)
        self.assertEqual(set(out),{'Régression logistique','Forêt aléatoire',
                                   'Régression + prévalence du groupe'})
        self.assertTrue(all(len(v)==len(te) and np.all(np.isfinite(v)) for v in out.values()))

    def test_preparer_ne_garde_que_cas_complets(self):
        d=pd.DataFrame({'Sexe':['F','M',None,'F'],
                        'Infection Schistosoma haematobium':['Positive','Négative','Positive','Positive'],
                        'Age (Ans)':[9,10,11,None], 'Groupe':['A','B','A','B'],
                        'culture_bacterienne_positive':[1,0,1,1]})
        t=preparer(d)
        self.assertEqual(len(t),2)
        self.assertEqual(t.schisto.tolist(),[1,0])

    def test_poisson_clusters_synthetiques(self):
        r=np.random.default_rng(10);n=200
        grp=np.repeat([f'G{i}' for i in range(10)],20)
        a=r.normal(size=n);sex=r.choice(['M','F'],size=n)
        sch=r.integers(0,2,size=n)
        rate=np.exp(-1+0.18*sch+0.08*a+0.1*(sex=='M'))
        y=r.binomial(1,np.clip(rate,0,0.95))
        d=pd.DataFrame({'Sexe':sex,'Infection Schistosoma haematobium':
                    np.where(sch==1,'Positive','Négative'), 'Age (Ans)':a+10,
                    'Groupe':grp,'culture_bacterienne_positive':y})
        t=estimation_ajustee(d)
        self.assertEqual(len(t),3)
        self.assertEqual(int(t.iloc[0]['groupes']),10)
        self.assertTrue(np.all(np.isfinite(t['PR ajusté'])))

if __name__=='__main__':unittest.main()
