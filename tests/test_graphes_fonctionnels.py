"""Tests sur données synthétiques : aucune donnée médicale réelle requise."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from graph_utils import (knn_edges, group_edges, norm_adj, avec_boucles,
                         voisinage_spatial_par_pli, encoder_sexe)

class TestGraphesFonctionnels(unittest.TestCase):
    def test_norm_adj_sans_aretes_est_identite(self):
        A = norm_adj(np.zeros((2,0), dtype=int),4).to_dense().numpy()
        np.testing.assert_allclose(A,np.eye(4),atol=1e-7)

    def test_boucles_une_fois_meme_si_deja_presentes(self):
        edges=np.array([[0,1,1,0,2],[1,0,1,0,2]])
        res=avec_boucles(edges,3)
        self.assertEqual(sum(a==b for a,b in res.T),3)
        self.assertEqual(len({(int(a),int(b)) for a,b in res.T}),res.shape[1])
        A=norm_adj(edges,3).to_dense().numpy()
        self.assertTrue(np.isfinite(A).all())
        np.testing.assert_allclose(A,A.T)

    def test_scaler_ajuste_sur_entrainement_et_non_test(self):
        coords=np.array([[0.,0.],[1.,1.],[3.,1.],[2.,2.],[7.,11.],[11.,30.]])
        train=np.array([0,1,2,3])
        edges1=voisinage_spatial_par_pli(coords,train,2)
        # Perturber un patient test ne change PAS la normalisation ni le voisinage TRAIN-TRAIN
        altered=coords.copy(); altered[5]=[10000.,-10000.]
        edges2=voisinage_spatial_par_pli(altered,train,2)
        def train_rel(e): return {(int(a),int(b)) for a,b in e.T if a in train and b in train}
        self.assertEqual(train_rel(edges1),train_rel(edges2))
        np.testing.assert_array_equal(edges1.shape,edges2.shape)

    def test_auc_labels_ninterviennent_pas_dans_construction(self):
        X=np.array([[0,0],[1,0],[2,1],[3,1]],float)
        y1=np.array([0,0,1,1]); y2=1-y1
        e1=knn_edges(X,1)
        e2=knn_edges(X,1)  # construction ne prend même pas y
        np.testing.assert_array_equal(e1,e2)
        self.assertFalse(np.any(e1[0]==e1[1]))

    def test_sexe_manquant_ne_devient_pas_feminin(self):
        male,valid=encoder_sexe(pd.Series(['M','F',None,'',np.nan,'inconnu','masculin','féminin']))
        self.assertEqual(valid.tolist(),[True,True,False,False,False,False,True,True])
        self.assertEqual(male[valid].tolist(),[True,False,True,False])

    def test_group_edges_sans_etiquette_cible(self):
        g=np.array(['A','A','B','B'])
        e=group_edges(g)
        self.assertEqual(e.shape[1],4)
        self.assertTrue(all(g[a]==g[b] for a,b in e.T))

if __name__ == '__main__': unittest.main()
