"""Utilitaires d'évaluation indépendants des données médicales.

Seuil de décision fixé a priori à 0,5 ; métriques calculées par groupe.
Les comparaisons par permutation des signes restent exploratoires : des
entraînements de plis voisins ne sont pas indépendants.
"""
import itertools
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, roc_auc_score)


def metriques_binaires(y_true, probabilites, seuil=0.5):
    y = np.asarray(y_true, dtype=int)
    proba = np.asarray(probabilites, dtype=float)
    if y.ndim != 1 or proba.shape != y.shape:
        raise ValueError('y_true et probabilites doivent avoir même dimension (1D)')
    if not len(y) or np.any((proba < 0) | (proba > 1)):
        raise ValueError('Aucune observation ou probabilité hors [0, 1]')
    yp = (proba >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {'Accuracy': accuracy_score(y, yp),
            'Balanced accuracy': balanced_accuracy_score(y, yp),
            'Précision': precision_score(y, yp, zero_division=0),
            'Sensibilité': recall_score(y, yp, zero_division=0),
            'Spécificité': tn / (tn + fp) if tn + fp else np.nan,
            'F1': f1_score(y, yp, zero_division=0),
            'ROC-AUC': roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan}


def permutation_signes_par_groupe(scores_modele, scores_reference):
    a, b = np.asarray(scores_modele, float), np.asarray(scores_reference, float)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2 or len(a) > 15:
        raise ValueError('Il faut 2 à 15 groupes appariés et des scores de même dimension')
    d = a - b
    obs = abs(float(d.mean()))
    signes = itertools.product((-1, 1), repeat=len(d))
    rep = sum(abs(float(np.mean(d * np.asarray(s)))) >= obs - 1e-12 for s in signes)
    return rep / (2 ** len(d))


def t_nadeau_bengio_exploratoire(scores_modele, scores_reference, n_test, n_train):
    """Correction approximative de plis dépendants ; p exploratoire seulement.

    Ne remplace pas un test sur cohortes indépendantes ni une inférence
    confirmatoire lorsque les groupes ont des tailles hétérogènes.
    """
    from scipy import stats
    a=np.asarray(scores_modele,dtype=float)
    b=np.asarray(scores_reference,dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError('Scores appariés unidimensionnels requis')
    d=a-b;k=len(d)
    if k<2 or not np.isfinite(d).all() or d.std(ddof=1)==0 or n_train<=0:
        return np.nan,np.nan
    t=d.mean()/np.sqrt(d.var(ddof=1)*(1/k+n_test/n_train))
    return float(t),float(2*(1-stats.t.cdf(abs(t),k-1)))
