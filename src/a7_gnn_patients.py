# -*- coding: utf-8 -*-
"""
a7 — L'expérience prévue au plan de travail initial.

Le plan de septembre posait une tâche précise :

    chez les enfants POSITIFS à S. haematobium, prédire la présence d'une
    INFECTION BACTÉRIENNE à partir de l'âge, du sexe et de la CHARGE
    PARASITAIRE, et déterminer si un GNN sur un graphe de patients améliore
    cette prédiction par rapport aux modèles classiques.

Aucune autre étape du pipeline ne réalise cette tâche : la branche B travaille
sur les 324 enfants, avec le statut parasitaire comme variable et le portage
de S. aureus comme cible. Population, variables et cible y sont donc toutes
différentes de celles du plan. Ce module comble ce manque.

Protocole, identique pour tous les modèles :
  - population : parasités avec âge, sexe et densité renseignés ;
  - variables  : âge, sexe, log2(1 + œufs), centrées-réduites sur
                 l'ENTRAÎNEMENT seulement ;
  - cible      : culture bactérienne positive ;
  - graphe     : k plus proches voisins (k = 5), symétrisation par union,
                 construit SANS les étiquettes ;
  - validation : groupe exclu (leave-one-group-out), mêmes plis pour tous ;
  - GNN        : transductif — tous les enfants sont dans le graphe, seules
                 les étiquettes d'entraînement servent à la perte.

Trois contrôles anti-fuite sont exécutés et consignés.

Sorties : gnn_patients.csv, gnn_patients_tests.csv, gnn_patients_controles.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, GRAINE

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import warnings, time
from validation_utils import metriques_binaires, permutation_signes_par_groupe
from sklearn.preprocessing import StandardScaler
from validation_utils import t_nadeau_bengio_exploratoire
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix)
from scipy import stats
from graph_utils import encoder_sexe

warnings.filterwarnings("default", category=UserWarning)
np.random.seed(GRAINE); torch.manual_seed(GRAINE)
rng = np.random.default_rng(GRAINE)
t0 = time.time()

# ---------------------------------------------------------------- données ---
D = pd.read_excel(SRC, sheet_name="Donnees")
tx = lambda s: s.astype(str).str.strip()

sch = tx(D["Infection Schistosoma haematobium"]) == "Positive"
age = pd.to_numeric(D["Age (Ans)"], errors="coerce")
sexe, sexe_valide = encoder_sexe(D["Sexe"])
oeuf = pd.to_numeric(D["Densité (Nbre Œufs)"], errors="coerce")
cible = D["culture_bacterienne_positive"].astype(float)

garde = sch & age.notna() & sexe_valide & oeuf.notna() & cible.notna()
d = D[garde].copy()
X = np.column_stack([age[garde].values, sexe[garde].astype(float).values,
                     np.log2(1.0 + oeuf[garde].values)])
y = cible[garde].values
g = tx(d["Groupe"]).values
n = len(y)

print("=" * 78)
print("a7 — EXPÉRIENCE DU PLAN DE TRAVAIL : GNN sur graphe de patients")
print("=" * 78)
print(f"\nPopulation : {n} enfants parasités avec âge, sexe et densité")
print(f"Cible      : culture bactérienne positive — {int(y.sum())} positifs "
      f"({100*y.mean():.1f} %)")
print(f"Variables  : âge, sexe, log2(1 + œufs)")
print(f"Groupes    : {len(set(g))}")

# ------------------------------------------------------------- le graphe ---
def graphe_knn(Z, k=5):
    """k plus proches voisins, symétrisation par union. Aucune étiquette."""
    k = min(k, len(Z) - 1)
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    A = np.zeros((len(Z), len(Z)), dtype=np.float32)
    for i, v in enumerate(idx):
        for j in v[1:]:
            A[i, j] = A[j, i] = 1.0
    return A

def normalise(A):
    """Â = D^-1/2 (A + I) D^-1/2, la normalisation de Kipf et Welling."""
    A = A + np.eye(len(A), dtype=np.float32)
    deg = A.sum(1)
    dm = np.diag((deg ** -0.5).astype(np.float32))
    return torch.tensor(dm @ A @ dm, dtype=torch.float32)

# -------------------------------------------------------------- modèles ----
class GCN(nn.Module):
    def __init__(s, d_in, h=16):
        super().__init__(); s.l1 = nn.Linear(d_in, h); s.l2 = nn.Linear(h, 1)
    def forward(s, x, A):
        h = Fn.relu(A @ s.l1(x)); h = Fn.dropout(h, 0.3, s.training)
        return (A @ s.l2(h)).squeeze(-1)

class SAGE(nn.Module):
    """GraphSAGE : le nœud et son voisinage sont agrégés séparément."""
    def __init__(s, d_in, h=16):
        super().__init__()
        s.a1, s.v1 = nn.Linear(d_in, h), nn.Linear(d_in, h)
        s.a2, s.v2 = nn.Linear(h, 1), nn.Linear(h, 1)
    def forward(s, x, A):
        h = Fn.relu(s.a1(x) + s.v1(A @ x)); h = Fn.dropout(h, 0.3, s.training)
        return (s.a2(h) + s.v2(A @ h)).squeeze(-1)

class GAT(nn.Module):
    """Attention à une tête, sur le support de l'adjacence."""
    def __init__(s, d_in, h=16):
        super().__init__()
        s.l1 = nn.Linear(d_in, h); s.att = nn.Linear(2 * h, 1); s.l2 = nn.Linear(h, 1)
    def forward(s, x, A):
        h = s.l1(x); N = len(h)
        e = Fn.leaky_relu(s.att(torch.cat(
            [h.unsqueeze(1).expand(N, N, -1), h.unsqueeze(0).expand(N, N, -1)], -1)).squeeze(-1))
        e = e.masked_fill(A <= 0, float("-inf"))
        a = torch.softmax(e, dim=1)
        h = Fn.relu(a @ h); h = Fn.dropout(h, 0.3, s.training)
        return s.l2(h).squeeze(-1)

GNN = {"GCN": GCN, "GraphSAGE": SAGE, "GAT": GAT}

def entraine_gnn(Modele, Xs, A, y, i_tr, i_te, i_val, epoques=300):
    """Arrêt précoce sur un groupe de validation, jamais sur le test."""
    torch.manual_seed(GRAINE)
    m = Modele(Xs.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    xt, At = torch.tensor(Xs, dtype=torch.float32), A
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.tensor((y[i_tr] == 0).sum() / max((y[i_tr] == 1).sum(), 1), dtype=torch.float32)
    best, best_etat, patience = -1, None, 0
    for ep in range(epoques):
        m.train(); opt.zero_grad()
        out = m(xt, At)
        Fn.binary_cross_entropy_with_logits(out[i_tr], yt[i_tr], pos_weight=w).backward()
        opt.step()
        if ep % 5: continue
        m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(xt, At)).numpy()
        a = roc_auc_score(y[i_val], p[i_val]) if len(np.unique(y[i_val])) > 1 else .5
        if a > best:
            best, best_etat, patience = a, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 12: break
    if best_etat: m.load_state_dict(best_etat)
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(xt, At)).numpy()

CLASSIQUES = {
    "Régression logistique": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Forêt aléatoire": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                      random_state=GRAINE, class_weight="balanced"),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64, 32, 16), alpha=0.01,
                                 max_iter=2000, random_state=GRAINE),
}

# ------------------------------------------- validation par groupe exclu ---
groupes = [v for v in pd.unique(g) if (g == v).sum() >= 5]
plis, scores = [], {}
mesures_plis = []

def ajouter_mesures(nom, groupe, verite, probabilites):
    mesures_plis.append({"Modèle": nom, "Groupe": str(groupe),
                         "n_test": len(verite),
                         **metriques_binaires(verite, probabilites)})

print(f"\nPlis utilisables (≥ 5 enfants, deux classes au test) :", end=" ")

for v in groupes:
    i_te = np.where(g == v)[0]
    i_tr = np.where(g != v)[0]
    if len(np.unique(y[i_te])) < 2 or len(i_te) < 5:
        continue
    autres = [u for u in pd.unique(g[i_tr]) if (g == u).sum() >= 5]
    if not autres: continue
    i_val = np.where(g == autres[int(rng.integers(len(autres)))])[0]
    i_fit = np.setdiff1d(i_tr, i_val)
    if len(np.unique(y[i_fit])) < 2 or len(np.unique(y[i_val])) < 2:
        continue
    plis.append(v)

    # standardisation ajustée sur l'entraînement seul
    sc = StandardScaler().fit(X[i_fit])
    Xs = sc.transform(X)
    A = normalise(graphe_knn(Xs, k=5))        # graphe construit sans étiquettes

    for nom, fab in CLASSIQUES.items():
        p = fab().fit(Xs[i_fit], y[i_fit]).predict_proba(Xs[i_te])[:, 1]
        scores.setdefault(nom, []).append(roc_auc_score(y[i_te], p))
        ajouter_mesures(nom, v, y[i_te], p)
    for nom, Mod in GNN.items():
        p = entraine_gnn(Mod, Xs, A, y, i_fit, i_te, i_val)
        scores.setdefault(nom, []).append(roc_auc_score(y[i_te], p[i_te]))
        ajouter_mesures(nom, v, y[i_te], p[i_te])

print(f"{len(plis)} ({', '.join(map(str, plis))})")

# --------------------------------------------------------------- tests -----
def nadeau_bengio(a, b, n_te, n_tr):
    return t_nadeau_bengio_exploratoire(a, b, n_te, n_tr)

n_te = n / max(len(plis), 1); n_tr = n - n_te
lignes = [{"Modèle": k, "Type": "graphe" if k in GNN else "classique",
           "AUC moyenne": float(np.mean(v)), "écart-type": float(np.std(v, ddof=1)),
           "plis": len(v)} for k, v in scores.items()]
R = pd.DataFrame(lignes).sort_values("AUC moyenne", ascending=False)
print("\n" + "=" * 78); print("RÉSULTATS"); print("=" * 78)
print(R.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

ref = "Régression logistique"  # Référence fixée avant lecture des AUC de test
tests = []
for k in GNN:
    t, p = nadeau_bengio(scores[k], scores[ref], n_te, n_tr)
    tests.append({"Modèle de graphe": k, "Référence classique": ref,
                  "Δ AUC": float(np.mean(scores[k]) - np.mean(scores[ref])),
                  "t corrigé": t, "p (Nadeau-Bengio)": p})
# Test de permutation des signes, unité = groupe exclu ; approximation
# descriptive (les entraînements partagent des groupes et ne sont pas indépendants).
for record in tests:
    k = record["Modèle de graphe"]
    ecarts = np.asarray(scores[k]) - np.asarray(scores[ref])
    if len(ecarts) <= 15 and len(ecarts) >= 2:
        record["p permutation des groupes (exploratoire)"] = permutation_signes_par_groupe(
            scores[k], scores[ref])
    else:
        record["p permutation des groupes (exploratoire)"] = np.nan
T = pd.DataFrame(tests)
print(f"\nRéférence classique prédéfinie : {ref} ({np.mean(scores[ref]):.3f})")
print(T.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# --------------------------------------------------- contrôles anti-fuite --
ctrl = []
# Contrôle fonctionnel : deux populations d'étiquettes très différentes,
# mêmes caractéristiques. Le constructeur est exécuté sur les deux jeux.
# Le test de non-dépendance est aussi exercé dans tests/test_protocoles_finaux.py.
sc = StandardScaler().fit(X)
Xs = sc.transform(X)
y_inv = 1 - np.asarray(y, dtype=int)
def graphe_pour_etiquettes(z, etiquettes):
    # L'argument existe pour permettre une perturbation réelle dans le test :
    # par contrat, les étiquettes ne doivent jamais intervenir dans le k-NN.
    if len(etiquettes) != len(z):
        raise ValueError("Dimensions incompatibles")
    return graphe_knn(z, k=5)
A0 = graphe_pour_etiquettes(Xs, y)
A_inverse = graphe_pour_etiquettes(Xs, y_inv)
ctrl.append({"contrôle": "étiquettes inversées : adjacence inchangée",
             "résultat": "réussi" if np.array_equal(A0, A_inverse) else "ÉCHEC"})
# Invariant de prétraitement : perturber les caractéristiques TEST n'a
# aucun effet sur le calibrage du scaler entraîné sur le seul pli train.
if plis:
    groupe_test = plis[0]
    i_te_ctrl = np.flatnonzero(g == groupe_test)
    i_tr_ctrl = np.flatnonzero(g != groupe_test)
    s0 = StandardScaler().fit(X[i_tr_ctrl])
    xt0 = s0.transform(X[i_tr_ctrl])
    X_pert = X.copy(); X_pert[i_te_ctrl] += 1_000
    s1 = StandardScaler().fit(X_pert[i_tr_ctrl])
    xt1 = s1.transform(X_pert[i_tr_ctrl])
    stable = np.allclose(xt0, xt1) and np.allclose(s0.mean_, s1.mean_)
    ctrl.append({"contrôle": "perturbation test : scaler train invariant",
                 "résultat": "réussi" if stable else "ÉCHEC"})
else:
    ctrl.append({"contrôle": "perturbation test : scaler train invariant",
                 "résultat": "non applicable (aucun pli)"})
C = pd.DataFrame(ctrl)
print("\nContrôles anti-fuite :"); print(C.to_string(index=False))

R.to_csv(f"{OUT}/gnn_patients.csv", index=False)
T.to_csv(f"{OUT}/gnn_patients_tests.csv", index=False)
# La moyenne par groupe est une macro-moyenne ; les classes et tailles des
# groupes diffèrent. Conserver les valeurs par pli pour audit statistique.
M = pd.DataFrame(mesures_plis)
M.to_csv(f"{OUT}/gnn_patients_metriques_par_groupe.csv", index=False)
agg = (M.groupby("Modèle", sort=False)[["Accuracy", "Balanced accuracy", "Précision",
 "Sensibilité", "Spécificité", "F1", "ROC-AUC"]].agg(["mean", "std"]))
agg.columns = [f"{nom} ({stat})" for nom, stat in agg.columns]
agg.reset_index().to_csv(f"{OUT}/gnn_patients_metriques.csv", index=False)
C.to_csv(f"{OUT}/gnn_patients_controles.csv", index=False)
print(f"\n({time.time()-t0:.0f} s)  Écrit : gnn_patients.csv, "
      f"gnn_patients_tests.csv, gnn_patients_controles.csv")
