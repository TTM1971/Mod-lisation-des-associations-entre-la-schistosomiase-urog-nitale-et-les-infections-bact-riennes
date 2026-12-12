"""
Le cas FAVORABLE aux graphes : la rareté des étiquettes.

La littérature (Luan et al. 2023 ; étude diagnostique 2025) indique que le gain
d'un GCN est maximal quand peu de nœuds sont étiquetés : le graphe propage
l'information depuis les rares étiquettes connues. À supervision complète,
l'avantage disparaît.

Nos essais précédents étaient tous à supervision complète — donc dans le régime
le plus défavorable. On reprend ici les six jeux en masquant une part croissante
des étiquettes d'entraînement.

Protocole identique : validation par groupe laissé de côté, régime inductif,
mêmes étiquettes visibles pour les modèles de graphe et pour les classiques.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, torch, torch.nn.functional as Fn, warnings, time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import b0_jeux as jeux
from b1_banc_homophilie import knn_edges, group_edges, norm_adj, GNN

warnings.simplefilter("ignore")
SEED, EPOCHS, MAX_FOLDS = 42, 120, 5
PARTS = [0.05, 0.10, 0.30, 1.00]          # part des étiquettes d'entraînement visibles
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)


def gnn_masque(kind, ei, X, y, i_tr_vus, i_tr_tous, i_te):
    """i_tr_vus : nœuds d'entraînement dont l'étiquette est visible.
    i_tr_tous : tous les nœuds d'entraînement — présents dans le graphe, étiquettes masquées."""
    n = len(y)
    sc = StandardScaler().fit(X[i_tr_tous]); xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    m = np.zeros(n, bool); m[i_tr_tous] = True
    ei_tr = ei[:, m[ei[0]] & m[ei[1]]]
    A_tr, A_all = norm_adj(ei_tr, n), norm_adj(ei, n)
    mod = GNN(kind, X.shape[1]); opt = torch.optim.Adam(mod.parameters(), lr=0.01, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.long); tr = torch.tensor(i_tr_vus, dtype=torch.long)
    w = torch.tensor([1.0, max((y[i_tr_vus] == 0).sum(), 1) / max((y[i_tr_vus] == 1).sum(), 1)],
                     dtype=torch.float32)
    mod.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        Fn.cross_entropy(mod(xt, A_tr, ei_tr)[tr], yt[tr], weight=w).backward(); opt.step()
    mod.eval()
    with torch.no_grad():
        return torch.softmax(mod(xt, A_all, ei), 1)[:, 1].numpy()[i_te]


def classiques_masque(X, y, g, i_tr_vus, i_te):
    sc = StandardScaler().fit(X[i_tr_vus]); A, B = sc.transform(X[i_tr_vus]), sc.transform(X[i_te])
    out = {}
    out["Régression logistique"] = LogisticRegression(max_iter=3000, class_weight="balanced"
                                    ).fit(A, y[i_tr_vus]).predict_proba(B)[:, 1]
    out["Forêt aléatoire"] = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                              random_state=SEED, class_weight="balanced", n_jobs=-1
                              ).fit(A, y[i_tr_vus]).predict_proba(B)[:, 1]
    prev = {v: y[i_tr_vus][g[i_tr_vus] == v].mean() for v in np.unique(g[i_tr_vus])}
    base = y[i_tr_vus].mean()
    pa = np.array([prev.get(v, base) for v in g[i_tr_vus]])[:, None]
    pb = np.array([prev.get(v, base) for v in g[i_te]])[:, None]
    out["Régression + prévalence du groupe"] = LogisticRegression(max_iter=3000, class_weight="balanced"
        ).fit(np.hstack([A, pa]), y[i_tr_vus]).predict_proba(np.hstack([B, pb]))[:, 1]
    return out


lignes = []
for f in jeux.TOUS:
    j = f()
    if j is None: continue
    X, y, g = j.X, j.y, j.g
    ei = (knn_edges(StandardScaler().fit_transform(j.coords), 10) if j.coords is not None
          else group_edges(g))
    folds = list(pd.unique(g))
    if len(folds) > MAX_FOLDS: folds = list(rng.choice(folds, MAX_FOLDS, replace=False))
    print(f"\n{'='*80}\n{j.nom}  —  n = {len(y)}, graphe : "
          f"{'spatial' if j.coords is not None else 'même groupe'}\n{'='*80}", flush=True)
    for part in PARTS:
        t0 = time.time(); res = {}
        for v in folds:
            i_te, i_tr = np.where(g == v)[0], np.where(g != v)[0]
            if len(np.unique(y[i_te])) < 2 or len(i_te) < 8: continue
            k = max(int(round(part * len(i_tr))), 20)
            i_vus = rng.choice(i_tr, min(k, len(i_tr)), replace=False)
            if len(np.unique(y[i_vus])) < 2: continue
            for nom, p in classiques_masque(X, y, g, i_vus, i_te).items():
                res.setdefault(nom, []).append(roc_auc_score(y[i_te], p))
            for kind in ["GCN", "GraphSAGE", "GAT"]:
                p = gnn_masque(kind, ei, X, y, i_vus, i_tr, i_te)
                res.setdefault(kind, []).append(roc_auc_score(y[i_te], p))
        if not res: continue
        moy = {k: float(np.mean(v)) for k, v in res.items()}
        cl = {k: v for k, v in moy.items() if k not in ("GCN", "GraphSAGE", "GAT")}
        gr = {k: v for k, v in moy.items() if k in ("GCN", "GraphSAGE", "GAT")}
        bc, bg = max(cl, key=cl.get), max(gr, key=gr.get)
        print(f"  {int(100*part):3d} % des étiquettes vues "
              f"(~{int(part*len(y)*0.8)} nœuds) : "
              f"classique {bc} {cl[bc]:.3f}  |  graphe {bg} {gr[bg]:.3f}  |  "
              f"Δ = {gr[bg]-cl[bc]:+.3f}   ({time.time()-t0:.0f} s)", flush=True)
        for k, v in moy.items():
            lignes.append({"Jeu": j.nom, "part_etiquettes": part, "Modèle": k,
                           "Type": "graphe" if k in gr else "classique", "AUC": v,
                           "plis": len(res[k])})

T = pd.DataFrame(lignes)
T.to_csv(_os.path.join(OUT, "raretee_etiquettes.csv"), index=False)
print("\n" + "=" * 80 + "\nÉCART GRAPHE − CLASSIQUE, PAR NIVEAU DE SUPERVISION\n" + "=" * 80)
piv = []
for (jeu, part), s in T.groupby(["Jeu", "part_etiquettes"], sort=False):
    cl = s[s.Type == "classique"].AUC.max(); gr = s[s.Type == "graphe"].AUC.max()
    piv.append({"Jeu": jeu, "étiquettes vues": f"{int(100*part)} %", "Δ AUC": gr - cl})
P = pd.DataFrame(piv).pivot(index="Jeu", columns="étiquettes vues", values="Δ AUC")
P = P[[c for c in ["5 %", "10 %", "30 %", "100 %"] if c in P.columns]]
print(P.round(3).to_string())
print("\nUn Δ positif signifie que le meilleur modèle de graphe dépasse le meilleur classique.")
