"""
Réplication du test de rareté des étiquettes, avec plusieurs tirages aléatoires
du masque, pour savoir si les écarts observés sont réels ou du bruit.

On se concentre sur les trois jeux où un écart positif est apparu, plus le Burkina
comme contrôle négatif. Pour chaque niveau de supervision et chaque tirage, on
recalcule tout ; on rapporte la moyenne et l'écart-type de l'écart graphe − classique.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, warnings, time
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import b0_jeux as jeux
from b1_banc_homophilie import knn_edges, group_edges, norm_adj, GNN
import torch, torch.nn.functional as Fn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

SEED, EPOCHS = 42, 120
torch.manual_seed(SEED)

def gnn_masque(kind, ei, X, y, i_tr_vus, i_tr_tous, i_te):
    n = len(y)
    sc = StandardScaler().fit(X[i_tr_tous]); xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    m = np.zeros(n, bool); m[i_tr_tous] = True
    ei_tr = ei[:, m[ei[0]] & m[ei[1]]]
    A_tr, A_all = norm_adj(ei_tr, n), norm_adj(ei, n)
    mod = GNN(kind, X.shape[1]); opt = torch.optim.Adam(mod.parameters(), lr=0.01, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.long); tr = torch.tensor(i_tr_vus, dtype=torch.long)
    w = torch.tensor([1.0, max((y[i_tr_vus]==0).sum(),1)/max((y[i_tr_vus]==1).sum(),1)], dtype=torch.float32)
    mod.train()
    for _ in range(EPOCHS):
        opt.zero_grad(); Fn.cross_entropy(mod(xt, A_tr, ei_tr)[tr], yt[tr], weight=w).backward(); opt.step()
    mod.eval()
    with torch.no_grad():
        return torch.softmax(mod(xt, A_all, ei), 1)[:,1].numpy()[i_te]

def classiques_masque(X, y, g, i_vus, i_te):
    sc = StandardScaler().fit(X[i_vus]); A, B = sc.transform(X[i_vus]), sc.transform(X[i_te])
    out = {}
    out["Régression logistique"] = LogisticRegression(max_iter=3000, class_weight="balanced").fit(A, y[i_vus]).predict_proba(B)[:,1]
    out["Forêt aléatoire"] = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEED,
                              class_weight="balanced", n_jobs=-1).fit(A, y[i_vus]).predict_proba(B)[:,1]
    prev = {v: y[i_vus][g[i_vus]==v].mean() for v in np.unique(g[i_vus])}; base = y[i_vus].mean()
    pa = np.array([prev.get(v, base) for v in g[i_vus]])[:,None]
    pb = np.array([prev.get(v, base) for v in g[i_te]])[:,None]
    out["Régression + prévalence du groupe"] = LogisticRegression(max_iter=3000, class_weight="balanced"
        ).fit(np.hstack([A,pa]), y[i_vus]).predict_proba(np.hstack([B,pb]))[:,1]
    return out

warnings.simplefilter("ignore")
PARTS = [0.05, 0.10, 0.30, 1.00]
# (fonction, nombre de tirages, nombre de plis)  — budget adapté au coût de chaque jeu
PLAN = [(jeux.notre_jeu, 8, 5), (jeux.espen_nigeria, 6, 4),
        (jeux.mbita_kenya, 4, 3), (jeux.burkina_villages, 6, 4)]

lignes = []
for f, n_rep, n_folds in PLAN:
    j = f()
    if j is None: continue
    X, y, g = j.X, j.y, j.g
    ei = (knn_edges(StandardScaler().fit_transform(j.coords), 10) if j.coords is not None
          else group_edges(g))
    print(f"\n{'='*82}\n{j.nom}  —  {n_rep} tirages, {n_folds} plis\n{'='*82}", flush=True)
    for part in PARTS:
        t0 = time.time(); ecarts = []
        for rep in range(n_rep):
            r = np.random.default_rng(1000 + rep)
            folds = list(pd.unique(g))
            if len(folds) > n_folds: folds = list(r.choice(folds, n_folds, replace=False))
            res = {}
            for v in folds:
                i_te, i_tr = np.where(g == v)[0], np.where(g != v)[0]
                if len(np.unique(y[i_te])) < 2 or len(i_te) < 8: continue
                k = max(int(round(part * len(i_tr))), 20)
                i_vus = r.choice(i_tr, min(k, len(i_tr)), replace=False)
                if len(np.unique(y[i_vus])) < 2: continue
                for nom, p in classiques_masque(X, y, g, i_vus, i_te).items():
                    res.setdefault(nom, []).append(roc_auc_score(y[i_te], p))
                for kind in ["GCN", "GraphSAGE", "GAT"]:
                    res.setdefault(kind, []).append(
                        roc_auc_score(y[i_te], gnn_masque(kind, ei, X, y, i_vus, i_tr, i_te)))
            if not res: continue
            moy = {k: float(np.mean(v)) for k, v in res.items()}
            G = ("GCN", "GraphSAGE", "GAT")
            ecarts.append(max(v for k, v in moy.items() if k in G) -
                          max(v for k, v in moy.items() if k not in G))
        if not ecarts: continue
        e = np.array(ecarts)
        print(f"  {int(100*part):3d} % : Δ = {e.mean():+.3f} ± {e.std(ddof=1):.3f}   "
              f"[{e.min():+.3f} ; {e.max():+.3f}]   {int((e>0).sum())}/{len(e)} tirages positifs"
              f"   ({time.time()-t0:.0f} s)", flush=True)
        lignes.append({"Jeu": j.nom, "part": part, "Δ moyen": e.mean(), "écart-type": e.std(ddof=1),
                       "min": e.min(), "max": e.max(), "tirages positifs": int((e > 0).sum()),
                       "tirages": len(e)})

T = pd.DataFrame(lignes)
T.to_csv(_os.path.join(OUT, "raretee_replique.csv"), index=False)
print("\n" + "=" * 82 + "\nSYNTHÈSE : écart graphe − classique (moyenne sur les tirages)\n" + "=" * 82)
P = T.assign(lab=(100 * T.part).astype(int).astype(str) + " %").pivot(
    index="Jeu", columns="lab", values="Δ moyen")
P = P[[c for c in ["5 %", "10 %", "30 %", "100 %"] if c in P.columns]]
print(P.round(3).to_string())
