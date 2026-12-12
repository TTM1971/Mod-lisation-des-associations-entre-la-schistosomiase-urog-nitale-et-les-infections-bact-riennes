"""
Banc d'essai : applique EXACTEMENT nos pipelines à six jeux de données.

Pipeline A — structure du graphe : homophilie de Lim, contre permutation globale
             et contre permutation À L'INTÉRIEUR DES GROUPES.
Pipeline B — graphes contre classiques : GCN, GraphSAGE, GAT contre régression
             logistique, forêt aléatoire et « régression + prévalence du groupe »,
             sur les mêmes découpages par groupe laissé de côté (LOGO), en régime
             inductif (arêtes train construites par pli), avec bootstrap exploratoire et comparaison
             appariée par le t corrigé de Nadeau & Bengio (2003).

But : vérifier si nos pipelines détectent de la structure là où il y en a.
Un résultat négatif sur nos données ne vaut que si la méthode sait dire oui ailleurs.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, torch, torch.nn.functional as Fn, warnings, time, os
from validation_utils import t_nadeau_bengio_exploratoire
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import b0_jeux as jeux

warnings.filterwarnings("default", category=UserWarning)
SEED, K, EPOCHS, N_PERM, N_BOOT, MAX_FOLDS = 42, 10, 150, 1000, 1000, 12
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)


# --------------------------------------------------------------- graphes
from graph_utils import (knn_edges, group_edges, dedup, norm_adj, avec_boucles,
                         knn_inductif_par_pli, groupe_inductif_par_pli)


def homophilie_lim(ei, y):
    """Homophilie de Lim et al. : moyenne par classe de l'écart à la proportion attendue."""
    n, h = len(y), 0.0
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) == 0: continue
        m = np.isin(ei[0], idx)
        if m.sum() == 0: continue
        same = (y[ei[1][m]] == c).mean()
        h += max(same - len(idx) / n, 0) / (1 - len(idx) / n + 1e-12)
    return h / len(np.unique(y))


# --------------------------------------------------------------- modèles de graphe


class GNN(torch.nn.Module):
    def __init__(self, kind, d, h=16):
        super().__init__()
        self.kind = kind
        self.l1 = torch.nn.Linear(d, h); self.l2 = torch.nn.Linear(h, 2)
        if kind == "GraphSAGE":
            self.s1 = torch.nn.Linear(d, h); self.s2 = torch.nn.Linear(h, 2)
        if kind == "GAT":                       # une attention par couche : dimensions différentes
            self.a1 = torch.nn.Linear(2 * h, 1); self.a2 = torch.nn.Linear(2 * 2, 1)
    def prop(self, x, A, ei, att=None):
        if self.kind != "GAT":
            return torch.sparse.mm(A, x)
        src, dst = ei
        e = torch.exp(torch.tanh(att(torch.cat([x[src], x[dst]], 1))).squeeze(-1))
        den = torch.zeros(x.size(0)).index_add_(0, torch.as_tensor(src), e) + 1e-9
        msg = x[dst] * (e / den[src]).unsqueeze(-1)
        return torch.zeros_like(x).index_add_(0, torch.as_tensor(src), msg)
    def forward(self, x, A, ei):
        h = self.prop(self.l1(x), A, ei, getattr(self, 'a1', None))
        if self.kind == "GraphSAGE": h = h + self.s1(x)
        h = Fn.relu(h)
        o = self.prop(self.l2(h), A, ei, getattr(self, 'a2', None))
        if self.kind == "GraphSAGE": o = o + self.s2(h)
        return o


def gnn_score(kind, ei, X, y, i_tr, i_te):
    """Régime INDUCTIF : à l'entraînement, le graphe est restreint aux nœuds d'entraînement."""
    n = len(y)
    sc = StandardScaler().fit(X[i_tr]); xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    m = np.zeros(n, bool); m[i_tr] = True
    keep = m[ei[0]] & m[ei[1]]
    ei_tr = ei[:, keep]
    A_tr, A_all = norm_adj(ei_tr, n), norm_adj(ei, n)
    ei_tr, ei = avec_boucles(ei_tr, n), avec_boucles(ei, n)
    mod = GNN(kind, X.shape[1]); opt = torch.optim.Adam(mod.parameters(), lr=0.01, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.long); tr = torch.tensor(i_tr, dtype=torch.long)
    w = torch.tensor([1.0, max((y[i_tr] == 0).sum(), 1) / max((y[i_tr] == 1).sum(), 1)], dtype=torch.float32)
    mod.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        Fn.cross_entropy(mod(xt, A_tr, ei_tr)[tr], yt[tr], weight=w).backward(); opt.step()
    mod.eval()
    with torch.no_grad():
        p = torch.softmax(mod(xt, A_all, ei), 1)[:, 1].numpy()
    return p[i_te]


def prevalence_groupe_hors_pli(y, g, i_tr, i_te):
    """Encodage groupé sans fuite : pour chaque groupe entraînement, sa
    prévalence est estimée uniquement sur les AUTRES groupes entraînement.
    Un groupe test non observé reçoit la moyenne globale de l'entraînement.
    Aucune étiquette du test n'entre dans l'encodage ni dans le repli.
    """
    y = np.asarray(y, dtype=float); g = np.asarray(g)
    i_tr = np.asarray(i_tr, dtype=int); i_te = np.asarray(i_te, dtype=int)
    if len(i_tr) == 0:
        raise ValueError("Entraînement vide")
    prior = float(y[i_tr].mean())
    train_enc = np.empty(len(i_tr), dtype=float)
    for group in np.unique(g[i_tr]):
        own = g[i_tr] == group
        other = y[i_tr[~own]]
        train_enc[own] = float(other.mean()) if len(other) else prior
    # LOGO : tout groupe test absent de l'entraînement reçoit le prior.
    # Un éventuel groupe déjà connu prend une prévalence calculée seulement
    # sur l'entraînement (pas sur les labels de test).
    group_means = {v: float(y[i_tr][g[i_tr] == v].mean()) for v in np.unique(g[i_tr])}
    test_enc = np.array([group_means.get(v, prior) for v in g[i_te]], dtype=float)
    return train_enc.reshape(-1, 1), test_enc.reshape(-1, 1)


def classiques(X, y, g, i_tr, i_te):
    sc = StandardScaler().fit(X[i_tr]); A, B = sc.transform(X[i_tr]), sc.transform(X[i_te])
    out = {}
    out["Régression logistique"] = LogisticRegression(max_iter=3000, class_weight="balanced"
                                    ).fit(A, y[i_tr]).predict_proba(B)[:, 1]
    out["Forêt aléatoire"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                              random_state=SEED, class_weight="balanced", n_jobs=-1
                              ).fit(A, y[i_tr]).predict_proba(B)[:, 1]
    pa, pb = prevalence_groupe_hors_pli(y, g, i_tr, i_te)
    out["Régression + prévalence du groupe"] = LogisticRegression(max_iter=3000, class_weight="balanced"
                                                ).fit(np.hstack([A, pa]), y[i_tr]
                                                ).predict_proba(np.hstack([B, pb]))[:, 1]
    return out


def t_nadeau_bengio(a, b, n_te, n_tr):
    return t_nadeau_bengio_exploratoire(a, b, n_te, n_tr)


# --------------------------------------------------------------- exécution
def traiter(j):
    print(f"\n{'='*74}\n{j.nom}  —  {len(j.y)} {j.unite}s, {len(set(j.g))} groupes, "
          f"cible : {j.cible}\n{'='*74}", flush=True)
    y, g, X = j.y, j.g, j.X
    graphes = {}  # graphes descriptifs transductifs ; pas utilisés pour les scores inductifs
    if j.coords is not None:
        graphes[f"spatial, {K} plus proches voisins"] = knn_edges(
            StandardScaler().fit_transform(j.coords), K)
    graphes["même groupe"] = group_edges(g)
    graphes[f"{K} plus proches voisins sur les variables"] = knn_edges(
        StandardScaler().fit_transform(X), K)

    # ---- pipeline A : homophilie
    homo = []
    for nom, ei in graphes.items():
        h = homophilie_lim(ei, y)
        nul = np.array([homophilie_lim(ei, rng.permutation(y)) for _ in range(N_PERM)])
        p_glob = (np.sum(nul >= h) + 1) / (N_PERM + 1)
        yg = y.copy(); nulg = []
        for _ in range(N_PERM // 4):
            for v in np.unique(g):
                m = g == v; yg[m] = rng.permutation(y[m])
            nulg.append(homophilie_lim(ei, yg))
        p_intra = (np.sum(np.array(nulg) >= h) + 1) / (len(nulg) + 1)
        homo.append({"Jeu": j.nom, "Graphe": nom, "Arêtes": ei.shape[1] // 2,
                     "Degré moyen": 2 * (ei.shape[1] // 2) / len(y),
                     "Homophilie (Lim)": h, "p (permutation globale)": p_glob,
                     "p (permutation intra-groupe)": p_intra})
        print(f"  {nom:42s} h = {h:.3f}  p global = {p_glob:.3f}  p intra-groupe = {p_intra:.3f}", flush=True)

    # ---- pipeline B : graphes contre classiques
    principal = next((k for k in graphes if k.startswith("spatial")), "même groupe")
    # Les graphes précédents servent uniquement à la description d'homophilie
    # (transductive). Pour prédire un groupe exclu, on construit un graphe
    # inductif DANS CHAQUE PLI, à partir des seuls nœuds train.
    grp = list(pd.unique(g))
    if len(grp) > MAX_FOLDS:
        grp = list(rng.choice(grp, MAX_FOLDS, replace=False))
    lignes = []
    for v in grp:
        i_te, i_tr = np.where(g == v)[0], np.where(g != v)[0]
        if len(np.unique(y[i_te])) < 2 or len(np.unique(y[i_tr])) < 2 or len(i_te) < 10:
            continue
        for nom, p in classiques(X, y, g, i_tr, i_te).items():
            lignes.append({"Groupe": str(v), "Modèle": nom, "Type": "classique",
                           "AUC": roc_auc_score(y[i_te], p), "n_test": len(i_te)})
        if j.coords is not None:
            ei_pli = knn_inductif_par_pli(j.coords, i_tr, i_te, K)
        else:
            ei_pli = groupe_inductif_par_pli(g, i_tr, i_te)
        for kind in ["GCN", "GraphSAGE", "GAT"]:
            p = gnn_score(kind, ei_pli, X, y, i_tr, i_te)
            lignes.append({"Groupe": str(v), "Modèle": kind, "Type": "graphe",
                           "AUC": roc_auc_score(y[i_te], p), "n_test": len(i_te)})
    R = pd.DataFrame(lignes)
    if R.empty:
        print("  aucun pli exploitable"); return pd.DataFrame(homo), R, pd.DataFrame()

    agg = []
    gs = R.Groupe.unique()
    for (mod, typ), s in R.groupby(["Modèle", "Type"], sort=False):
        vals = [np.mean([s.loc[s.Groupe == x, "AUC"].mean() for x in rng.choice(gs, len(gs), replace=True)])
                for _ in range(N_BOOT)]
        agg.append({"Jeu": j.nom, "Graphe principal": principal, "Modèle": mod, "Type": typ,
                    "AUC moyenne": s.AUC.mean(), "IC bas": np.percentile(vals, 2.5),
                    "IC haut": np.percentile(vals, 97.5), "plis": len(s)})
    AGG = pd.DataFrame(agg).sort_values("AUC moyenne", ascending=False)
    print(f"\n  graphe utilisé : {principal}   ({len(gs)} plis)")
    print(AGG[["Modèle", "Type", "AUC moyenne", "IC bas", "IC haut"]].round(3).to_string(index=False))

    # Référence définie AVANT les AUC de test, jamais sélectionnée sur AGG.
    ref = "Régression logistique"
    rs = R[R.Modèle == ref].set_index("Groupe").AUC
    n_te = R.n_test.mean(); n_tr = len(y) - n_te
    comp = []
    for mod in ["GCN", "GraphSAGE", "GAT"]:
        s = R[R.Modèle == mod].set_index("Groupe").AUC
        c = rs.index.intersection(s.index)
        t, p = t_nadeau_bengio(s[c].values, rs[c].values, n_te, n_tr)
        comp.append({"Jeu": j.nom, "Modèle de graphe": mod, "Référence classique": ref,
                     "Δ AUC": s[c].mean() - rs[c].mean(), "t corrigé": t, "p": p})
    CMP = pd.DataFrame(comp)
    print(f"\n  comparaison à la référence prédéfinie ({ref}) :")
    print(CMP[["Modèle de graphe", "Δ AUC", "t corrigé", "p"]].round(3).to_string(index=False))
    return pd.DataFrame(homo), AGG, CMP


if __name__ == "__main__":
    t0 = time.time(); H, A, C = [], [], []
    for f in jeux.TOUS:
        j = f()
        if j is None: continue
        h, a, c = traiter(j)
        H.append(h); A.append(a); C.append(c)
    pd.concat(H).to_csv(_os.path.join(OUT, "comparaison_homophilie.csv"), index=False)
    pd.concat(A).to_csv(_os.path.join(OUT, "comparaison_modeles.csv"), index=False)
    pd.concat(C).to_csv(_os.path.join(OUT, "comparaison_tests.csv"), index=False)
    print(f"\nTerminé en {time.time()-t0:.0f} s — 3 fichiers dans sorties/")
