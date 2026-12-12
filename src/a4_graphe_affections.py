"""
Le graphe entre AFFECTIONS, à la manière de l'étude SchistoTrack (Ouganda).

Les nœuds ne sont plus les enfants mais les affections. Chaque enfant devient un
signal sur ce graphe. On en masque une partie et on prédit le reste.

Trois constructions de graphe comparées, comme dans l'étude de référence :
    co-occurrence ......... la méthode la plus courante (leur référence : 0,56)
    corrélation partielle . pénalisée, à la manière du graphical lasso (0,75)
    seuil sur le phi ...... co-occurrence filtrée par la force de l'association

Comparées à deux références SANS graphe :
    prévalence ............ on prédit la fréquence de l'affection, rien d'autre
    régression logistique . prédit chaque affection depuis les autres observées

Protocole : validation par groupe scolaire laissé de côté. Pour les enfants du
groupe test, on révèle 5 affections et on prédit les autres, comme dans l'étude
ougandaise.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, torch, torch.nn.functional as Fn, warnings, os, time
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import GraphicalLassoCV, LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy import stats
import hashlib as _hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore")




SEED, EPOCHS, N_OBS, MIN_N = 42, 300, 5, 10
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()

# ------------------------------------------------- construction des affections
AFF, NOMS = [], []
for c in [x for x in d.columns if t(d[x]).isin(["Positif", "Négatif"]).mean() > .8]:
    v = (t(d[c]) == "Positif").astype(int).values
    if v.sum() >= MIN_N: AFF.append(v); NOMS.append(c.replace("Staphylococcus", "S."))
for c in [x for x in d.columns if x.startswith(("SA_", "SS_"))]:
    v = t(d[c]).eq("R").astype(int).values
    if v.sum() >= MIN_N: AFF.append(v); NOMS.append(f"{c} résistant")
sch = (t(d["Infection Schistosoma haematobium"]) == "Positive").astype(int).values
oeufs = pd.to_numeric(d["Densité (Nbre Œufs)"], errors="coerce").values
AFF += [sch, ((oeufs >= 50) & ~np.isnan(oeufs)).astype(int)]
NOMS += ["S. haematobium", "charge lourde (≥ 50 œufs)"]

Y = np.column_stack(AFF).astype(float)      # enfants x affections
grp = t(d.Groupe).values
n, K = Y.shape
print(f"{n} enfants, {K} affections retenues (au moins {MIN_N} porteurs)\n")
for i, nm in enumerate(NOMS):
    print(f"   {nm:34s} {int(Y[:,i].sum()):4d} enfants ({100*Y[:,i].mean():5.1f} %)")

# ------------------------------------------------- les trois graphes
def g_cooccurrence(Yt):
    A = (Yt.T @ Yt); np.fill_diagonal(A, 0)
    return (A > 0).astype(float)

def g_phi(Yt, seuil=0.10):
    C = np.corrcoef(Yt.T); C = np.nan_to_num(C); np.fill_diagonal(C, 0)
    return (np.abs(C) >= seuil).astype(float)

def g_partielle(Yt):
    """Précision pénalisée : une arête si l'association subsiste après contrôle
    de toutes les autres affections (esprit du graphical lasso)."""
    try:
        m = GraphicalLassoCV(alphas=4, max_iter=200).fit(Yt + 1e-6 * rng.standard_normal(Yt.shape))
        P = m.precision_
    except Exception:
        P = np.linalg.pinv(LedoitWolf().fit(Yt).covariance_)
    D = np.sqrt(np.abs(np.diag(P)))
    R = -P / np.outer(D, D); np.fill_diagonal(R, 0)
    return (np.abs(R) >= 0.05).astype(float)

# ------------------------------------------------- modèle sur le graphe
def norm(A):
    A = A + np.eye(len(A))
    dg = A.sum(1); Dm = np.diag(1 / np.sqrt(np.maximum(dg, 1e-9)))
    return torch.tensor(Dm @ A @ Dm, dtype=torch.float32)

class GCNaff(torch.nn.Module):
    """Chaque enfant est un signal sur le graphe des affections.
    Entrée par nœud : (valeur observée, indicateur d'observation)."""
    def __init__(self, h=24):
        super().__init__()
        self.l1, self.l2 = torch.nn.Linear(2, h), torch.nn.Linear(h, 1)
    def forward(self, X, A):              # X : (B, K, 2)
        H = Fn.relu(torch.einsum("ij,bjf->bif", A, self.l1(X)))
        H = Fn.dropout(H, 0.3, self.training)
        return torch.einsum("ij,bjf->bif", A, self.l2(H)).squeeze(-1)   # (B, K)

def entree(Yb, masque):
    """masque : True = l'affection est CACHÉE au modèle."""
    val = np.where(masque, 0.0, Yb)
    return torch.tensor(np.stack([val, (~masque).astype(float)], -1), dtype=torch.float32)

def gnn_predit(A_np, i_tr, i_te, masque_te):
    A = norm(A_np)
    mod = GCNaff(); opt = torch.optim.Adam(mod.parameters(), lr=0.01, weight_decay=5e-4)
    Ytr = Y[i_tr]
    mod.train()
    for _ in range(EPOCHS):
        m = rng.random(Ytr.shape) < 0.5            # masquage aléatoire à l'entraînement
        opt.zero_grad()
        out = mod(entree(Ytr, m), A)
        cible = torch.tensor(Ytr, dtype=torch.float32)
        w = torch.tensor(m, dtype=torch.float32)
        perte = (Fn.binary_cross_entropy_with_logits(out, cible, reduction="none") * w).sum() / w.sum()
        perte.backward(); opt.step()
    mod.eval()
    with torch.no_grad():
        return torch.sigmoid(mod(entree(Y[i_te], masque_te), A)).numpy()

N_AUG = 10   # copies masquées de l'ensemble d'entraînement pour la référence


def lr_predit(i_tr, i_te, masque_te):
    """Sans graphe, dans EXACTEMENT les mêmes conditions que le GCN.

    Le GCN s'entraîne sur des entrées dont la moitié des affections sont cachées
    au hasard, reçoit un canal indiquant lesquelles sont observées, et n'est noté
    que sur les affections cachées. Entraîner la régression sur des lignes
    complètes puis la tester sur des lignes trouées lui imposait un décalage
    entre entraînement et test, et l'empêchait de distinguer « absent » de
    « caché » : un zéro voulait dire les deux. On lui donne donc le même
    masquage, le même indicateur d'observation et le même critère.
    """
    P = np.zeros((len(i_te), K))
    Ytr = Y[i_tr]
    for k in range(K):
        autres = [j for j in range(K) if j != k]
        Xs, ys = [], []
        for _ in range(N_AUG):
            m = rng.random(Ytr.shape) < 0.5         # même taux que le GCN
            sel = m[:, k]                           # noté seulement si k est caché
            if not sel.any():
                continue
            mm = m[:, autres]
            val = np.where(mm, 0.0, Ytr[:, autres])
            Xs.append(np.hstack([val[sel], (~mm[sel]).astype(float)]))
            ys.append(Ytr[sel, k])
        if not ys:
            P[:, k] = Ytr[:, k].mean(); continue
        Xa, ya = np.vstack(Xs), np.concatenate(ys)
        if len(np.unique(ya)) < 2:
            P[:, k] = ya.mean(); continue
        Xte = np.hstack([np.where(masque_te[:, autres], 0.0, Y[np.ix_(i_te, autres)]),
                         (~masque_te[:, autres]).astype(float)])
        try:
            P[:, k] = LogisticRegression(max_iter=3000, class_weight="balanced"
                                         ).fit(Xa, ya).predict_proba(Xte)[:, 1]
        except Exception:
            P[:, k] = ya.mean()
    return P

# ------------------------------------------------- évaluation
GRAPHES = {"co-occurrence": g_cooccurrence, "seuil sur le phi": g_phi,
           "corrélation partielle": g_partielle}
res, t0 = {}, time.time()
for v in pd.unique(grp):
    i_te, i_tr = np.where(grp == v)[0], np.where(grp != v)[0]
    if len(i_te) < 8: continue
    # hash() d'une chaîne est aléatoire d'un processus à l'autre (PYTHONHASHSEED) :
    # le tirage du masque changeait donc à chaque exécution. Un condensé stable
    # rend le résultat reproductible.
    _g = int(_hashlib.md5(str(v).encode("utf-8")).hexdigest()[:8], 16) % 10000
    r = np.random.default_rng(_g)
    masque = np.ones((len(i_te), K), bool)
    for a in range(len(i_te)):
        masque[a, r.choice(K, N_OBS, replace=False)] = False   # 5 affections révélées
    graphes = {nom: f(Y[i_tr]) for nom, f in GRAPHES.items()}
    preds = {f"GCN — graphe {nom}": gnn_predit(A, i_tr, i_te, masque) for nom, A in graphes.items()}
    preds["Régression logistique (sans graphe)"] = lr_predit(i_tr, i_te, masque)
    preds["Prévalence seule (sans graphe)"] = np.tile(Y[i_tr].mean(0), (len(i_te), 1))
    # --- écarter les prédictions LOGIQUEMENT déterminées :
    # une résistance implique strictement son espèce (vérifié : 0 contre-exemple).
    IMPL = {}
    for ki, nm in enumerate(NOMS):
        if nm.startswith("SA_"): IMPL[ki] = NOMS.index("S. aureus")
        elif nm.startswith("SS_"): IMPL[ki] = NOMS.index("S. saprophyticus")
    trivial = np.zeros((len(i_te), K), bool)
    for a in range(len(i_te)):
        for kr, kesp in IMPL.items():
            obs_r = (not masque[a, kr]) and Y[i_te][a, kr] == 1
            obs_e = (not masque[a, kesp]) and Y[i_te][a, kesp] == 0
            if obs_r: trivial[a, kesp] = True     # l'espèce est déduite de la résistance
            if obs_e: trivial[a, kr] = True       # la résistance est déduite de l'absence
    for nom, P in preds.items():
        aucs = []
        for k in range(K):
            sel = masque[:, k] & ~trivial[:, k]      # masqué ET non déterminé logiquement
            if sel.sum() < 5: continue
            yk = Y[i_te][sel, k]
            if len(np.unique(yk)) < 2: continue
            aucs.append(roc_auc_score(yk, P[sel, k]))
        if aucs: res.setdefault(nom, []).append(float(np.mean(aucs)))
    for nom, A in graphes.items():
        res.setdefault(f"__densité {nom}", []).append(A.sum() / (K * (K - 1)))

T = pd.DataFrame([{"Modèle": k, "AUC moyenne": np.mean(v), "écart-type": np.std(v, ddof=1),
                   "min": np.min(v), "max": np.max(v), "plis": len(v)}
                  for k, v in res.items() if not k.startswith("__")]
                 ).sort_values("AUC moyenne", ascending=False)
print(f"\n{'='*80}\nPRÉDICTION D'UNE AFFECTION MASQUÉE À PARTIR DE 5 AFFECTIONS OBSERVÉES")
print(f"validation par groupe scolaire laissé de côté, {len(next(iter(res.values())))} plis\n{'='*80}")
print(T.round(3).to_string(index=False))
print("\nDensité des graphes appris :")
for k, v in res.items():
    if k.startswith("__"): print(f"   {k[10:]:24s} {np.mean(v):.3f}")

# La densité est citée dans le rapport (un graphe clairsemé l'emporte sur un
# graphe dense) : elle doit donc exister comme sortie, pas seulement à l'écran.
pd.DataFrame([{"Graphe": k[10:], "densité moyenne": float(np.mean(v)),
               "écart-type": float(np.std(v, ddof=1)), "plis": len(v)}
              for k, v in res.items() if k.startswith("__")]
             ).to_csv(f"{OUT}/densite_graphes.csv", index=False)

ref = T[T.Modèle.str.contains("sans graphe")].iloc[0]
print(f"\nMeilleure référence sans graphe : {ref.Modèle} ({ref['AUC moyenne']:.3f})")
for _, r in T[T.Modèle.str.startswith("GCN")].iterrows():
    a, b = res[r.Modèle], res[ref.Modèle]
    tt, p = stats.ttest_rel(a, b)
    print(f"   {r.Modèle:38s} Δ = {np.mean(a)-np.mean(b):+.3f}   p = {p:.3f}")
    T.loc[T.Modèle == r.Modèle, "Δ vs sans graphe"] = np.mean(a) - np.mean(b)
    T.loc[T.Modèle == r.Modèle, "p"] = p
T.to_csv(f"{OUT}/graphe_affections_resultats_corrige.csv", index=False)

fig, ax = plt.subplots(figsize=(10.5, 4.6))
T2 = T.sort_values("AUC moyenne")
col = ["#a32a2a" if m.startswith("GCN") else "#6b7b8c" for m in T2.Modèle]
ax.barh(np.arange(len(T2)), T2["AUC moyenne"], color=col, height=.62)
ax.hlines(np.arange(len(T2)), T2["AUC moyenne"] - T2["écart-type"],
          T2["AUC moyenne"] + T2["écart-type"], color="black", lw=1.1)
ax.axvline(.5, color="black", ls="--", lw=1)
ax.set_yticks(np.arange(len(T2))); ax.set_yticklabels(T2.Modèle, fontsize=8.5)
ax.set_xlabel("AUC moyenne sur les affections masquées"); ax.set_xlim(.3, 1)
ax.set_title("Graphe entre affections — prédire une affection depuis 5 autres\n"
             "rouge : modèles de graphe ; gris : sans graphe", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{OUT}/graphe_affections.png", dpi=150, bbox_inches="tight")
print(f"\n({time.time()-t0:.0f} s)  Écrit : graphe_affections_resultats_corrige.csv, "
      f"densite_graphes.csv, graphe_affections.png")
