"""
Expériences 2 et 4 du plan, menées ensemble.

EXPÉRIENCE 2 — retirer UNIQUEMENT les arêtes schistosomiase <-> bactéries du
graphe entre affections, et mesurer ce que l'on perd. Deux témoins :
    complet ................. le graphe appris tel quel
    sans arêtes schisto ..... on retire les arêtes du parasite vers les bactéries
    sans autant d'arêtes
    bactérie-bactérie ....... on retire AU HASARD le même nombre d'arêtes
                              ailleurs, pour savoir si la perte vient des arêtes
                              du parasite ou simplement du fait d'en retirer
    aucune arête ............ le GCN se réduit à un perceptron

EXPÉRIENCE 4 — stabilité du 0,796 : tout est répété sur plusieurs tirages
(initialisation du réseau et masque d'observation), et l'on rapporte la moyenne
et l'écart-type, jamais une exécution unique.

Garde maintenue : les prédictions logiquement déterminées sont écartées de
l'évaluation (une résistance implique son espèce à 100 %).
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("default", category=UserWarning)




EPOCHS, N_OBS, MIN_N, N_REP = 300, 5, 10, 10

d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()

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
NOMS += ["S. haematobium", "charge lourde"]
Y = np.column_stack(AFF).astype(float)
grp = t(d.Groupe).values
n, K = Y.shape
I_PAR = [NOMS.index("S. haematobium"), NOMS.index("charge lourde")]
I_BAC = [i for i in range(K) if i not in I_PAR]
IMPL = {i: (NOMS.index("S. aureus") if nm.startswith("SA_") else NOMS.index("S. saprophyticus"))
        for i, nm in enumerate(NOMS) if nm.startswith(("SA_", "SS_"))}
print(f"{n} enfants, {K} affections | parasite : {[NOMS[i] for i in I_PAR]}")


def graphe_partiel(Yt, rg):
    try:
        m = GraphicalLassoCV(alphas=4, max_iter=200).fit(Yt + 1e-6 * rg.standard_normal(Yt.shape))
        P = m.precision_
    except Exception:
        P = np.linalg.pinv(LedoitWolf().fit(Yt).covariance_)
    D = np.sqrt(np.abs(np.diag(P)))
    R = -P / np.outer(D, D); np.fill_diagonal(R, 0)
    return (np.abs(R) >= 0.05).astype(float)


def variantes(A, rg):
    """Les quatre graphes comparés."""
    V = {"graphe complet": A.copy()}
    S = A.copy()
    n_ret = 0
    for i in I_PAR:
        for j in I_BAC:
            if S[i, j] > 0: n_ret += 1
            S[i, j] = S[j, i] = 0.0
    V["sans arêtes schisto ↔ bactéries"] = S
    # témoin : retirer le MÊME nombre d'arêtes, mais entre bactéries
    T = A.copy()
    cand = [(i, j) for i in I_BAC for j in I_BAC if i < j and A[i, j] > 0]
    if cand and n_ret:
        for k in rg.choice(len(cand), min(n_ret, len(cand)), replace=False):
            i, j = cand[k]; T[i, j] = T[j, i] = 0.0
    V["témoin : autant d'arêtes bactériennes retirées au hasard"] = T
    # « aucune arête » n'est PAS une référence équitable ici : sans arête, un nœud
    # masqué a pour seules entrées (0, 0), identiques pour tous les enfants, donc
    # l'AUC vaut 0,5 par construction. Conservé uniquement comme borne inférieure.
    V["aucune arête (borne mécanique)"] = np.zeros_like(A)
    return V, n_ret


def norm(A):
    A = A + np.eye(len(A))
    dg = A.sum(1); Dm = np.diag(1 / np.sqrt(np.maximum(dg, 1e-9)))
    return torch.tensor(Dm @ A @ Dm, dtype=torch.float32)


class GCNaff(torch.nn.Module):
    def __init__(self, h=24):
        super().__init__(); self.l1, self.l2 = torch.nn.Linear(2, h), torch.nn.Linear(h, 1)
    def forward(self, X, A):
        H = Fn.relu(torch.einsum("ij,bjf->bif", A, self.l1(X)))
        H = Fn.dropout(H, 0.3, self.training)
        return torch.einsum("ij,bjf->bif", A, self.l2(H)).squeeze(-1)


def entree(Yb, masque):
    return torch.tensor(np.stack([np.where(masque, 0.0, Yb), (~masque).astype(float)], -1),
                        dtype=torch.float32)


def gcn(A_np, i_tr, i_te, masque_te, rg):
    A = norm(A_np); mod = GCNaff()
    opt = torch.optim.Adam(mod.parameters(), lr=0.01, weight_decay=5e-4)
    Ytr = Y[i_tr]; mod.train()
    for _ in range(EPOCHS):
        m = rg.random(Ytr.shape) < 0.5
        opt.zero_grad()
        out = mod(entree(Ytr, m), A)
        w = torch.tensor(m, dtype=torch.float32)
        perte = (Fn.binary_cross_entropy_with_logits(out, torch.tensor(Ytr, dtype=torch.float32),
                 reduction="none") * w).sum() / w.sum()
        perte.backward(); opt.step()
    mod.eval()
    with torch.no_grad():
        return torch.sigmoid(mod(entree(Y[i_te], masque_te), A)).numpy()


N_AUG = 10   # copies masquées de l'ensemble d'entraînement pour la référence


def lr_sans_graphe(i_tr, i_te, masque_te, rg):
    """Référence sans graphe, dans EXACTEMENT les mêmes conditions que le GCN.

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
        au = [j for j in range(K) if j != k]
        Xs, ys = [], []
        for _ in range(N_AUG):
            m = rg.random(Ytr.shape) < 0.5          # même taux que le GCN
            sel = m[:, k]                           # noté seulement si k est caché
            if not sel.any():
                continue
            mm = m[:, au]
            val = np.where(mm, 0.0, Ytr[:, au])
            Xs.append(np.hstack([val[sel], (~mm[sel]).astype(float)]))
            ys.append(Ytr[sel, k])
        if not ys:
            P[:, k] = Ytr[:, k].mean(); continue
        Xa, ya = np.vstack(Xs), np.concatenate(ys)
        if len(np.unique(ya)) < 2:
            P[:, k] = ya.mean(); continue
        # même encodage au test : valeurs trouées + indicateur d'observation
        Xte = np.hstack([np.where(masque_te[:, au], 0.0, Y[np.ix_(i_te, au)]),
                         (~masque_te[:, au]).astype(float)])
        try:
            P[:, k] = LogisticRegression(max_iter=3000, class_weight="balanced"
                      ).fit(Xa, ya).predict_proba(Xte)[:, 1]
        except Exception:
            P[:, k] = ya.mean()
    return P


# ----------------------------------------------------------------- exécution
res, res_par, n_retires, t0 = {}, {}, [], time.time()
plis = {}            # plis[nom] = scores de CHAQUE pli, tous tirages confondus
tailles = []         # (n_test, n_entraînement) de chaque pli, pour Nadeau–Bengio
for rep in range(N_REP):
    rg = np.random.default_rng(1000 + rep); torch.manual_seed(1000 + rep)
    acc, acc_par = {}, {}
    for v in pd.unique(grp):
        i_te, i_tr = np.where(grp == v)[0], np.where(grp != v)[0]
        if len(i_te) < 8: continue
        masque = np.ones((len(i_te), K), bool)
        for a in range(len(i_te)):
            masque[a, rg.choice(K, N_OBS, replace=False)] = False
        trivial = np.zeros((len(i_te), K), bool)
        for a in range(len(i_te)):
            for kr, kesp in IMPL.items():
                if (not masque[a, kr]) and Y[i_te][a, kr] == 1: trivial[a, kesp] = True
                if (not masque[a, kesp]) and Y[i_te][a, kesp] == 0: trivial[a, kr] = True
        A = graphe_partiel(Y[i_tr], rg)
        V, n_ret = variantes(A, rg)
        preds = {nom: gcn(Av, i_tr, i_te, masque, rg) for nom, Av in V.items()}
        preds["régression logistique (sans graphe)"] = lr_sans_graphe(i_tr, i_te, masque, rg)
        n_retires.append(n_ret)
        for nom, P in preds.items():
            au, ap = [], []
            for k in range(K):
                sel = masque[:, k] & ~trivial[:, k]
                if sel.sum() < 5: continue
                yk = Y[i_te][sel, k]
                if len(np.unique(yk)) < 2: continue
                a_ = roc_auc_score(yk, P[sel, k]); au.append(a_)
                if k in I_PAR: ap.append(a_)
            if au:
                acc.setdefault(nom, []).append(np.mean(au))
                plis.setdefault(nom, []).append(float(np.mean(au)))
            if ap: acc_par.setdefault(nom, []).append(np.mean(ap))
        tailles.append((len(i_te), len(i_tr)))
    for nom, v in acc.items(): res.setdefault(nom, []).append(float(np.mean(v)))
    for nom, v in acc_par.items(): res_par.setdefault(nom, []).append(float(np.mean(v)))
    print(f"  tirage {rep+1}/{N_REP} : " +
          "  ".join(f"{k.split(':')[0][:18]} {np.mean(v):.3f}" for k, v in acc.items()),
          flush=True)

def tableau(r, titre):
    T = pd.DataFrame([{"Graphe": k, "AUC moyenne": np.mean(v), "écart-type": np.std(v, ddof=1),
                       "min": np.min(v), "max": np.max(v), "tirages": len(v)}
                      for k, v in r.items()]).sort_values("AUC moyenne", ascending=False)
    print(f"\n{'='*86}\n{titre}\n{'='*86}")
    print(T.round(3).to_string(index=False))
    return T

T1 = tableau(res, f"EXPÉRIENCE 4 — stabilité sur {N_REP} tirages, toutes affections confondues")
T2 = tableau(res_par, "Les mêmes modèles, mais évalués SUR LES SEULES AFFECTIONS PARASITAIRES")

# --------------------------------------------------------------------------
# EXPÉRIENCE 2 — trois incertitudes distinctes, à ne pas confondre.
#
# Les N_REP tirages portent tous sur LES MÊMES 324 enfants : ils ne constituent
# pas N_REP populations indépendantes. Un test t apparié sur ces tirages mesure
# donc la STABILITÉ de l'entraînement, pas la généralisation, et il est
# anti-conservateur (il sous-estime la variance, donc produit des p trop
# petits). On rapporte les trois quantités séparément :
#
#   (1) variabilité entre tirages  : initialisation du réseau + tirage du masque
#   (2) variabilité entre groupes  : écart-type des scores de pli
#   (3) généralisation             : t apparié CORRIGÉ de Nadeau–Bengio (2003)
#                                     sur les différences de pli, qui tient
#                                     compte du recouvrement des ensembles
#                                     d'entraînement.
# Seule (3) autorise une affirmation sur une population nouvelle.
# --------------------------------------------------------------------------
def t_nadeau_bengio(a, b, n_te, n_tr):
    """t apparié corrigé pour le recouvrement des plis (Nadeau & Bengio, 2003)."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    if k < 2 or d.std(ddof=1) == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt(d.var(ddof=1) * (1 / k + n_te / n_tr))
    return t, 2 * (1 - stats.t.cdf(abs(t), k - 1))


base = "graphe complet"
n_te_moy = float(np.mean([t[0] for t in tailles]))
n_tr_moy = float(np.mean([t[1] for t in tailles]))

print(f"\n{'='*86}\nEXPÉRIENCE 2 — effet du retrait des arêtes schisto ↔ bactéries\n{'='*86}")
print("  (1) stabilité  : t apparié sur les tirages — NE mesure PAS la généralisation")
print("  (3) généralis. : t apparié corrigé de Nadeau–Bengio sur les plis")
print(f"  n_test moyen = {n_te_moy:.0f} ; n_entraînement moyen = {n_tr_moy:.0f}\n")

lignes_stat = []
for k in res:
    if k == base:
        continue
    _, p_stab = stats.ttest_rel(res[k], res[base])
    _, p_gen = t_nadeau_bengio(plis[k], plis[base], n_te_moy, n_tr_moy)
    d = np.mean(res[k]) - np.mean(res[base])
    sd_tir = float(np.std(res[k], ddof=1))
    sd_pli = float(np.std(plis[k], ddof=1))
    lignes_stat.append({"Graphe": k, "Δ vs graphe complet": d,
                        "écart-type entre tirages": sd_tir,
                        "écart-type entre plis": sd_pli,
                        "p stabilité (non corrigé)": p_stab,
                        "p généralisation (Nadeau-Bengio)": p_gen,
                        "tirages": len(res[k]), "plis": len(plis[k])})
    print(f"  {k:52s} Δ = {d:+.4f}")
    print(f"  {'':52s}    écart-type : tirages {sd_tir:.4f} | plis {sd_pli:.4f}")
    print(f"  {'':52s}    p stabilité {p_stab:.3f}  |  p généralisation {p_gen:.3f}")

S = pd.DataFrame(lignes_stat)
S.to_csv(f"{OUT}/exp2_tests.csv", index=False)
T1.to_csv(f"{OUT}/exp2_exp4_global.csv", index=False)
T2.to_csv(f"{OUT}/exp2_exp4_parasitaire.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 4.4))
T = T1.sort_values("AUC moyenne")
col = ["#95a3ad" if "sans graphe" in m else ("#c14a3c" if "schisto" in m else "#1b7f5e")
       for m in T.Graphe]
ax.barh(np.arange(len(T)), T["AUC moyenne"], color=col, height=.6)
ax.hlines(np.arange(len(T)), T["AUC moyenne"] - T["écart-type"],
          T["AUC moyenne"] + T["écart-type"], color="black", lw=1.1)
ax.axvline(.5, color="black", ls="--", lw=1)
ax.set_yticks(np.arange(len(T))); ax.set_yticklabels(T.Graphe, fontsize=8)
ax.set_xlim(.4, 1); ax.set_xlabel(f"AUC moyenne sur {N_REP} tirages (barre : écart-type)")
ax.set_title("Expériences 2 et 4 — retirer les arêtes du parasite change-t-il quelque chose ?",
             loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{OUT}/exp2_exp4.png", dpi=150, bbox_inches="tight")
print(f"\nArêtes schisto↔bactéries retirées : {np.mean(n_retires):.1f} en moyenne par pli "
      f"(min {min(n_retires)}, max {max(n_retires)})")

# C'est le chiffre le plus important du rapport : « le lasso graphique ne place
# pratiquement aucune arête entre le parasite et une bactérie ». Il n'était
# qu'affiché. On enregistre le compte de CHAQUE pli, pas seulement la moyenne,
# pour que la distribution soit vérifiable.
pd.DataFrame({"pli": range(1, len(n_retires) + 1),
              "arêtes schisto ↔ bactéries présentes": n_retires}
             ).to_csv(f"{OUT}/aretes_schisto_par_pli.csv", index=False)

print(f"\n({time.time()-t0:.0f} s)  Écrit : exp2_exp4_global.csv, "
      f"exp2_exp4_parasitaire.csv, exp2_tests.csv, aretes_schisto_par_pli.csv, "
      f"exp2_exp4.png")
