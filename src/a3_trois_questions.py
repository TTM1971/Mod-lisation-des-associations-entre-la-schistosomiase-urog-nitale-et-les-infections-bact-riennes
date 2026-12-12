"""
Décomposition de l'AUC de 0,796 en trois questions distinctes.

L'AUC globale moyenne dix affections. Elle ne dit rien de la schistosomiase en
particulier. On sépare donc :

  A. prédire la SCHISTOSOMIASE à partir des seules variables bactériennes
  B. prédire le PORTAGE BACTÉRIEN à partir du statut parasitaire et du reste
  C. examiner les ARÊTES incidentes à la schistosomiase dans les graphes appris

Chaque question a sa propre référence sans graphe et son test de permutation.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, torch, torch.nn.functional as Fn, warnings, os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.covariance import GraphicalLassoCV, LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore")




SEED, N_PERM, EPOCHS = 42, 99, 300
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()
grp = t(d.Groupe).values
sch = (t(d["Infection Schistosoma haematobium"]) == "Positive").astype(int).values
oeufs = pd.to_numeric(d["Densité (Nbre Œufs)"], errors="coerce").values
lourde = ((oeufs >= 50) & ~np.isnan(oeufs)).astype(int)
cult = d["culture_bacterienne_positive"].astype(int).values
age = pd.to_numeric(d["Age (Ans)"], errors="coerce").fillna(11).values
sexe = (t(d.Sexe).str.upper().str[0] == "M").astype(float).values

# --- blocs de variables
BACT_COLS, BACT_NOMS = [], []
for c in [x for x in d.columns if t(d[x]).isin(["Positif", "Négatif"]).mean() > .8]:
    v = (t(d[c]) == "Positif").astype(int).values
    if v.sum() >= 10: BACT_COLS.append(v); BACT_NOMS.append(c.replace("Staphylococcus", "S."))
for c in [x for x in d.columns if x.startswith(("SA_", "SS_"))]:
    v = t(d[c]).eq("R").astype(int).values
    if v.sum() >= 10: BACT_COLS.append(v); BACT_NOMS.append(f"{c} résistant")
B = np.column_stack(BACT_COLS).astype(float)
print(f"{len(d)} enfants | {B.shape[1]} variables bactériennes : {', '.join(BACT_NOMS)}\n")


def logo_auc(X, y, g, modele, folds=None):
    out = {}
    for v in (folds or pd.unique(g)):
        te, tr = np.where(g == v)[0], np.where(g != v)[0]
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2 or len(te) < 8: continue
        sc = StandardScaler().fit(X[tr])
        m = (LogisticRegression(max_iter=3000, class_weight="balanced") if modele == "lr"
             else RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                         random_state=SEED, class_weight="balanced", n_jobs=-1))
        p = m.fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        out[v] = roc_auc_score(y[te], p)
    return out


def test_permutation(X, y, g, modele):
    a = logo_auc(X, y, g, modele)
    if len(a) < 3: return None
    obs = np.mean(list(a.values())); nul = []
    for _ in range(N_PERM):
        yp = y.copy()
        for q in pd.unique(g):
            m = g == q; yp[m] = rng.permutation(y[m])
        r = logo_auc(X, yp, g, modele)
        if r: nul.append(np.mean(list(r.values())))
    p = (np.sum(np.array(nul) >= obs) + 1) / (len(nul) + 1)
    boot = [np.mean([a[k] for k in rng.choice(list(a), len(a), replace=True)]) for _ in range(1000)]
    return obs, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, len(a)


R = []
def ligne(q, cible, entrees, modele, r):
    if r is None: print(f"   {modele:18s} trop peu de plis"); return
    auc, lo, hi, p, k = r
    R.append({"question": q, "cible": cible, "entrées": entrees, "modèle": modele,
              "AUC": auc, "IC bas": lo, "IC haut": hi, "p (permutation)": p, "plis": k})
    etoile = "  <<<" if p < 0.05 else ""
    print(f"   {modele:18s} AUC = {auc:.3f}  IC95 [{lo:.3f} – {hi:.3f}]  p = {p:.3f}  ({k} plis){etoile}")


# =====================================================================
print("=" * 82)
print("A. PRÉDIRE LA SCHISTOSOMIASE À PARTIR DES VARIABLES BACTÉRIENNES")
print("=" * 82)
for cible, y in [("schistosomiase (positive/négative)", sch),
                 ("charge lourde, parmi les parasités", None)]:
    if y is None:
        m = (sch == 1) & ~np.isnan(oeufs)
        Xb, yy, gg = B[m], lourde[m], grp[m]
    else:
        Xb, yy, gg = B, y, grp
    print(f"\n  cible : {cible}   ({int(yy.sum())}/{len(yy)} positifs)")
    for mod in ["lr", "rf"]:
        ligne("A", cible, "variables bactériennes seules",
              {"lr": "régression log.", "rf": "forêt aléatoire"}[mod],
              test_permutation(Xb, yy, gg, mod))
    Xb2 = np.column_stack([Xb, age[m] if y is None else age, sexe[m] if y is None else sexe])
    ligne("A", cible, "bactéries + âge + sexe", "régression log.",
          test_permutation(Xb2, yy, gg, "lr"))

# =====================================================================
print("\n" + "=" * 82)
print("B. PRÉDIRE LE PORTAGE BACTÉRIEN À PARTIR DU STATUT PARASITAIRE")
print("=" * 82)
sa = (t(d["Staphylococcus aureus"]) == "Positif").astype(int).values
for cible, y in [("culture bactérienne positive", cult), ("portage de S. aureus", sa)]:
    print(f"\n  cible : {cible}   ({int(y.sum())}/{len(y)} positifs)")
    BLOCS = {
        "parasite seul (statut + charge)": np.column_stack([sch, np.nan_to_num(oeufs), lourde]),
        "âge + sexe seuls": np.column_stack([age, sexe]),
        "parasite + âge + sexe": np.column_stack([sch, np.nan_to_num(oeufs), lourde, age, sexe]),
    }
    for nom, X in BLOCS.items():
        ligne("B", cible, nom, "régression log.", test_permutation(X, y, grp, "lr"))

# =====================================================================
print("\n" + "=" * 82)
print("C. ARÊTES INCIDENTES À LA SCHISTOSOMIASE DANS LE GRAPHE APPRIS")
print("=" * 82)
Y = np.column_stack([B, sch, lourde])
NOMS = BACT_NOMS + ["S. haematobium", "charge lourde"]
K = Y.shape[1]
try:
    m = GraphicalLassoCV(alphas=4, max_iter=200).fit(Y + 1e-6 * rng.standard_normal(Y.shape))
    P = m.precision_
except Exception:
    P = np.linalg.pinv(LedoitWolf().fit(Y).covariance_)
D = np.sqrt(np.abs(np.diag(P)))
PC = -P / np.outer(D, D); np.fill_diagonal(PC, 0)
C = np.corrcoef(Y.T); np.fill_diagonal(C, 0)
i_sch, i_ch = NOMS.index("S. haematobium"), NOMS.index("charge lourde")

lignes_c = []
for i_src, nom_src in [(i_sch, "S. haematobium"), (i_ch, "charge lourde")]:
    print(f"\n  arêtes de « {nom_src} » vers chaque variable bactérienne :")
    for k in range(len(BACT_NOMS)):
        ct = pd.crosstab(Y[:, i_src], Y[:, k])
        p = stats.fisher_exact(ct.values)[1] if ct.shape == (2, 2) else np.nan
        print(f"     {BACT_NOMS[k]:22s} corr. simple {C[i_src,k]:+.3f} | "
              f"corr. partielle {PC[i_src,k]:+.3f} | p (Fisher) {p:.3f}")
        lignes_c.append({"source": nom_src, "cible": BACT_NOMS[k],
                         "corrélation simple": C[i_src, k], "corrélation partielle": PC[i_src, k],
                         "p (Fisher)": p})
CC = pd.DataFrame(lignes_c)
from statsmodels.stats.multitest import multipletests
CC["q (BH)"] = multipletests(CC["p (Fisher)"].fillna(1), method="fdr_bh")[1]
CC.to_csv(f"{OUT}/aretes_schisto_bacteries.csv", index=False)

# Le fichier ci-dessus ne contient que les arêtes incidentes à la
# schistosomiase. Pour rendre vérifiable l'affirmation « l'arête la plus forte
# du graphe entier vaut X », on écrit aussi la liste complète des paires.
lignes_t = []
for _i in range(K):
    for _j in range(_i + 1, K):
        lignes_t.append({"source": NOMS[_i], "cible": NOMS[_j],
                         "corrélation simple": C[_i, _j],
                         "corrélation partielle": PC[_i, _j],
                         "incidente à la schistosomiase":
                             int(_i in (i_sch, i_ch) or _j in (i_sch, i_ch))})
TT = (pd.DataFrame(lignes_t)
      .assign(_a=lambda t: t["corrélation partielle"].abs())
      .sort_values("_a", ascending=False).drop(columns="_a"))
TT.to_csv(f"{OUT}/aretes_toutes.csv", index=False)

seuil = 0.05
ret = CC[np.abs(CC["corrélation partielle"]) >= seuil]
print(f"\n  arêtes retenues au seuil |corrélation partielle| ≥ {seuil} : "
      f"{len(ret)} sur {len(CC)}")
if len(ret): print(ret[["source", "cible", "corrélation partielle", "q (BH)"]].round(3).to_string(index=False))
print(f"  arêtes significatives après correction (q < 0,05) : {int((CC['q (BH)']<0.05).sum())}")
_f = TT.iloc[0]
print(f"\n  à titre de comparaison, la plus forte arête du graphe entier : "
      f"{_f['source']} — {_f['cible']} = {_f['corrélation partielle']:+.3f}")

T = pd.DataFrame(R)
T.to_csv(f"{OUT}/trois_questions.csv", index=False)
print("\n" + "=" * 82); print("SYNTHÈSE"); print("=" * 82)
print(T[["question", "cible", "entrées", "modèle", "AUC", "p (permutation)"]].round(3).to_string(index=False))
print(f"\nrésultats significatifs : {int((T['p (permutation)']<0.05).sum())} sur {len(T)}")

# --- figure
fig, ax = plt.subplots(figsize=(11.5, 5.4))
T2 = T.copy(); T2["lab"] = T2.question + " — " + T2.cible + "\n← " + T2["entrées"] + " (" + T2["modèle"] + ")"
T2 = T2.sort_values("AUC")
col = ["#1b7f5e" if p < 0.05 else "#95a3ad" for p in T2["p (permutation)"]]
ax.barh(np.arange(len(T2)), T2.AUC, color=col, height=.62)
ax.hlines(np.arange(len(T2)), T2["IC bas"], T2["IC haut"], color="black", lw=1.1)
ax.axvline(.5, color="black", ls="--", lw=1)
ax.set_yticks(np.arange(len(T2))); ax.set_yticklabels(T2.lab, fontsize=7.2)
ax.set_xlim(.25, 1); ax.set_xlabel("AUC, groupe scolaire laissé de côté")
ax.set_title("Les trois questions séparées\nvert : significatif après permutation intra-groupe",
             loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(f"{OUT}/trois_questions.png", dpi=150, bbox_inches="tight")
print("\nÉcrit : trois_questions.csv, aretes_schisto_bacteries.csv, "
      "aretes_toutes.csv, trois_questions.png")
