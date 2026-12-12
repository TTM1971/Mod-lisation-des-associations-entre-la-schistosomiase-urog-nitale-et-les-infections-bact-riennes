"""
Transposition de l'approche « signature » (profilage puis apprentissage interprétable)
sur nos données.

Dans l'étude de référence, chaque prise de sang devient un vecteur de plusieurs centaines
de mesures immunitaires continues (antigènes x isotypes d'anticorps x récepteurs Fc).
Ici, chaque enfant devient un vecteur de tout ce que le fichier contient :
espèces isolées, profil d'antibiogramme, âge, sexe.

Deux cibles, les mêmes que dans l'étude :
  1. diagnostic   : infecté contre non infecté
  2. stade        : charge lourde contre charge légère (analogue de précoce / tardif)

Protocole identique au reste du projet : validation par groupe laissé de côté,
bootstrap de grappes, et test de permutation pour savoir si l'AUC dépasse le hasard.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.simplefilter("ignore")




SEED, N_BOOT, N_PERM = 42, 2000, 150
rng = np.random.default_rng(SEED)

d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()
ESP = [c for c in d.columns if d[c].astype(str).str.strip().isin(["Positif", "Négatif"]).mean() > .8]
ATB = [c for c in d.columns if c.startswith(("SA_", "SS_"))]

# ---- le « vecteur signature » de chaque enfant
blocs, noms = [], []
for c in ESP:
    blocs.append((t(d[c]) == "Positif").astype(float).values); noms.append(f"esp:{c}")
for c in ATB:
    for v in ["S", "I", "R"]:
        col = (t(d[c]) == v).astype(float).values
        if col.sum() >= 5: blocs.append(col); noms.append(f"{c}={v}")
blocs.append(pd.to_numeric(d["Age (Ans)"], errors="coerce").fillna(11).values); noms.append("âge")
blocs.append((t(d.Sexe).str.upper().str[0] == "M").astype(float).values); noms.append("sexe masculin")
X = np.column_stack(blocs)
g = t(d.Groupe).values
print(f"Vecteur signature : {X.shape[1]} dimensions par enfant, {X.shape[0]} enfants")
print(f"  {len(ESP)} espèces, {len(ATB)} disques d'antibiogramme encodés en S/I/R, âge, sexe\n")

sch = (t(d["Infection Schistosoma haematobium"]) == "Positive").astype(int).values
oeufs = pd.to_numeric(d["Densité (Nbre Œufs)"], errors="coerce").values

CIBLES = {
    "Diagnostic : infecté vs non infecté": (sch, np.ones(len(d), bool)),
    "Stade : charge lourde vs légère": ((oeufs >= 50).astype(int), (sch == 1) & ~np.isnan(oeufs)),
}
MODELES = {
    "Régression logistique": lambda: LogisticRegression(max_iter=4000, class_weight="balanced"),
    "Forêt aléatoire": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                random_state=SEED, class_weight="balanced", n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=120, random_state=SEED),
}

def logo(X, y, g, mk):
    """AUC par groupe laissé de côté."""
    out = {}
    for v in pd.unique(g):
        te, tr = np.where(g == v)[0], np.where(g != v)[0]
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2 or len(te) < 8: continue
        sc = StandardScaler().fit(X[tr])
        p = mk().fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        out[v] = roc_auc_score(y[te], p)
    return out

LIGNES = []      # une ligne par (cible, modèle) : ce script ne faisait
                 # qu'afficher ses résultats, ils n'étaient donc pas vérifiables.
for nom_cible, (y, msk) in CIBLES.items():
    Xs, ys, gs = X[msk], y[msk], g[msk]
    print("=" * 76)
    print(f"{nom_cible}   —   n = {len(ys)}, positifs = {int(ys.sum())} ({100*ys.mean():.1f} %)")
    print("=" * 76)
    for nom_mod, mk in MODELES.items():
        aucs = logo(Xs, ys, gs, mk)
        if len(aucs) < 3:
            print(f"  {nom_mod:24s} trop peu de plis")
            LIGNES.append({"Jeu": "nos données", "cible": nom_cible, "modèle": nom_mod,
                           "n": len(ys), "positifs": int(ys.sum()), "plis": len(aucs),
                           "AUC": None, "IC bas": None, "IC haut": None,
                           "p (permutation intra-groupe)": None,
                           "remarque": "trop peu de plis utilisables"})
            continue
        v = np.array(list(aucs.values())); ks = list(aucs)
        boot = [np.mean([aucs[k] for k in rng.choice(ks, len(ks), replace=True)]) for _ in range(N_BOOT)]
        # permutation de la cible À L'INTÉRIEUR des groupes
        nul = []
        for _ in range(N_PERM):
            yp = ys.copy()
            for q in pd.unique(gs):
                m = gs == q; yp[m] = rng.permutation(ys[m])
            a = logo(Xs, yp, gs, mk)
            if a: nul.append(np.mean(list(a.values())))
        p = (np.sum(np.array(nul) >= v.mean()) + 1) / (len(nul) + 1)
        print(f"  {nom_mod:24s} AUC = {v.mean():.3f}  IC95 [{np.percentile(boot,2.5):.3f} – "
              f"{np.percentile(boot,97.5):.3f}]  p (permutation) = {p:.3f}   ({len(aucs)} plis)")
        LIGNES.append({"Jeu": "nos données", "cible": nom_cible, "modèle": nom_mod,
                       "n": len(ys), "positifs": int(ys.sum()), "plis": len(aucs),
                       "AUC": float(v.mean()),
                       "IC bas": float(np.percentile(boot, 2.5)),
                       "IC haut": float(np.percentile(boot, 97.5)),
                       "p (permutation intra-groupe)": float(p),
                       "remarque": ""})
    print()

import os as _os2
_dest = _os2.path.join(OUT, "signature_nos_donnees.csv")
pd.DataFrame(LIGNES).to_csv(_dest, index=False)
print("Écrit :", _os2.path.basename(_dest))
