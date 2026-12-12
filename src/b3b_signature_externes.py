"""
La même transposition « signature » appliquée aux six jeux de données.

Pour chacun : vecteur de toutes les variables disponibles, trois modèles
interprétables, validation par groupe laissé de côté, intervalle par bootstrap
de grappes, et test de permutation de la cible À L'INTÉRIEUR des groupes.

Le test de permutation répond à la seule question qui compte ici :
le modèle fait-il mieux que le hasard, une fois l'effet de groupe neutralisé ?
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, warnings, time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import b0_jeux as jeux
warnings.simplefilter("ignore")

SEED, N_BOOT, N_PERM, MAX_FOLDS = 42, 1000, 60, 6
rng = np.random.default_rng(SEED)

MODELES = {
    "Régression logistique": lambda: LogisticRegression(max_iter=3000, class_weight="balanced"),
    "Forêt aléatoire": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                random_state=SEED, class_weight="balanced", n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=80, random_state=SEED),
}


def logo(X, y, g, mk, folds):
    out = {}
    for v in folds:
        te, tr = np.where(g == v)[0], np.where(g != v)[0]
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2 or len(te) < 8:
            continue
        sc = StandardScaler().fit(X[tr])
        p = mk().fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        out[v] = roc_auc_score(y[te], p)
    return out


lignes = []
for f in jeux.TOUS:
    j = f()
    if j is None:
        continue
    X, y, g = j.X, j.y, j.g
    folds = list(pd.unique(g))
    if len(folds) > MAX_FOLDS:
        folds = list(rng.choice(folds, MAX_FOLDS, replace=False))
    print(f"\n{'='*78}\n{j.nom}  —  n = {len(y)}, {X.shape[1]} dimensions, "
          f"cible : {j.cible}\n{'='*78}", flush=True)
    for nom, mk in MODELES.items():
        t0 = time.time()
        a = logo(X, y, g, mk, folds)
        if len(a) < 3:
            print(f"  {nom:24s} trop peu de plis"); continue
        ks = list(a); obs = np.mean(list(a.values()))
        boot = [np.mean([a[k] for k in rng.choice(ks, len(ks), replace=True)]) for _ in range(N_BOOT)]
        nul = []
        for _ in range(N_PERM):
            yp = y.copy()
            for q in pd.unique(g):
                m = g == q; yp[m] = rng.permutation(y[m])
            r = logo(X, yp, g, mk, folds)
            if r: nul.append(np.mean(list(r.values())))
        p = (np.sum(np.array(nul) >= obs) + 1) / (len(nul) + 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {nom:24s} AUC = {obs:.3f}  IC95 [{lo:.3f} – {hi:.3f}]  "
              f"p = {p:.3f}  ({len(a)} plis, {time.time()-t0:.0f} s)", flush=True)
        lignes.append({"Jeu": j.nom, "n": len(y), "dimensions": X.shape[1], "Modèle": nom,
                       "AUC": obs, "IC bas": lo, "IC haut": hi, "p (permutation)": p,
                       "plis": len(a), "cible": j.cible})

T = pd.DataFrame(lignes)
T.to_csv(_os.path.join(OUT, "signature_tous_jeux.csv"), index=False)
print("\n" + "=" * 78 + "\nMEILLEUR MODÈLE PAR JEU\n" + "=" * 78)
best = T.loc[T.groupby("Jeu", sort=False).AUC.idxmax()]
print(best[["Jeu", "n", "dimensions", "Modèle", "AUC", "IC bas", "IC haut", "p (permutation)"]
      ].round(3).to_string(index=False))
print("\nJeux où la signature dépasse le hasard (p < 0,05) :",
      ", ".join(best[best["p (permutation)"] < 0.05].Jeu) or "aucun")
