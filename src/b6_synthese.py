"""Synthèse comparative : tableau et figure à partir des trois sorties du banc d'essai."""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = pd.read_csv(_os.path.join(OUT, "comparaison_homophilie.csv"))
A = pd.read_csv(_os.path.join(OUT, "comparaison_modeles.csv"))
C = pd.read_csv(_os.path.join(OUT, "comparaison_tests.csv"))
pd.set_option("display.width", 230)

ORDRE = ["ESPEN Nigeria", "ESPEN districts", "Mbita (Kenya)", "Burkina Faso",
         "DDNTD multi-pays", "Nos données"]
ORDRE = [j for j in ORDRE if j in set(A.Jeu)]

# ---------------------------------------------------------------- tableau 1
lig = []
for j in ORDRE:
    a = A[A.Jeu == j]
    cl = a[a.Type == "classique"].sort_values("AUC moyenne", ascending=False).iloc[0]
    gr = a[a.Type == "graphe"].sort_values("AUC moyenne", ascending=False).iloc[0]
    c = C[C.Jeu == j]
    # Test confirmatoire : GAT vs RL, préspécifiés ; le meilleur GNN
    # affiché est un classement exploratoire et n'entre pas dans ce test.
    principal = c[c["Modèle de graphe"] == "GAT"]
    test = principal.iloc[0] if len(principal) else None
    rl = a[a.Modèle == "Régression logistique"].iloc[0]
    hh = H[(H.Jeu == j)]
    hp = hh.loc[hh["Homophilie (Lim)"].idxmax()]
    lig.append({
        "Jeu": j,
        "Meilleur classique": f"{cl.Modèle} ({cl['AUC moyenne']:.3f})",
        "Meilleur graphe": f"{gr.Modèle} ({gr['AUC moyenne']:.3f})",
        "Δ AUC": gr["AUC moyenne"] - cl["AUC moyenne"],
        "Référence prédéfinie": f"Régression logistique ({rl['AUC moyenne']:.3f})",
        "Comparaison confirmatoire": "GAT vs Régression logistique",
        "Δ AUC confirmatoire": test["Δ AUC"] if test is not None else np.nan,
        "p (Nadeau-Bengio)": test.p if test is not None else np.nan,
        "Graphe bat classique": "oui" if (test is not None and test["Δ AUC"] > 0 and test.p < 0.05) else "non",
        "Homophilie max": f"{hp['Homophilie (Lim)']:.3f} ({hp.Graphe.split(',')[0]})",
        "p intra-groupe": hp["p (permutation intra-groupe)"],
    })
T = pd.DataFrame(lig)
T.to_csv(_os.path.join(OUT, "synthese_comparaison.csv"), index=False)
print("\n=== SYNTHÈSE ===")
print(T.round(3).to_string(index=False))

print("\n=== HOMOPHILIE, tous graphes ===")
print(H.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
ax = axes[0]
yy = np.arange(len(ORDRE))
cl = [A[(A.Jeu == j) & (A.Type == "classique")]["AUC moyenne"].max() for j in ORDRE]
gr = [A[(A.Jeu == j) & (A.Type == "graphe")]["AUC moyenne"].max() for j in ORDRE]
ax.barh(yy + 0.2, cl, 0.38, color="#6b7b8c", label="meilleur modèle classique")
ax.barh(yy - 0.2, gr, 0.38, color="#d1495b", label="meilleur modèle de graphe")
ax.axvline(0.5, color="black", ls="--", lw=1)
ax.set_yticks(yy); ax.set_yticklabels(ORDRE, fontsize=9)
ax.set_xlim(0.2, 1.0); ax.set_xlabel("AUC, groupe laissé de côté")
ax.set_title("Pouvoir prédictif : graphes contre classiques", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.invert_yaxis()

ax = axes[1]
for i, j in enumerate(ORDRE):
    h = H[H.Jeu == j]
    for k, (_, r) in enumerate(h.iterrows()):
        sig = r["p (permutation intra-groupe)"] < 0.05
        ax.scatter(r["Homophilie (Lim)"], i + (k - 1) * 0.22,
                   s=70, color="#d1495b" if sig else "#b9c2c9",
                   edgecolors="black" if sig else "none", linewidths=0.7, zorder=3)
ax.set_yticks(range(len(ORDRE))); ax.set_yticklabels(ORDRE, fontsize=9)
ax.set_xlabel("homophilie de Lim")
ax.set_title("Structure du graphe\n(rouge : significative après permutation intra-groupe)",
             loc="left", fontsize=10)
ax.grid(axis="x", alpha=0.25); ax.invert_yaxis()
fig.suptitle("Nos pipelines appliqués à six jeux de données (classements exploratoires)", fontsize=12, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(_os.path.join(OUT, "comparaison_jeux.png"), dpi=150, bbox_inches="tight")
print("\nFigure :", _os.path.join(OUT, "comparaison_jeux.png"))
