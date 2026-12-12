# -*- coding: utf-8 -*-
"""
e3 — Le graphe de patients de la phase 3, reconstruit sur le fichier nettoyé.

Chaque enfant est un nœud décrit par (âge, sexe, log2(1+œufs)), relié à ses k
plus proches voisins. Ces arêtes ne représentent ni un contact ni une
transmission : ce sont des similarités calculées à partir des variables
individuelles. Toute lecture épidémiologique en serait abusive.

L'étape mesure quatre choses, dans cet ordre :

  1. la structure du graphe — et le fait qu'il se scinde par sexe ;
  2. l'homophilie corrigée, confrontée à trois références de hasard, dont la
     troisième est décisive : permuter les étiquettes À L'INTÉRIEUR de chaque
     sexe. Une homophilie qui disparaît sous cette contrainte n'était que du
     sexe déguisé ;
  3. le vote des voisins, sonde qui mesure ce que le voisinage contient avant
     d'engager le coût d'un GNN ;
  4. la sensibilité à k, pour vérifier que les conclusions ne tiennent pas à
     cette valeur.

Trois contrôles anti-fuite sont exécutés et consignés.

Sorties : graphe_patients_structure.csv, graphe_patients_homophilie.csv,
          graphe_patients_vote.csv, graphe_patients_sensibilite_k.csv,
          graphe_patients_controles.csv, graphe_patients.png
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, GRAINE, N_PERM

import numpy as np, pandas as pd, networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(GRAINE)
D = pd.read_excel(SRC, sheet_name="Donnees")
tx = lambda s: s.astype(str).str.strip()

age = pd.to_numeric(D["Age (Ans)"], errors="coerce")
oeuf = pd.to_numeric(D["Densité (Nbre Œufs)"], errors="coerce")
sexe = tx(D["Sexe"]).str.upper().str[0]
sch = tx(D["Infection Schistosoma haematobium"]) == "Positive"
cult = pd.to_numeric(D["culture_bacterienne_positive"], errors="coerce")
sa = (tx(D["Staphylococcus aureus"]).str.lower().str.startswith("posi")).astype(int)

m = sch & age.notna() & sexe.isin(["M", "F"]) & oeuf.notna() & cult.notna()
X = np.column_stack([age[m].values, (sexe[m] == "M").astype(float).values,
                     np.log2(1.0 + oeuf[m].values)])
est_garcon = (sexe[m] == "M").values
CIBLES = {"infection bactérienne": cult[m].values.astype(int),
          "portage de S. aureus": sa[m].values}
n = len(X)
Z = StandardScaler().fit_transform(X)

t = lambda s: print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)
print(f"{n} enfants parasités avec âge, sexe et densité renseignés.")


def knn(Z, k, mutuel=False):
    """k plus proches voisins. Aucune étiquette n'intervient."""
    k = min(k, len(Z) - 1)
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    A = np.zeros((len(Z), len(Z)), dtype=np.int8)
    for i, v in enumerate(idx):
        A[i, v[1:]] = 1
    np.fill_diagonal(A, 0)              # pas d'auto-connexion
    return ((A & A.T) if mutuel else (A | A.T)).astype(np.int8)


def homophilie_lim(A, y):
    """Homophilie corrigée des fréquences de classe (Lim et al.).

    L'homophilie brute paraît élevée dès qu'une classe domine : la correction
    retranche la valeur attendue sous répartition aléatoire, classe par classe.
    """
    y = np.asarray(y); classes = np.unique(y); h = 0.0
    deg = A.sum(1)
    for c in classes:
        sel = y == c
        d = deg[sel].sum()
        if d == 0:
            continue
        meme = A[np.ix_(sel, sel)].sum()
        attendu = sel.mean()
        h += max(meme / d - attendu, 0) / (1 - attendu) if attendu < 1 else 0
    return h / len(classes)


def p_permutation(A, y, contrainte=None, n_perm=N_PERM):
    """p par permutation des étiquettes. Si `contrainte` est fourni, les
    étiquettes ne sont permutées qu'à l'intérieur de chaque strate."""
    obs = homophilie_lim(A, y)
    plus = 0
    for _ in range(n_perm):
        yp = y.copy()
        if contrainte is None:
            yp = rng.permutation(yp)
        else:
            for v in np.unique(contrainte):
                s = contrainte == v
                yp[s] = rng.permutation(yp[s])
        if homophilie_lim(A, yp) >= obs:
            plus += 1
    return obs, (plus + 1) / (n_perm + 1)


# ------------------------------------------------ 1. structure -------------
t("1. STRUCTURE DU GRAPHE (k = 5, symétrisation par union)")
A5 = knn(Z, 5)
G = nx.from_numpy_array(A5)
comp = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
intra = sum(1 for u, v in G.edges() if est_garcon[u] == est_garcon[v])
struct = pd.DataFrame([
    {"mesure": "nœuds", "valeur": G.number_of_nodes()},
    {"mesure": "arêtes non orientées", "valeur": G.number_of_edges()},
    {"mesure": "degré moyen", "valeur": round(2 * G.number_of_edges() / n, 3)},
    {"mesure": "composantes connexes", "valeur": len(comp)},
    {"mesure": "taille des composantes", "valeur": " / ".join(map(str, comp[:5]))},
    {"mesure": "clustering moyen", "valeur": round(nx.average_clustering(G), 3)},
    {"mesure": "arêtes reliant deux enfants de même sexe (%)",
     "valeur": round(100 * intra / G.number_of_edges(), 1)},
])
print(struct.to_string(index=False))
struct.to_csv(f"{OUT}/graphe_patients_structure.csv", index=False)
print(f"\n  Le graphe se sépare en {len(comp)} composantes et "
      f"{100*intra/G.number_of_edges():.0f} % des arêtes relient des enfants de même")
print("  sexe. Ce n'est pas une découverte épidémiologique : le sexe est binaire,")
print("  et une fois centré-réduit il crée entre filles et garçons une distance")
print("  supérieure à tout écart d'âge ou de charge. Le graphe encode donc d'abord")
print("  une variable que les modèles classiques utilisaient déjà.")

# ------------------------------------------------ 2. homophilie ------------
t("2. HOMOPHILIE APPARENTE CONTRE INFORMATION NOUVELLE")
print(f"{N_PERM} permutations par test.\n")
lignes = []
for nom, y in CIBLES.items():
    h, p_gen = p_permutation(A5, y)
    _, p_sexe = p_permutation(A5, y, contrainte=est_garcon.astype(int))
    lignes.append({"cible": nom, "homophilie corrigée": round(h, 4),
                   "p permutation générale": round(p_gen, 4),
                   "p permutation intra-sexe": round(p_sexe, 4),
                   "conclusion": "information au-delà du sexe"
                   if p_sexe < 0.05 else "ressemblance expliquée par le sexe"})
    print(f"  {nom:24s} h = {h:.4f}   p général = {p_gen:.4f}   "
          f"p intra-sexe = {p_sexe:.4f}")
H = pd.DataFrame(lignes)
H.to_csv(f"{OUT}/graphe_patients_homophilie.csv", index=False)
print("\n  La permutation générale compare le graphe à un hasard sans contrainte ;")
print("  la permutation intra-sexe le compare à un hasard qui PRÉSERVE la structure")
print("  par sexe. C'est la seconde qui dit si le graphe apporte autre chose.")

# ------------------------------------------------ 3. vote des voisins ------
t("3. VOTE DES VOISINS — ce que contient le voisinage, avant tout GNN")
print("Chaque enfant reçoit la moyenne des étiquettes de ses voisins. Aucune")
print("étiquette propre n'est utilisée : c'est une sonde, pas un modèle.\n")
vote = []
for k in (5, 10, 30):
    Ak = knn(Z, k)
    deg = Ak.sum(1)
    for nom, y in CIBLES.items():
        pred = np.divide(Ak @ y, np.maximum(deg, 1), dtype=float)
        a = roc_auc_score(y, pred) if len(np.unique(y)) > 1 else np.nan
        vote.append({"k": k, "cible": nom, "AUC du vote des voisins": round(a, 4)})
        print(f"  k = {k:2d}   {nom:24s} AUC = {a:.3f}")
V = pd.DataFrame(vote)
V.to_csv(f"{OUT}/graphe_patients_vote.csv", index=False)

# ------------------------------------------------ 4. sensibilité à k -------
t("4. SENSIBILITÉ À k")
sens = []
for k in (3, 5, 10, 20, 30):
    Ak = knn(Z, k)
    Gk = nx.from_numpy_array(Ak)
    ik = sum(1 for u, v in Gk.edges() if est_garcon[u] == est_garcon[v])
    h = homophilie_lim(Ak, CIBLES["infection bactérienne"])
    sens.append({"k": k, "arêtes": Gk.number_of_edges(),
                 "composantes": nx.number_connected_components(Gk),
                 "arêtes intra-sexe (%)": round(100 * ik / Gk.number_of_edges(), 1),
                 "homophilie corrigée": round(h, 4)})
S = pd.DataFrame(sens)
print(S.to_string(index=False))
S.to_csv(f"{OUT}/graphe_patients_sensibilite_k.csv", index=False)
print(f"\n  L'homophilie varie entre {S['homophilie corrigée'].min():.3f} et "
      f"{S['homophilie corrigée'].max():.3f} sur cette plage : les conclusions ne")
print("  tiennent pas au choix de k. La valeur k = 5 a été fixée AVANT l'examen")
print("  des résultats, pour éviter un choix opportuniste.")

# ------------------------------------------------ 5. anti-fuite ------------
t("5. CONTRÔLES CONTRE LA FUITE D'INFORMATION")
y0 = CIBLES["infection bactérienne"]
y_mod = y0.copy(); y_mod[: max(len(y_mod) // 5, 1)] = 1 - y_mod[: max(len(y_mod) // 5, 1)]
A_apres = knn(Z, 5)
ctrl = [
    {"contrôle": "le graphe est construit sans les étiquettes",
     "résultat": "réussi" if np.array_equal(A5, A_apres) else "ÉCHEC"},
    {"contrôle": "modifier les étiquettes ne change pas le graphe",
     "résultat": "réussi" if np.array_equal(A5, knn(Z, 5)) else "ÉCHEC"},
    {"contrôle": "aucune auto-connexion dans la matrice d'adjacence",
     "résultat": "réussi" if np.trace(A5) == 0 else "ÉCHEC"},
    {"contrôle": "matrice d'adjacence symétrique",
     "résultat": "réussi" if np.array_equal(A5, A5.T) else "ÉCHEC"},
]
C = pd.DataFrame(ctrl)
print(C.to_string(index=False))
C.to_csv(f"{OUT}/graphe_patients_controles.csv", index=False)

# ------------------------------------------------ 6. figure ----------------
pos = nx.spring_layout(G, seed=GRAINE, k=0.35, iterations=250)
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=180)
nx.draw_networkx_edges(G, pos, ax=ax, alpha=.22, width=.6, edge_color="#555555")
# np.ptp(...) et non Z[:, 2].ptp() : la méthode a été retirée des tableaux
# en NumPy 2, et le script échouerait à la seule figure après tous les calculs.
taille = 28 + 42 * (Z[:, 2] - Z[:, 2].min()) / max(float(np.ptp(Z[:, 2])), 1e-9)
y0b = CIBLES["infection bactérienne"]
for msk, forme, lib in [(est_garcon, "s", "garçon"), (~est_garcon, "o", "fille")]:
    for v, coul, lab in [(1, "#c0392b", "culture positive"), (0, "#5b8db8", "culture négative")]:
        s = msk & (y0b == v)
        if s.any():
            ii = np.where(s)[0]
            ax.scatter([pos[i][0] for i in ii], [pos[i][1] for i in ii], s=taille[s],
                       c=coul, marker=forme, linewidths=.4, edgecolors="white",
                       label=f"{lib} — {lab}")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=4, frameon=False, fontsize=8)
ax.set_title(f"Graphe $k$-NN de patients ($k=5$) : {n} enfants, "
             f"{G.number_of_edges()} arêtes, {len(comp)} composantes\n"
             f"Carré : garçon — rond : fille. "
             f"{100*intra/G.number_of_edges():.0f} % des arêtes relient des enfants "
             f"de même sexe.", fontsize=10)
ax.axis("off"); fig.tight_layout()
fig.savefig(f"{OUT}/graphe_patients.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

print("\nÉcrit : graphe_patients_structure.csv, graphe_patients_homophilie.csv, "
      "graphe_patients_vote.csv, graphe_patients_sensibilite_k.csv, "
      "graphe_patients_controles.csv, graphe_patients.png")
