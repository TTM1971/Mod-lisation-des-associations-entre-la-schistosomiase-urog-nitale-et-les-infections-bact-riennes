"""Inventaire des relations entre entités : structurelles, topologiques, indirectes."""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import pandas as pd, numpy as np, networkx as nx, itertools, warnings
warnings.simplefilter("ignore")

d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()
ESP = [c for c in d.columns if t(d[c]).isin(["Positif", "Négatif"]).mean() > .8]
ATB = [c for c in d.columns if c.startswith(("SA_", "SS_"))]
P = d[ESP].apply(lambda s: (t(s) == "Positif").astype(int))
g = t(d.Groupe).values
n = len(d)

print("="*72); print("1. ENTITÉS"); print("="*72)
print(f"  enfants            {n}")
print(f"  groupes (écoles)   {len(set(g))}")
print(f"  espèces            {len(ESP)}  (dont {int((P.sum()>0).sum())} réellement isolées)")
print(f"  disques            {len(ATB)}  → 6 antibiotiques distincts")
print(f"  parasite           1 (S. haematobium), avec une charge quantitative")

print("\n"+"="*72); print("2. RELATIONS STRUCTURELLES (observées dans le fichier)"); print("="*72)
deg = P.sum(1)
print(f"  enfant —porte→ espèce    {int(P.values.sum())} arêtes | degré : "
      f"{int((deg==0).sum())} à 0, {int((deg==1).sum())} à 1, {int((deg==2).sum())} à 2 | max {int(deg.max())}")
print(f"  enfant —appartient→ groupe  partition stricte, {len(set(g))} blocs de "
      f"{pd.Series(g).value_counts().min()} à {pd.Series(g).value_counts().max()} enfants")
sch = (t(d['Infection Schistosoma haematobium'])=='Positive').astype(int)
print(f"  enfant —porte→ parasite  {int(sch.sum())} arêtes, pondérées par la charge en œufs")
lu = d[ATB].apply(lambda s: t(s).isin(['S','I','R'])).sum()
print(f"  souche —testée→ disque   {int(lu.sum())} arêtes sur {len(ATB)} disques")

print("\n"+"="*72); print("3. TOPOLOGIE DES GRAPHES PROJETÉS"); print("="*72)
# a) co-portage : deux enfants reliés s'ils partagent une espèce
A = (P.values @ P.values.T); np.fill_diagonal(A, 0)
G1 = nx.from_numpy_array((A > 0).astype(int))
cc = sorted(nx.connected_components(G1), key=len, reverse=True)
print(f"  a) co-portage enfant–enfant (partage d'au moins une espèce)")
print(f"       {G1.number_of_edges()} arêtes | {len(cc)} composantes | "
      f"plus grande = {len(cc[0])} enfants | isolés = {sum(1 for c in cc if len(c)==1)}")
print(f"       densité = {nx.density(G1):.4f}")
# b) co-occurrence entre espèces
S = (P.values.T @ P.values); np.fill_diagonal(S, 0)
pairs = [(ESP[i], ESP[j], int(S[i,j])) for i,j in itertools.combinations(range(len(ESP)),2) if S[i,j]>0]
print(f"\n  b) co-occurrence espèce–espèce (chez un même enfant)")
print(f"       {len(pairs)} paires sur {len(ESP)*(len(ESP)-1)//2} possibles")
for a,b,c in sorted(pairs,key=lambda x:-x[2])[:6]:
    print(f"         {a.replace('Staphylococcus','S.'):28s} ↔ {b.replace('Staphylococcus','S.'):28s} {c} enfant(s)")
# c) partition de groupe
print(f"\n  c) même groupe (école)")
print(f"       10 cliques disjointes → {len(set(g))} composantes, AUCUN chemin entre groupes")
print(f"       densité intra-groupe = 1 par construction")
# d) le graphe que nous utilisions
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


X = np.column_stack([pd.to_numeric(d['Age (Ans)'],errors='coerce').fillna(11),
                     (t(d.Sexe).str.upper().str[0]=='M').astype(float)])
Xs = StandardScaler().fit_transform(X)
_, ind = NearestNeighbors(n_neighbors=11).fit(Xs).kneighbors(Xs)
E=set()
for a in range(n):
    for b in [j for j in ind[a] if j!=a][:10]: E.add((min(a,b),max(a,b)))
G2 = nx.Graph(list(E))
sexe = (t(d.Sexe).str.upper().str[0]=='M').values
meme_sexe = np.mean([sexe[u]==sexe[v] for u,v in G2.edges()])
print(f"\n  d) 10 plus proches voisins sur (âge, sexe) — le graphe de nos analyses")
print(f"       {G2.number_of_edges()} arêtes | {nx.number_connected_components(G2)} composantes")
print(f"       {100*meme_sexe:.0f} % des arêtes relient deux enfants de MÊME sexe")

print("\n"+"="*72); print("4. RELATIONS INDIRECTES (chemins de longueur ≥ 2)"); print("="*72)
# Les états étaient écrits à la main et contredisaient les comptes : le chemin
# « enfant → espèce → enfant' » était qualifié de quasi vide avec 4 648 paires,
# tandis que « enfant → groupe → enfant' » était dit riche avec 5 906 — même
# ordre de grandeur. L'état est maintenant déduit de la densité réelle, le
# nombre de paires rapporté au nombre de paires possibles entre enfants.
_n_enf = len(g)
_poss = _n_enf * (_n_enf - 1) // 2          # paires d'enfants possibles

def _etat(n_paires, total=_poss):
    d = n_paires / total if total else 0.0
    return ("dense" if d >= .20 else "modéré" if d >= .05 else
            "clairsemé" if d > 0 else "vide")

_grp = int(sum((pd.Series(g).value_counts() ** 2).values) // 2)
_esp = int(G1.number_of_edges())
chemins = [
 ("enfant → groupe → enfant'", _etat(_grp),
  f"{_grp} paires sur {_poss} possibles ({100*_grp/_poss:.1f} %)"),
 ("enfant → espèce → enfant'", _etat(_esp),
  f"{_esp} paires sur {_poss} possibles ({100*_esp/_poss:.1f} %) ; 12 enfants à 2 espèces"),
 ("espèce → enfant → espèce'", "clairsemé", f"{len(pairs)} paires d'espèces co-occurrentes"),
 ("enfant → souche → mécanisme → classe", "utilisable", "relie oxacilline et pipéracilline par la PLP2a"),
 ("enfant → parasite → ??? → bactérie", "ROMPU", "aucun nœud intermédiaire mesuré (pH, hématurie, immunité)"),
]
for c, etat, note in chemins:
    print(f"  {c:40s} {etat:12s} {note}")

# Ce script n'écrivait aucun fichier : son tableau de méta-chemins, cité au
# rapport, n'existait que dans la sortie console.
import os as _os2, pandas as _pd
_dest = _os2.path.join(OUT, "topologie_chemins.csv")
_pd.DataFrame(chemins, columns=["méta-chemin", "état", "constat"]).to_csv(_dest, index=False)
print("\nÉcrit :", _os2.path.basename(_dest))
