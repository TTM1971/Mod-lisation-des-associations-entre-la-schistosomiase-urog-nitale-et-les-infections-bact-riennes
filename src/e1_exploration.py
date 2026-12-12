# -*- coding: utf-8 -*-
"""
e1 — Analyse exploratoire du fichier nettoyé.

Nettoyer un fichier et l'explorer sont deux choses différentes. L'étape 0
corrige les incohérences et trace chaque correction ; celle-ci décrit ce que
contiennent les données une fois corrigées, avant tout modèle.

Elle répond aux questions qu'un lecteur se pose avant de lire un résultat :
combien d'enfants, combien de parasités, comment se répartit la charge, quelles
espèces sont isolées, que disent les antibiogrammes, où sont les valeurs
manquantes et dépendent-elles de quelque chose.

Les trois populations d'analyse y sont définies explicitement, car les
confondre conduirait à comparer des chiffres qui ne sont pas comparables.

Sorties : exploration_populations.csv, exploration_descriptif.csv,
          exploration_especes.csv, exploration_antibiogrammes.csv,
          exploration_manquants.csv, exploration_par_groupe.csv,
          exploration_distributions.png, exploration_manquants.png
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

pd.set_option("display.width", 160)
D = pd.read_excel(SRC, sheet_name="Donnees")
tx = lambda s: s.astype(str).str.strip()

C_AGE, C_SEXE, C_OEUF = "Age (Ans)", "Sexe", "Densité (Nbre Œufs)"
C_SCH, C_CULT, C_GRP = "Infection Schistosoma haematobium", "culture_bacterienne_positive", "Groupe"
ESPECES = ["Acinetobacter", "Aeromonas spp", "Enterobacter spp", "Escherichia coli",
           "Hafnia alvei", "Klebsiella spp", "Proteus spp", "Providencia spp",
           "Pseudomonas spp", "Pantoea spp", "Serratia spp", "Micrococcus spp",
           "Staphylococcus aureus", "Staphylococcus epidermidis",
           "Staphylococcus saprophyticus", "Streptococcus spp"]
DISQUES = [c for c in D.columns if c.startswith(("SA_", "SS_"))]

age = pd.to_numeric(D[C_AGE], errors="coerce")
oeuf = pd.to_numeric(D[C_OEUF], errors="coerce")
sexe = tx(D[C_SEXE]).str.upper().str[0]
sch = tx(D[C_SCH]) == "Positive"
cult = pd.to_numeric(D[C_CULT], errors="coerce")
grp = tx(D[C_GRP])

t = lambda s: print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)

# ------------------------------------------------- 1. les populations ------
t("1. LES TROIS POPULATIONS D'ANALYSE")
P2 = sch
P3 = sch & age.notna() & sexe.isin(["M", "F"]) & oeuf.notna()
pops = pd.DataFrame([
    {"population": "tous les enfants du fichier nettoyé", "effectif": len(D),
     "usage": "description générale, associations"},
    {"population": "positifs à S. haematobium", "effectif": int(P2.sum()),
     "usage": "comparaisons épidémiologiques"},
    {"population": "positifs avec âge, sexe et densité renseignés", "effectif": int(P3.sum()),
     "usage": "tâche de classification du plan, graphe de patients"},
])
print(pops.to_string(index=False))
pops.to_csv(f"{OUT}/exploration_populations.csv", index=False)
print("\n  Ces effectifs portent sur le fichier NETTOYÉ. Le rapport de progression")
print("  décrivait 342 / 265 / 226 sur le fichier d'origine : l'audit a retiré")
print("  dix-huit enregistrements contradictoires, dont seize appartenaient à la")
print("  troisième population. Les deux séries ne sont pas comparables.")

# ------------------------------------------------- 2. descriptif -----------
t("2. DESCRIPTIF DES VARIABLES INDIVIDUELLES")
lignes = []
def decrire(nom, s, unite=""):
    s = pd.Series(s).dropna()
    lignes.append({"variable": nom, "n renseigné": len(s), "manquants": len(D) - len(s),
                   "moyenne": round(float(s.mean()), 2) if len(s) else None,
                   "écart-type": round(float(s.std(ddof=1)), 2) if len(s) > 1 else None,
                   "minimum": float(s.min()) if len(s) else None,
                   "médiane": float(s.median()) if len(s) else None,
                   "maximum": float(s.max()) if len(s) else None, "unité": unite})

decrire("âge", age, "années")
decrire("densité parasitaire", oeuf, "œufs")
decrire("densité, log2(1+œufs)", np.log2(1 + oeuf.dropna()), "log2")
decrire("nombre d'espèces isolées", pd.to_numeric(D["nb_especes_bacteriennes"], errors="coerce"), "espèces")
D1 = pd.DataFrame(lignes)
print(D1.to_string(index=False))

binaires = pd.DataFrame([
    {"variable": "sexe masculin", "positifs": int((sexe == "M").sum()),
     "sur": len(D), "part (%)": round(100 * (sexe == "M").mean(), 1)},
    {"variable": "S. haematobium positif", "positifs": int(sch.sum()),
     "sur": len(D), "part (%)": round(100 * sch.mean(), 1)},
    {"variable": "culture bactérienne positive", "positifs": int(cult.sum()),
     "sur": len(D), "part (%)": round(100 * cult.mean(), 1)},
    {"variable": "culture positive, parmi les parasités", "positifs": int(cult[P2].sum()),
     "sur": int(P2.sum()), "part (%)": round(100 * cult[P2].mean(), 1)},
    {"variable": "culture positive, parmi les non parasités", "positifs": int(cult[~P2].sum()),
     "sur": int((~P2).sum()), "part (%)": round(100 * cult[~P2].mean(), 1)},
    {"variable": "levure isolée", "positifs": int(pd.to_numeric(D["levure_isolee"], errors="coerce").sum()),
     "sur": len(D), "part (%)": round(100 * pd.to_numeric(D["levure_isolee"], errors="coerce").mean(), 1)},
])
print("\n" + binaires.to_string(index=False))
pd.concat([D1, binaires], axis=0, ignore_index=True).to_csv(
    f"{OUT}/exploration_descriptif.csv", index=False)

print(f"\n  Culture positive : {100*cult[P2].mean():.1f} % chez les parasités contre "
      f"{100*cult[~P2].mean():.1f} % chez les non parasités.")
_tab = pd.crosstab(sch, cult.astype(int))
_or, _p = stats.fisher_exact(_tab.values)
print(f"  Test exact de Fisher sur ce tableau 2x2 : p = {_p:.3f} (odds ratio brut {_or:.3f}).")
print("  C'est la première apparition du résultat négatif, avant tout modèle.")

# ------------------------------------------------- 3. espèces --------------
t("3. ESPÈCES BACTÉRIENNES ISOLÉES")
esp = []
for e in ESPECES:
    # Les colonnes d'espèces sont textuelles (« Positif » / « Négatif »), avec
    # des espaces de fin : « Positif » et « Positif  » coexistent dans le
    # fichier. Un to_numeric donnerait silencieusement zéro porteur partout.
    v = (tx(D[e]).str.lower().str.startswith("posi")).astype(int)
    if v.sum() > 0:
        esp.append({"espèce": e, "enfants porteurs": int(v.sum()),
                    "part (%)": round(100 * v.mean(), 1)})
E = pd.DataFrame(esp).sort_values("enfants porteurs", ascending=False)
print(E.to_string(index=False))
E.to_csv(f"{OUT}/exploration_especes.csv", index=False)
print(f"\n  {len(E)} espèces sur {len(ESPECES)} sont effectivement isolées.")
print(f"  Les trois plus fréquentes concentrent "
      f"{100*E['enfants porteurs'].head(3).sum()/max(E['enfants porteurs'].sum(),1):.0f} % des isolements.")

# ------------------------------------------------- 4. antibiogrammes -------
t("4. ANTIBIOGRAMMES : CE QUI EST TESTÉ ET CE QUI RÉSISTE")
atb = []
for d in DISQUES:
    v = tx(D[d])
    lis = v.isin(["S", "I", "R"])
    atb.append({"disque": d, "espèce": "S. aureus" if d.startswith("SA_") else "S. saprophyticus",
                "antibiotique": d.split("_", 1)[1],
                "lectures": int(lis.sum()),
                "S": int((v == "S").sum()), "I": int((v == "I").sum()), "R": int((v == "R").sum()),
                "part résistante (%)": round(100 * (v == "R").sum() / lis.sum(), 1) if lis.sum() else None})
A = pd.DataFrame(atb)
print(A.to_string(index=False))
A.to_csv(f"{OUT}/exploration_antibiogrammes.csv", index=False)
print("\n  La novobiocine (SS_NOV) n'est pas un traitement : c'est le test qui identifie")
print("  S. saprophyticus, intrinsèquement résistant. Une résistance quasi totale y est")
print("  donc attendue, et sert de contrôle de cohérence du fichier.")

# ------------------------------------------------- 5. manquants ------------
t("5. VALEURS MANQUANTES : OÙ, ET DÉPENDENT-ELLES DE QUELQUE CHOSE ?")
man = []
for nom, s in [("âge", age), ("sexe", sexe.where(sexe.isin(["M", "F"]))),
               ("densité parasitaire", oeuf), ("culture bactérienne", cult)]:
    man.append({"variable": nom, "manquants": int(s.isna().sum()),
                "part (%)": round(100 * s.isna().mean(), 1)})
M = pd.DataFrame(man)
print(M.to_string(index=False))

# le point décisif : la densité manquante chez les parasités dépend-elle du groupe ?
sans_densite = P2 & oeuf.isna()
print(f"\n  Parmi les {int(P2.sum())} enfants parasités, {int(sans_densite.sum())} n'ont "
      f"aucune mesure de densité.")
if sans_densite.sum():
    rep = grp[sans_densite].value_counts()
    print("  Leur répartition par groupe :")
    for g, n in rep.items():
        print(f"      {g:5s} {n:3d}  ({100*n/sans_densite.sum():.0f} % des densités manquantes)")
    tab = pd.crosstab(grp[P2], sans_densite[P2])
    if tab.shape[1] == 2 and tab.values.min() >= 0:
        chi2, pchi, ddl, _ = stats.chi2_contingency(tab.values)
        print(f"\n  Test du khi-deux, densité manquante contre groupe : "
              f"chi2 = {chi2:.1f}, ddl = {ddl}, p = {pchi:.2e}")
        print("  La valeur manquante n'est donc PAS aléatoire : elle se concentre dans")
        print("  certains groupes. Ce n'est pas un détail de nettoyage — c'est ce qui")
        print("  exclut de fait ces groupes de la population de modélisation, et qui")
        print("  limite la généralisation de tout modèle entraîné dessus.")
        M = pd.concat([M, pd.DataFrame([{
            "variable": "densité manquante ~ groupe (khi-deux)",
            "manquants": int(sans_densite.sum()),
            "part (%)": round(100 * sans_densite.sum() / P2.sum(), 1)}])], ignore_index=True)
        M["khi2 densité~groupe"] = round(chi2, 1)
        M["p khi2"] = f"{pchi:.2e}"
M.to_csv(f"{OUT}/exploration_manquants.csv", index=False)

# ------------------------------------------------- 6. par groupe -----------
t("6. RÉPARTITION PAR GROUPE")
G = pd.DataFrame({
    "enfants": grp.value_counts(),
    "parasités": grp[P2].value_counts(),
    "culture positive": grp[cult == 1].value_counts(),
    "densité renseignée": grp[P3].value_counts(),
}).fillna(0).astype(int)
G["part parasités (%)"] = (100 * G["parasités"] / G["enfants"]).round(1)
G["part culture + (%)"] = (100 * G["culture positive"] / G["enfants"]).round(1)
G = G.sort_values("enfants", ascending=False)
print(G.to_string())
G.to_csv(f"{OUT}/exploration_par_groupe.csv")
print(f"\n  {len(G)} groupes, de {G['enfants'].min()} à {G['enfants'].max()} enfants.")
print("  L'écart entre groupes sur la part de cultures positives "
      f"({G['part culture + (%)'].min():.0f} % à {G['part culture + (%)'].max():.0f} %) justifie")
print("  de valider par groupe exclu plutôt que par tirage aléatoire : un modèle")
print("  évalué sur des enfants du même groupe que son entraînement serait flatté.")

# ------------------------------------------------- 7. figures --------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4), dpi=160)
ax[0].hist(age.dropna(), bins=range(int(age.min()), int(age.max()) + 2),
           color="#5b8db8", edgecolor="white")
ax[0].set_title("Âge"); ax[0].set_xlabel("années"); ax[0].set_ylabel("enfants")
o = oeuf.dropna()
ax[1].hist(o, bins=30, color="#c08552", edgecolor="white")
ax[1].set_title(f"Densité brute (médiane {o.median():.0f})"); ax[1].set_xlabel("œufs")
ax[2].hist(np.log2(1 + o), bins=25, color="#4a7c4a", edgecolor="white")
ax[2].set_title("Densité, échelle $\\log_2(1+$œufs$)$"); ax[2].set_xlabel("log2")
fig.suptitle("Distributions des variables individuelles — la transformation "
             "logarithmique rend la densité exploitable", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/exploration_distributions.png", bbox_inches="tight",
                                facecolor="white"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
part = (100 * pd.crosstab(grp[P2], sans_densite[P2], normalize="index")).round(1)
col = part[True] if True in part.columns else part.iloc[:, -1] * 0
col = col.sort_values(ascending=False)
ax.bar(col.index.astype(str), col.values, color=["#c0392b" if v > 50 else "#5b8db8" for v in col.values])
ax.set_ylabel("% de densités manquantes"); ax.set_xlabel("groupe")
ax.set_title("La densité manquante n'est pas répartie au hasard entre les groupes")
fig.tight_layout(); fig.savefig(f"{OUT}/exploration_manquants.png", bbox_inches="tight",
                                facecolor="white"); plt.close(fig)

print("\nÉcrit : exploration_populations.csv, exploration_descriptif.csv, "
      "exploration_especes.csv, exploration_antibiogrammes.csv, "
      "exploration_manquants.csv, exploration_par_groupe.csv, "
      "exploration_distributions.png, exploration_manquants.png")
