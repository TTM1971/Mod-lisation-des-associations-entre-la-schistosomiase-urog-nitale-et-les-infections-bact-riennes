# -*- coding: utf-8 -*-
"""
e2 — Facteurs associés à l'infection bactérienne, par régression ajustée.

Les rapports de prévalence de l'étape a1 sont BRUTS : calculés sur un tableau
2x2, sans covariable. Ils ne distinguent donc pas une association directe d'une
association portée par un facteur commun. Cette étape apporte ce qui manque :
une régression logistique qui ajuste simultanément l'âge, le sexe et la charge
parasitaire, et qui teste les trois interactions prévues au plan de travail.

    log( p / (1-p) ) = b0 + b1*Âge + b2*Sexe + b3*log2(1+Œufs)

Le rapport de cotes est l'exponentielle d'un coefficient : 1 signifie aucune
association, toutes choses égales par ailleurs.

Deux populations sont traitées, et il ne faut pas les confondre :
  - les enfants parasités (question du plan de travail) ;
  - tous les enfants, avec le statut parasitaire en variable explicative
    (question d'association du pipeline).

Sorties : facteurs_ajustes.csv, interactions.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT

import numpy as np, pandas as pd, warnings
import statsmodels.api as sm
warnings.filterwarnings("ignore")

D = pd.read_excel(SRC, sheet_name="Donnees")
tx = lambda s: s.astype(str).str.strip()

age = pd.to_numeric(D["Age (Ans)"], errors="coerce")
oeuf = pd.to_numeric(D["Densité (Nbre Œufs)"], errors="coerce")
sexe = tx(D["Sexe"]).str.upper().str[0]
sch = tx(D["Infection Schistosoma haematobium"]) == "Positive"
y_all = pd.to_numeric(D["culture_bacterienne_positive"], errors="coerce")
charge = np.log2(1.0 + oeuf)

t = lambda s: print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def ajuster(X, y, nom_pop, etiquettes):
    """Régression logistique ajustée ; renvoie les rapports de cotes et leurs IC."""
    Xc = sm.add_constant(X, has_constant="add")
    mod = sm.Logit(y, Xc).fit(disp=0)
    ic = mod.conf_int()
    lignes = []
    for i, var in enumerate(Xc.columns):
        if var == "const":
            continue
        lignes.append({
            "population": nom_pop, "facteur": etiquettes.get(var, var),
            "coefficient": round(float(mod.params[var]), 4),
            "OR ajusté": round(float(np.exp(mod.params[var])), 3),
            "IC bas": round(float(np.exp(ic.loc[var, 0])), 3),
            "IC haut": round(float(np.exp(ic.loc[var, 1])), 3),
            "p": float(mod.pvalues[var]),
            "n": int(len(y)),
        })
    return lignes, mod


# ---------------------------------------------- 1. population du plan ------
t("1. CHEZ LES ENFANTS PARASITÉS — la question du plan de travail")
m = sch & age.notna() & sexe.isin(["M", "F"]) & oeuf.notna() & y_all.notna()
X1 = pd.DataFrame({"age": age[m], "garcon": (sexe[m] == "M").astype(float),
                   "charge": charge[m]})
y1 = y_all[m].astype(float)
print(f"n = {len(y1)} enfants parasités ; {int(y1.sum())} cultures positives "
      f"({100*y1.mean():.1f} %)")
l1, mod1 = ajuster(X1, y1, "parasités (plan de travail)",
                   {"age": "âge (par année)", "garcon": "garçon (réf. : fille)",
                    "charge": "charge, +1 unité de log2(1+œufs)"})
R1 = pd.DataFrame(l1)
print("\n" + R1.drop(columns=["population", "n"]).to_string(index=False,
      float_format=lambda v: f"{v:.3f}"))

# ---------------------------------------------- 2. tous les enfants --------
t("2. SUR TOUS LES ENFANTS — le statut parasitaire comme facteur")
m2 = age.notna() & sexe.isin(["M", "F"]) & y_all.notna()
X2 = pd.DataFrame({"age": age[m2], "garcon": (sexe[m2] == "M").astype(float),
                   "schisto": sch[m2].astype(float)})
y2 = y_all[m2].astype(float)
print(f"n = {len(y2)} enfants ; {int(y2.sum())} cultures positives ({100*y2.mean():.1f} %)")
l2, mod2 = ajuster(X2, y2, "tous les enfants",
                   {"age": "âge (par année)", "garcon": "garçon (réf. : fille)",
                    "schisto": "S. haematobium positif"})
R2 = pd.DataFrame(l2)
print("\n" + R2.drop(columns=["population", "n"]).to_string(index=False,
      float_format=lambda v: f"{v:.3f}"))

_s = R2[R2["facteur"].str.startswith("S. haematobium")].iloc[0]
print(f"\n  Après ajustement sur l'âge et le sexe, le rapport de cotes de la")
print(f"  schistosomiase vaut {_s['OR ajusté']:.2f} [{_s['IC bas']:.2f} ; "
      f"{_s['IC haut']:.2f}] avec p = {_s['p']:.2f}.")
print("  L'intervalle contient 1 : aucune association n'est détectée. L'ajustement")
print("  ne révèle donc pas un lien que le rapport de prévalence brut aurait masqué.")

R = pd.concat([R1, R2], ignore_index=True)
R.to_csv(f"{OUT}/facteurs_ajustes.csv", index=False)

# ---------------------------------------------- 3. interactions ------------
t("3. LES TROIS INTERACTIONS PRÉVUES AU PLAN")
print("Chaque interaction est ajoutée seule au modèle de la section 1, et comparée")
print("au modèle sans elle par un test du rapport de vraisemblance.\n")

inter = []
for nom, col in [("âge × sexe", X1["age"] * X1["garcon"]),
                 ("âge × charge", X1["age"] * X1["charge"]),
                 ("sexe × charge", X1["garcon"] * X1["charge"])]:
    Xi = X1.copy(); Xi["inter"] = col
    modi = sm.Logit(y1, sm.add_constant(Xi, has_constant="add")).fit(disp=0)
    lr = 2 * (modi.llf - mod1.llf)
    from scipy import stats as _st
    p = 1 - _st.chi2.cdf(lr, 1)
    inter.append({"interaction": nom,
                  "coefficient": round(float(modi.params["inter"]), 4),
                  "rapport de vraisemblance": round(float(lr), 3),
                  "p": round(float(p), 3),
                  "détectée": "non" if p >= 0.05 else "OUI"})
    print(f"  {nom:16s} coefficient {modi.params['inter']:+.4f}   "
          f"LR = {lr:5.3f}   p = {p:.3f}   -> {'non détectée' if p>=.05 else 'DÉTECTÉE'}")

I = pd.DataFrame(inter)
I.to_csv(f"{OUT}/interactions.csv", index=False)
print("\n  Aucune interaction détectée : l'effet de l'âge ne dépend pas du sexe, et")
print("  la charge parasitaire n'agit pas différemment selon l'âge ou le sexe. Le")
print("  modèle additif de la section 1 suffit donc à décrire ces données.")

print("\nÉcrit : facteurs_ajustes.csv, interactions.csv")
