# -*- coding: utf-8 -*-
"""Analyse complémentaire : PR ajusté sur âge et sexe, regroupement explicite.

Poisson modifié à lien log avec matrice de variance sandwich par groupes
indépendants ; lorsque le nombre de groupes est faible, les valeurs p
asymptotiques sont exploratoires, sans interprétation causale.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT
import numpy as np
import pandas as pd
import statsmodels.api as sm


def preparer(d):
    sexe = d["Sexe"].astype("string").str.strip().str.upper()
    statut = d["Infection Schistosoma haematobium"].astype("string").str.strip().str.lower()
    groupe = d["Groupe"].astype("string").str.strip()
    age = pd.to_numeric(d["Age (Ans)"], errors="coerce")
    y = pd.to_numeric(d["culture_bacterienne_positive"], errors="coerce")
    ok = (sexe.isin(["M", "F"]) & statut.isin(["positive", "négative", "negative"])
          & groupe.notna() & (groupe != "") & age.notna() & y.isin([0, 1]))
    t = pd.DataFrame({"culture": y[ok].astype(int),
                      "schisto": (statut[ok] == "positive").astype(int),
                      "age": age[ok].astype(float),
                      "garcon": (sexe[ok] == "M").astype(int),
                      "groupe": groupe[ok].astype(str)})
    return t


def estimation_ajustee(d):
    t = preparer(d)
    ngrp = t.groupe.nunique()
    if ngrp < 2: raise ValueError("Au moins deux groupes indépendants requis")
    X = sm.add_constant(t[["schisto", "age", "garcon"]], has_constant="add")
    # Poisson modifié (Zou) : estimation de PR même lorsque Y est binaire.
    fit = sm.GLM(t.culture, X, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": t.groupe, "use_correction": True})
    ci = fit.conf_int()
    resultats = []
    for var, libelle in [("schisto", "Schistosomiase positive (ajustée âge, sexe)"),
                         ("age", "Âge (+1 année)"), ("garcon", "Sexe masculin (réf. féminin)")]:
        resultats.append({"facteur": libelle,
            "PR ajusté": float(np.exp(fit.params[var])),
            "IC 95% bas": float(np.exp(ci.loc[var, 0])),
            "IC 95% haut": float(np.exp(ci.loc[var, 1])),
            "p": float(fit.pvalues[var]), "n": len(t), "groupes": ngrp,
            "méthode": "Poisson modifié, variance sandwich groupée",
            "statut": "exploratoire : faible nombre de groupes indépendants"})
    return pd.DataFrame(resultats)


if __name__ == "__main__":
    d = pd.read_excel(SRC, sheet_name="Donnees")
    r = estimation_ajustee(d)
    print(r.to_string(index=False))
    r.to_csv(_os.path.join(OUT, "pr_ajuste_groupes.csv"), index=False)
    print("Analyse ajustée enregistrée (inférence exploratoire).")
