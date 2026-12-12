"""
Nettoyage de data.xlsx et fusion en UNE SEULE feuille de données.
Chaque décision est numérotée, justifiée, et consignée dans la feuille « Journal ».
Le fichier source n'est jamais modifié : tout est reconstruit à chaque exécution.
Construit avec Stéphane, une variable à la fois.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import pandas as pd, numpy as np




ESP = ['Acinetobacter', 'Aeromonas spp', 'Enterobacter spp', 'Escherichia coli', 'Hafnia alvei',
       'Klebsiella spp', 'Proteus spp', 'Providencia spp', 'Pseudomonas spp', 'Pantoea spp',
       'Serratia spp', 'Micrococcus spp', 'Staphylococcus aureus', 'Staphylococcus epidermidis',
       'Staphylococcus saprophyticus', 'Streptococcus spp']
LEVURES = ['Candida albicans', 'Candida spp']
# bloc 1 = S. aureus, bloc 2 = S. saprophyticus (NOV n'existe que dans le bloc 2)
B1 = {'AK': 'SA_AK', 'RIF': 'SA_RIF', 'F': 'SA_F', 'PRL cg': 'SA_PRL', 'OX': 'SA_OX'}
B2 = {'AK.1': 'SS_AK', 'RIF.1': 'SS_RIF', 'NOV': 'SS_NOV', 'F.1': 'SS_F',
      'PRL cg.1': 'SS_PRL', 'OX.1': 'SS_OX'}
JOURNAL = []
def note(e, portee, action, motif): JOURNAL.append(
    {"étape": e, "portée": portee, "action": action, "motif": motif})

I = pd.read_excel(BRUT, sheet_name="Infection"); I.columns = [str(c).strip() for c in I.columns]
A = pd.read_excel(BRUT, sheet_name="Antibiogramme"); A.columns = [str(c).strip() for c in A.columns]
I = I.drop(columns=[c for c in I.columns if c.startswith("Unnamed")], errors="ignore")
I["Code"] = I["Code"].astype(str).str.strip()
A["Code"] = A["Code"].astype(str).str.strip()
txt = lambda s: s.astype(str).str.strip()
pos = lambda s: (txt(s) == "Positif").astype(int)
P, L = I[ESP].apply(pos), I[LEVURES].apply(pos)

# ---------------------------------------------------------------- ÉTAPE 1
# « Infection Bactérienne » valait « Infecté » même sans bactérie, dès qu'une
# LEVURE était isolée (C50, M48, SB38). Le libellé ment sur le contenu.
# Décision (17 nov. 2026) : supprimer, remplacer par deux colonnes à règle écrite.
I["culture_bacterienne_positive"] = (P.sum(axis=1) > 0).astype(int)
I["nb_especes_bacteriennes"] = P.sum(axis=1).astype(int)
I = I.drop(columns=["Infection Bactérienne"])
note(1, "« Infection Bactérienne »", "supprimée",
     "valait « Infecté » pour une levure sans bactérie (C50, M48, SB38)")
note(1, "culture_bacterienne_positive / nb_especes_bacteriennes", "créées",
     "dérivées des 16 colonnes d'espèces ; règle explicite et vérifiable")

# ---------------------------------------------------------------- ÉTAPE 2
# « Infection fongique » n'était cochée que pour Candida albicans : CA299, M48
# et SA70, porteurs de Candida spp, étaient déclarés « Non infecté ».
I["levure_isolee"] = (L.sum(axis=1) > 0).astype(int)
I["espece_levure"] = np.where(pos(I["Candida albicans"]) == 1, "albicans",
                      np.where(pos(I["Candida spp"]) == 1, "non-albicans", ""))
I = I.drop(columns=["Infection fongique"])
note(2, "« Infection fongique »", "supprimée",
     "cochée pour Candida albicans seulement ; 3 porteurs de Candida spp déclarés « Non infecté »")
note(2, "levure_isolee / espece_levure", "créées",
     "5 enfants ont une levure, contre 2 déclarés par l'ancienne colonne")

# ---------------------------------------------------------------- ÉTAPE 3
# Code C58 présent deux fois, statut bactérien contradictoire. Les deux lignes
# sont retirées : choisir l'une reviendrait à inventer un résultat.
for df, nom in ((I, "Infection"), (A, "Antibiogramme")):
    pass
dup = I["Code"].duplicated(keep=False)
if dup.any():
    codes = sorted(set(I.loc[dup, "Code"]))
    note(3, f"code(s) {', '.join(codes)} — {int(dup.sum())} lignes", "supprimées",
         "doublon de code avec statut bactérien contradictoire ; aucune des deux n'étant vérifiable")
    I = I[~dup].reset_index(drop=True)
    A = A[~A["Code"].isin(codes)].reset_index(drop=True)

# ---------------------------------------------------------------- ÉTAPE 4
# Code inversé : « BS35 » (feuille Infection) et « SB35 » (feuille Antibiogramme)
# désignent le même enfant — tous deux porteurs de S. saprophyticus, chacun
# absent de l'autre feuille. Le groupe SB compte 40 enfants, le groupe BS un
# seul : BS35 est la faute de frappe.
# Décision (Stéphane, 17 nov. 2026) : harmoniser sur SB35. Cela supprime du
# même coup le groupe à un seul enfant et rend son antibiogramme accessible.
if (I["Code"] == "BS35").any() and (A["Code"] == "SB35").any() and not (I["Code"] == "SB35").any():
    I.loc[I["Code"] == "BS35", "Code"] = "SB35"
    note(4, "enfant BS35 (feuille Infection)", "renommé SB35",
         "codes inversés : BS35 et SB35 désignent le même enfant, porteur de S. saprophyticus dans les "
         "deux feuilles et absent de l'autre à chaque fois ; supprime le groupe BS à un seul enfant")
# Lignes d'antibiogramme entièrement vides et sans correspondance dans Infection.
vides = A[list(B1) + list(B2)].apply(lambda s: txt(s).isin(["S", "I", "R"])).any(axis=1)
orphelines = (~A["Code"].isin(I["Code"])) & (~vides)
if orphelines.any():
    note(4, f"lignes d'antibiogramme {', '.join(sorted(A.loc[orphelines, 'Code']))}", "ignorées",
         "codes absents de la feuille Infection et lignes entièrement vides : aucune information")

# ---------------------------------------------------------------- ÉTAPE 5
# Le bloc 2 (S. saprophyticus) est la COPIE EXACTE du bloc 1 (S. aureus) chez
# 83 enfants sur 84 qui portent S. aureus sans porter S. saprophyticus
# (seul NOV est inséré au milieu). Chez les 30 vrais porteurs de
# S. saprophyticus, les deux blocs diffèrent toujours : ce sont de vrais
# antibiogrammes. Il s'agit donc d'un copier-coller Excel.
# Décision (17 nov. 2026) : remettre « A » (absent) dans le bloc 2 partout où
# S. saprophyticus est négatif dans la feuille Antibiogramme.
# Pour annuler ce correctif, mettre CORRIGER_COPIE = False.
CORRIGER_COPIE = True
ss_atb = txt(A["Staphylococcus saprophyticus"])
copie = (ss_atb != "Positif") & A[list(B2)].apply(lambda s: txt(s).isin(["S", "I", "R"])).any(axis=1)

# Contrôle indépendant du correctif, cité au chapitre 3 du rapport. La
# novobiocine sert à identifier S. saprophyticus, intrinsèquement résistant :
# si le bloc 2 lui appartenait vraiment, la résistance y serait quasi totale.
# On mesure donc le taux de résistance AVANT le correctif (toutes les lectures
# de NOV) puis APRÈS (les seules lectures conservées, celles des vrais porteurs).
_nov = txt(A["NOV"])
_lis = _nov.isin(["S", "I", "R"])
_apres = _lis & ~copie
_ctrl = []
for _lib, _sel in [("avant correction", _lis), ("après correction", _apres)]:
    _d = int(_sel.sum()); _r = int((_sel & (_nov == "R")).sum())
    _ctrl.append({"étape": _lib, "antibiogrammes NOV lisibles": _d,
                  "résistants": _r,
                  "part résistante (%)": round(100 * _r / _d, 1) if _d else None})

if CORRIGER_COPIE and copie.any():
    A.loc[copie, list(B2)] = "A"
    note(5, f"{int(copie.sum())} lignes, colonnes du bloc S. saprophyticus", "remises à « A »",
         "le bloc 2 reproduit le bloc 1 à l'identique (97 cas sur 98) chez des enfants ne portant pas "
         "S. saprophyticus. Deux explications restent possibles et non départageables sans le cahier de "
         "laboratoire : (A) duplication accidentelle dans Excel ; (B) le bloc 2 est un second panneau "
         "appliqué à la même souche de S. aureus, les en-têtes désignant des panneaux et non des espèces. "
         "Dans les deux cas ces résultats portent sur S. aureus et non sur S. saprophyticus : les attribuer "
         "à S. saprophyticus serait une erreur. Les mesures elles-mêmes restent disponibles dans le bloc SA_*.")

# ---------------------------------------------------------------- ÉTAPE 6
# Fusion en une seule feuille. Les colonnes d'espèces de la feuille
# Antibiogramme ne sont pas reprises : elles font doublon avec celles de la
# feuille Infection, avec lesquelles elles divergent sur 8 enfants. Ces
# divergences sont conservées sous forme d'indicateurs.
A2 = A.rename(columns={**B1, **B2})
A2["desaccord_SA"] = (txt(A["Staphylococcus aureus"]) !=
                      txt(I.set_index("Code").reindex(A["Code"])["Staphylococcus aureus"]).values).astype(int)
A2["desaccord_SS"] = (txt(A["Staphylococcus saprophyticus"]) !=
                      txt(I.set_index("Code").reindex(A["Code"])["Staphylococcus saprophyticus"]).values).astype(int)
D = I.merge(A2[["Code"] + list(B1.values()) + list(B2.values()) + ["desaccord_SA", "desaccord_SS"]],
            on="Code", how="left")

D.insert(1, "Groupe", D["Code"].str.extract(r"^([A-Za-z]+)")[0])
note(6, "colonne « Groupe »", "créée", "préfixe alphabétique du code (A, B, BS, C, CA, CB, E, M, SA, SAX, SB)")
note(6, "feuilles Infection et Antibiogramme", "fusionnées",
     "une ligne par enfant ; disques renommés SA_* (S. aureus) et SS_* (S. saprophyticus)")
note(6, "colonnes d'espèces de la feuille Antibiogramme", "non reprises",
     "doublon de celles de la feuille Infection, divergent sur 8 enfants — écart tracé par desaccord_SA / desaccord_SS")

# ---------------------------------------------------------------- ÉTAPE 7
# Indicateurs de qualité, calculés puis utilisés pour filtrer (étape 7).
atb = list(B1.values()) + list(B2.values())
D["antibiogramme_lu"] = D[atb].apply(lambda s: txt(s).isin(["S", "I", "R"])).any(axis=1).astype(int)
D["antibiogramme_sans_germe"] = ((D.antibiogramme_lu == 1) & (D.nb_especes_bacteriennes == 0)).astype(int)
D["NOV_hors_saprophyticus"] = ((txt(D.SS_NOV).isin(["S", "I", "R"])) &
                               (pos(D["Staphylococcus saprophyticus"]) == 0)).astype(int)

# ---------------------------------------------------------------- ÉTAPE 8
# Suppression des lignes incohérentes, puis des indicateurs devenus inutiles.
# Décision (Stéphane, 17 nov. 2026) : retirer tout enfant dont la ligne est
# contradictoire, plutôt que de la corriger au jugé.
#   - desaccord_SA / desaccord_SS : les deux feuilles d'origine ne s'accordent
#     pas sur l'espèce portée ; impossible de savoir laquelle a raison.
#   - antibiogramme_sans_germe : résistance mesurée sans bactérie isolée.
#   - NOV_hors_saprophyticus : novobiocine lue hors de son espèce cible.
DRAPEAUX = ["desaccord_SA", "desaccord_SS", "antibiogramme_sans_germe", "NOV_hors_saprophyticus"]
mauvais = D[DRAPEAUX].sum(axis=1) > 0
detail = {c: int(D.loc[mauvais, c].sum()) for c in DRAPEAUX}
codes_retires = sorted(D.loc[mauvais, "Code"])
note(8, f"{int(mauvais.sum())} enfants — {', '.join(codes_retires)}", "supprimés",
     "lignes contradictoires : " + " ; ".join(f"{k} = {v}" for k, v in detail.items()) +
     " (un enfant peut cumuler plusieurs motifs)")
D = D[~mauvais].reset_index(drop=True)

D = D.drop(columns=DRAPEAUX + ["antibiogramme_lu"])
note(8, "colonnes desaccord_SA, desaccord_SS, antibiogramme_lu, "
        "antibiogramme_sans_germe, NOV_hors_saprophyticus", "supprimées",
     "devenues inutiles : toutes les lignes qu'elles signalaient ont été retirées")
print(f"Étape 8 : {int(mauvais.sum())} enfants retirés {detail}")
print(f"  codes : {', '.join(codes_retires)}")

# ---------------------------------------------------------------- ÉTAPE 9
# Le bloc 1 n'est pas réservé à S. aureus : chez quelques enfants il porte
# l'antibiogramme d'une AUTRE souche (Pantoea, Aeromonas, S. epidermidis...).
# Ces résultats sont réels mais non attribuables à S. aureus, donc trompeurs
# sous un préfixe SA_.
# Décision (Stéphane, 17 nov. 2026) : vider les colonnes SA_* pour ces enfants.
SAcols = list(B1.values())
mal = (D[SAcols].apply(lambda s: txt(s).isin(["S", "I", "R"])).any(axis=1)) & (pos(D["Staphylococcus aureus"]) == 0)
if mal.any():
    note(9, f"{int(mal.sum())} enfants — {', '.join(sorted(D.loc[mal, 'Code']))}, colonnes SA_*", "vidées",
         "antibiogramme consigné dans le bloc 1 alors que l'enfant ne porte pas S. aureus : la souche "
         "testée est une autre espèce (Pantoea, Aeromonas, S. epidermidis, Enterobacter). Résultats "
         "réels mais non attribuables à S. aureus.")
    D.loc[mal, SAcols] = "A"
    print(f"Étape 9 : SA_* vidées pour {int(mal.sum())} enfants ({', '.join(sorted(D.loc[mal, 'Code']))})")

# ---------------------------------------------------------------- écriture
J = pd.DataFrame(JOURNAL)
with pd.ExcelWriter(SRC, engine="openpyxl") as w:
    D.to_excel(w, sheet_name="Donnees", index=False)
    J.to_excel(w, sheet_name="Journal", index=False)
D.to_csv(_os.path.join(OUT, "data_nettoye.csv"), index=False)
J.to_csv(_os.path.join(OUT, "journal_nettoyage.csv"), index=False)
pd.DataFrame(_ctrl).to_csv(_os.path.join(OUT, "controle_novobiocine.csv"), index=False)

print(f"{len(D)} enfants, {len(D.columns)} colonnes, 1 seule feuille de données.")
print(f"  groupes : {D.Groupe.nunique()} — {D.Groupe.value_counts().to_dict()}")
print(f"  cultures bactériennes positives : {int(D.culture_bacterienne_positive.sum())}")
print(f"  antibiogrammes S. aureus lus      : {int(txt(D.SA_OX).isin(['S','I','R']).sum())}")
print(f"  antibiogrammes S. saprophyticus   : {int(txt(D.SS_OX).isin(['S','I','R']).sum())}"
      f"   (avant correctif : 125)")
print(f"  contrôle : antibiogramme sans germe = "
      f"{int(((D[atb].apply(lambda s: txt(s).isin(['S','I','R'])).any(axis=1)) & (D.nb_especes_bacteriennes == 0)).sum())}"
      f" (doit être 0)")
print("\nÉcrit : data_nettoye.xlsx (Donnees + Journal), data_nettoye.csv, journal_nettoyage.csv, "
      "controle_novobiocine.csv")
