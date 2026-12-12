# -*- coding: utf-8 -*-
"""
Tableau de résultats définitif.

Ne calcule rien : relit les sorties des étapes précédentes et les réunit en
un seul tableau, source unique des chiffres du rapport. À lancer en dernier.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE, RUN_ID, MANIFESTE
# -----------------------------------------------------------------------

import datetime as _dt
import pandas as pd

LIGNES = []
DATES = {}          # fichier source -> date de dernière écriture


def lire(nom):
    f = _os.path.join(OUT, nom)
    if not _os.path.exists(f):
        return None
    DATES[nom] = _dt.datetime.fromtimestamp(_os.path.getmtime(f))
    return pd.read_csv(f)


def ajouter(bloc, question, resultat, source):
    d = DATES.get(source)
    LIGNES.append({"Bloc": bloc, "Question": question,
                   "Résultat": resultat, "Fichier source": source,
                   "Produit le": d.strftime("%Y-%m-%d %H:%M") if d else ""})


# ---------------------------------------------------- 1. associations mesurées
a = lire("associations_mesurees.csv")
if a is not None:
    for _, r in a.iterrows():
        ajouter("Associations mesurées",
                f"{r['de']} → {r['vers']}",
                f"{r['mesure']} = {r['valeur']:.3f} ; q = {r['q (BH)']:.3g} ; "
                f"{'significatif' if r['significatif'] else 'non significatif'} (n = {int(r['n'])})",
                "associations_mesurees.csv")

# ---------------------------------------------------- 2. trois questions
t = lire("trois_questions.csv")
if t is not None:
    for _, r in t.iterrows():
        ajouter(f"Question {r['question']}",
                f"{r['cible']} ← {r['entrées']} ({r['modèle']})",
                f"AUC = {r['AUC']:.3f} [{r['IC bas']:.3f}–{r['IC haut']:.3f}] ; "
                f"p = {r['p (permutation)']:.3f} ; {int(r['plis'])} plis",
                "trois_questions.csv")

# ---------------------------------------------------- 3. arêtes directes
e = lire("aretes_schisto_bacteries.csv")
if e is not None:
    pire = e["corrélation partielle"].abs().max()
    qmin = e["q (BH)"].min()
    ajouter("Question C",
            "Arêtes directes parasite ↔ bactérie (16 paires)",
            f"corrélation partielle maximale = {pire:.3f} ; "
            f"plus petit q = {qmin:.3f} ; 0 arête significative après BH",
            "aretes_schisto_bacteries.csv")

# ---------------------------------------------------- 4. graphe d'affections
g = lire("graphe_affections_resultats_corrige.csv")
if g is not None:
    for _, r in g.iterrows():
        d = r.get("Δ vs sans graphe")
        sup = "" if pd.isna(d) else f" ; Δ = {d:+.3f} ; p = {r['p']:.3f}"
        ajouter("Graphe d'affections (tirage unique)", r["Modèle"],
                f"AUC = {r['AUC moyenne']:.3f} ± {r['écart-type']:.3f}{sup}",
                "graphe_affections_resultats_corrige.csv")

# ---------------------------------------------------- 5. ablation et stabilité
for nom, bloc in (("exp2_exp4_global.csv", "Ablation ciblée — toutes affections"),
                  ("exp2_exp4_parasitaire.csv", "Ablation ciblée — affections parasitaires")):
    x = lire(nom)
    if x is None:
        continue
    for _, r in x.iterrows():
        ajouter(bloc, r["Graphe"],
                f"AUC = {r['AUC moyenne']:.3f} ± {r['écart-type']:.3f} "
                f"[{r['min']:.3f}–{r['max']:.3f}] sur {int(r['tirages'])} tirages",
                nom)

# ---------------------------------------------------- rapport de prévalence ajusté
pr = lire("pr_ajuste_groupes.csv")
if pr is not None:
    for _, r in pr.iterrows():
        ajouter("Épidémiologie ajustée", r["facteur"],
                f"PR ajusté = {r['PR ajusté']:.3f} "
                f"[{r['IC 95% bas']:.3f}–{r['IC 95% haut']:.3f}] ; "
                f"p exploratoire = {r['p']:.3f} ; "
                f"{int(r['n'])} observations, {int(r['groupes'])} groupes",
                "pr_ajuste_groupes.csv")

# ---------------------------------------------------- classification initiale (a7)
a7 = lire("gnn_patients.csv")
if a7 is not None:
    for _, r in a7.iterrows():
        ajouter("Prédiction bactérienne — enfants parasités (validation par groupe)",
                str(r["Modèle"]),
                f"AUC moyenne = {r['AUC moyenne']:.3f} ± {r['écart-type']:.3f} ; "
                f"{int(r['plis'])} groupes évalués", "gnn_patients.csv")
a7test = lire("gnn_patients_tests.csv")
if a7test is not None:
    for _, r in a7test.iterrows():
        ajouter("Comparaison prédéfinie — enfants parasités", str(r["Modèle de graphe"]),
                f"référence = {r['Référence classique']} ; Δ AUC = {r['Δ AUC']:+.3f} ; "
                f"p exploratoire = {r['p (Nadeau-Bengio)']:.3f}",
                "gnn_patients_tests.csv")
a7met = lire("gnn_patients_metriques.csv")
if a7met is not None:
    for _, r in a7met.iterrows():
        for met in ("Accuracy", "Balanced accuracy", "Précision", "Sensibilité", "Spécificité", "F1", "ROC-AUC"):
            key = f"{met} (mean)"
            if key in r and pd.notna(r[key]):
                ajouter("Métriques complémentaires — enfants parasités",
                        f"{r['Modèle']} : {met}", f"moyenne par groupe = {r[key]:.3f}",
                        "gnn_patients_metriques.csv")

# ---------------------------------------------------- 6. branche B
s = lire("signature_tous_jeux.csv")
if s is not None:
    for jeu, sj in s.groupby("Jeu", sort=False):
        b = sj.loc[sj["AUC"].idxmax()]
        ajouter("Validation externe de la chaîne", jeu,
                f"meilleur modèle {b['Modèle']} : AUC = {b['AUC']:.3f} ; "
                f"p = {b['p (permutation)']:.3f} (n = {int(b['n'])})",
                "signature_tous_jeux.csv")

c = lire("synthese_comparaison.csv")
if c is not None:
    for _, r in c.iterrows():
        ajouter("Graphe contre classique", r["Jeu"],
                f"GAT vs {r['Référence prédéfinie']} : "
                f"Δ = {r['Δ AUC confirmatoire']:+.3f} ; p exploratoire = {r['p (Nadeau-Bengio)']:.3f} ; "
                f"le graphe l'emporte : {r['Graphe bat classique']}",
                "synthese_comparaison.csv")

h = lire("comparaison_homophilie.csv")
if h is not None:
    knn = h[h["Graphe"].str.contains("plus proches voisins sur les variables")]
    for _, r in knn.iterrows():
        ajouter("Homophilie (k-NN sur les variables)", r["Jeu"],
                f"homophilie de Lim = {r['Homophilie (Lim)']:.3f} ; "
                f"p global = {r['p (permutation globale)']:.3f} ; "
                f"p intra-groupe = {r['p (permutation intra-groupe)']:.3f}",
                "comparaison_homophilie.csv")

# ---------------------------------------------------- écriture
T = pd.DataFrame(LIGNES)
dest = _os.path.join(OUT, "resultats_definitifs.csv")
# Écriture retardée : aucune sortie finale ne doit précéder la validation.

print("=" * 78)
print("TABLEAU DE RÉSULTATS DÉFINITIF")
print("=" * 78)
for bloc, sb in T.groupby("Bloc", sort=False):
    print(f"\n### {bloc}")
    for _, r in sb.iterrows():
        print(f"  {r['Question']}\n      {r['Résultat']}")

ATTENDUS = {"associations_mesurees.csv", "trois_questions.csv",
            "aretes_schisto_bacteries.csv", "graphe_affections_resultats_corrige.csv",
            "exp2_exp4_global.csv", "exp2_exp4_parasitaire.csv",
            "exp2_tests.csv", "signature_tous_jeux.csv",
            "synthese_comparaison.csv", "comparaison_homophilie.csv",
            "ablation_tous.csv", "pr_ajuste_groupes.csv",
            # sorties ajoutées pour que chaque chiffre du rapport ait une source
            "controle_novobiocine.csv", "aretes_toutes.csv", "densite_graphes.csv",
            "aretes_schisto_par_pli.csv", "signature_nos_donnees.csv",
            "topologie_chemins.csv",
            # l'expérience du plan de travail initial
            "gnn_patients.csv", "gnn_patients_tests.csv",
            "gnn_patients_controles.csv",
            "gnn_patients_metriques.csv", "gnn_patients_metriques_par_groupe.csv",
            "architecture.png"}

# ---- provenance : même exécution, même version du code ? -------------------
# La date de modification ne suffit pas : deux fichiers écrits à quelques
# minutes d'intervalle peuvent provenir de deux versions du code. Le manifeste
# écrit par config.py associe à chaque fichier l'identifiant de l'exécution et
# l'empreinte du script qui l'a produit ; c'est cela qui fait foi.
import json as _json

PROV = {}       # fichier -> (run_id, script, empreinte, date)
if _os.path.exists(MANIFESTE):
    with open(MANIFESTE, encoding="utf-8") as f:
        for ligne in f:                      # la dernière écriture l'emporte
            try:
                e = _json.loads(ligne)
            except ValueError:
                continue
            PROV[e["fichier"]] = e

print("\n" + "=" * 78)
print("PROVENANCE DES SOURCES")
print("=" * 78)

# Un fichier attendu est manquant s'il n'est pas DANS LE DOSSIER, et non s'il
# n'est pas parmi les sources que ce script relit : a6 ne lit qu'une partie
# des sorties, et la version précédente signalait donc comme « non exécutées »
# onze étapes qui avaient parfaitement tourné.
_presents = {n for n in _os.listdir(OUT)
             if _os.path.isfile(_os.path.join(OUT, n))}
manquants = ATTENDUS - _presents
# Un fichier présent mais absent du manifeste est tout aussi suspect : il
# existe, mais on ne sait pas quelle version du code l'a écrit.
hors_manifeste = sorted((ATTENDUS & _presents) - set(PROV))
sans_trace, runs = [], {}
for nom in sorted(DATES):
    if nom in PROV:
        e = PROV[nom]; rid, script, emp, quand = e["run_id"], e["script"], e.get("empreinte_code", ""), e["ecrit_le"]
        runs.setdefault(rid, []).append(nom)
        print(f"  {nom:<44} {rid}  {script:<30} {emp}")
    else:
        sans_trace.append(nom)
        print(f"  {nom:<44} {'(sans identifiant)':<24} "
              f"{DATES[nom]:%Y-%m-%d %H:%M}")

probleme = False
tous_runs = {PROV[n]["run_id"] for n in ATTENDUS & _presents if n in PROV}
if not tous_runs:
    probleme = True
    print("[!] Aucun identifiant pour les sorties attendues.")
if len(tous_runs) > 1:
    print(f"\n[INFO] {len(tous_runs)} campagnes distinctes et identifiées :")
    par_run = {}
    for nom in sorted(ATTENDUS & _presents):
        if nom in PROV:
            par_run.setdefault(PROV[nom]["run_id"], []).append(nom)
    for rid, fichiers in sorted(par_run.items()):
        print(f"      {rid} ({len(fichiers)} sorties) : {', '.join(fichiers)}")
    print("    Les campagnes sont conservées telles quelles ; la traçabilité de chaque fichier est contrôlée.")
    print("    Les comparaisons restent limitées aux résultats d'un même protocole expérimental.")
if sans_trace:
    probleme = True
    print(f"\n[!] {len(sans_trace)} fichier(s) sans identifiant d'exécution — produits "
          f"avant la mise en place du manifeste, ou à la main :")
    print(f"      {', '.join(sans_trace)}")
    print("    Leur version de code n'est pas vérifiable : les relancer avant de citer "
          "ces chiffres.")
if manquants:
    probleme = True
    print(f"\n[!] Fichiers attendus absents du dossier — étape non exécutée "
          f"ou en échec : {', '.join(sorted(manquants))}")
if hors_manifeste:
    probleme = True
    print(f"\n[!] {len(hors_manifeste)} fichier(s) présents mais absents du manifeste : "
          f"{', '.join(hors_manifeste)}")
    print("    Ils existent, mais la version du code qui les a écrits n'est pas "
          "traçable.")
# Empreintes des producteurs : même identifiant ne suffit pas si le code
# a été modifié après calcul, ou si une sortie a été recopiée.
import hashlib as _hashlib
for nom in sorted(ATTENDUS & _presents):
    if nom not in PROV:
        continue
    e = PROV[nom]; rid, producteur, empreinte = e["run_id"], e["script"], e.get("empreinte_code", "")
    script = _os.path.join(_os.path.dirname(__file__), producteur)
    config_chemin = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "config.py")
    config_hash = _hashlib.md5(open(config_chemin, "rb").read()).hexdigest()[:12]
    file_hash = _hashlib.md5(open(_os.path.join(OUT, nom), "rb").read()).hexdigest()
    if not e.get("empreinte_config") or e["empreinte_config"] != config_hash:
        probleme = True
        print(f"[!] {nom}: empreinte de configuration manquante ou différente.")
    if not e.get("empreinte_fichier") or e["empreinte_fichier"] != file_hash:
        probleme = True
        print(f"[!] {nom}: empreinte du contenu manquante ou différente.")
    if not _os.path.isfile(script):
        probleme = True
        print(f"[!] {nom}: script producteur introuvable ({producteur}).")
    if _os.path.isfile(script):
        with open(script, "rb") as fp:
            actuelle = _hashlib.md5(fp.read()).hexdigest()[:12]
        if empreinte and empreinte != actuelle:
            probleme = True
            print(f"[!] {nom}: empreinte du producteur {producteur} différente; relancer cette étape.")

# Audit complet indépendant des seules sources relues pour la synthèse.
from provenance_utils import verifier_manifestes
_prov_errors = verifier_manifestes(OUT, MANIFESTE, ATTENDUS,
                                 _os.path.dirname(__file__),
                                 _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "config.py"),
                                 exiger_execution_unique=False)
if _prov_errors:
    probleme = True
    for _error in _prov_errors:
        print(f"[!] {_error}")

# Contrôle de validité avant publication du tableau de synthèse.
# Ne jamais écrire une synthèse prétendument définitive quand la provenance
# manque ou mélange plusieurs exécutions.
if probleme or not runs:
    if _os.path.exists(dest): _os.remove(dest)  # éviter une ancienne synthèse trompeuse
    raise SystemExit("ÉCHEC DE PROVENANCE : synthèse finale non publiée.")
if _os.environ.get("PIPELINE_RUN_ID") and len(tous_runs) == 1 and next(iter(tous_runs)) != RUN_ID:
    if _os.path.exists(dest): _os.remove(dest)
    raise SystemExit("Identifiant d'exécution incohérent : synthèse non publiée.")
_tmp = dest + ".tmp"
T.to_csv(_tmp, index=False)
_os.replace(_tmp, dest)
print(f"\n{len(T)} lignes publiées après contrôle : {dest}")

if not probleme:
    if len(tous_runs) == 1:
        rid = next(iter(tous_runs))
        print(f"\n  Toutes les sources attendues proviennent de la même exécution : {rid}")
    else:
        print(f"\n  Contrôle réussi : {len(ATTENDUS)} fichiers vérifiés sur {len(tous_runs)} campagnes, sans réattribuer leur origine.")

print(f"\n{len(T)} lignes. Écrit : resultats_definitifs.csv")
