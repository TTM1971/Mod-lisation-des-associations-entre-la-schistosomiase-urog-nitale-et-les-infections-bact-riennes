# -*- coding: utf-8 -*-
"""
Orchestrateur du pipeline.

    python3 executer_tout.py              # tout
    python3 executer_tout.py --branche A  # seulement la branche biologique
    python3 executer_tout.py --branche B  # seulement la branche méthodologique
    python3 executer_tout.py --liste      # affiche les étapes sans rien exécuter

Chaque étape est un script indépendant de src/. L'orchestrateur les lance
dans l'ordre, mesure leur durée et consigne le journal dans
sorties/journal_execution.txt. Une étape qui échoue n'interrompt pas les
suivantes : son erreur est enregistrée et signalée dans le résumé final.
"""
import argparse
import os
import subprocess
import sys
import time

RACINE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(RACINE, "src")
sys.path.insert(0, RACINE)
from config import OUT, SRC, BRUT, RUN_ID  # noqa: E402

# Toutes les étapes de cette exécution partagent le même identifiant : le
# manifeste permet ensuite de vérifier qu'un tableau final ne mélange pas
# deux exécutions (ou deux versions du code).
ENV = dict(os.environ, PIPELINE_RUN_ID=RUN_ID, PYTHONIOENCODING="utf-8:replace")

# (fichier, branche, description, minutes attendues)
ETAPES = [
    ("etape0_nettoyage.py", "0", "Nettoyage : 342 lignes brutes -> 324 enfants vérifiés", 1),

    # L'analyse exploratoire et les premiers modèles, reconstruits sur le
    # fichier nettoyé. Les valeurs diffèrent de celles du rapport de
    # progression, qui portait sur le fichier d'avant audit : ce sont les
    # effectifs qui changent, pas les conclusions.
    ("e1_exploration.py", "A",
     "Analyse exploratoire : populations, distributions, manquants, groupes", 1),
    ("e2_facteurs_ajustes.py", "A",
     "Facteurs ajustés (odds ratios, IC) et les trois interactions du plan", 1),
    ("e3_graphe_patients.py", "A",
     "Graphe k-NN de patients : structure, homophilie, vote des voisins, k", 2),

    # Les deux étapes qui répondent à la question du plan de travail initial,
    # sous deux protocoles différents : h1 reproduit celui du plan (226
    # enfants, validation croisée 5x10), a7 le durcit (210 enfants du fichier
    # nettoyé, validation par groupe exclu). Les deux concluent de même.
    ("h1_experience_initiale.py", "A",
     "Expérience du plan : 226 enfants, RL/RF/MLP et GNN sur les mêmes plis", 8),

    ("a1_associations_mesurees.py", "A", "Associations mesurées (PR, Fisher, Spearman, Cramér, BH)", 1),
    ("a2_graphe_biologique.py", "A", "Graphe biologique observé / supposé / hypothèse", 1),
    ("a3_trois_questions.py", "A", "Trois questions séparées (schisto <- bactéries ; portage <- parasite ; arêtes)", 13),
    ("a4_graphe_affections.py", "A", "Graphe d'affections : corrélation partielle vs co-occurrence", 1),
    ("a5_ablation_aretes.py", "A", "Retrait des arêtes schisto <-> bactéries + stabilité sur 10 tirages", 5),

    ("e4_pr_ajuste_groupes.py", "A", "Prévalence ajustée âge-sexe, variance robuste par groupes", 1),

    ("b3_signature.py", "B", "Signature prédictive sur nos données", 17),
    ("b3b_signature_externes.py", "B", "La même chaîne sur les 5 jeux externes", 11),
    ("b1_banc_homophilie.py", "B", "Homophilie de Lim et GNN vs modèles classiques, 6 jeux", 9),
    ("b2_ablation_graphe.py", "B", "Ablation du graphe : réel / appris / aléatoire / permuté / sans arêtes", 8),
    ("b4_raretee.py", "B", "Rareté des étiquettes : le graphe aide-t-il quand elles manquent ?", 9),
    ("b4b_raretee_replique.py", "B", "Réplication de la rareté sur plusieurs tirages de masque", 25),
    ("b5_topologie.py", "B", "Mesures topologiques des graphes", 2),
    ("b6_synthese.py", "B", "Tableau de synthèse inter-jeux", 1),

    ("a7_gnn_patients.py", "A", "Expérience du plan initial : GNN sur graphe de patients, cible bactérienne", 2),

    ("e0_figure_architecture.py", "Z", "Figure actualisée de l’architecture", 1),
    ("a6_tableau_definitif.py", "Z", "Tableau final vérifié après provenance", 1),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branche", choices=["A", "B"], help="n'exécuter qu'une branche (l'étape 0 est toujours incluse)")
    ap.add_argument("--liste", action="store_true", help="afficher les étapes sans les exécuter")
    ap.add_argument("--sauter-nettoyage", action="store_true",
                    help="réutiliser donnees/propre/data_nettoye.xlsx tel quel")
    a = ap.parse_args()

    # Nettoyage inclus ; consolidation uniquement après les deux branches.
    choix = [e for e in ETAPES if a.branche is None or e[1] in ("0", a.branche)]
    # Ne pas imposer la consolidation de TOUTES les branches lorsqu'une seule
    # branche est demandée sur une installation vierge.
    if a.sauter_nettoyage:
        choix = [e for e in choix if e[1] != "0"]

    if a.liste:
        for f, b, d, m in choix:
            print(f"  [{b}] {f:<32} ~{m:>3} min   {d}")
        print(f"\n  Total estimé : environ {sum(e[3] for e in choix)} minutes.")
        return 0

    if not os.path.exists(BRUT) and not a.sauter_nettoyage:
        print(f"Fichier source introuvable : {BRUT}", file=sys.stderr)
        return 1

    journal = os.path.join(OUT, "journal_execution.txt")
    resultats = []
    t_debut = time.time()

    with open(journal, "w", encoding="utf-8") as jf:
        jf.write(f"Exécution du pipeline — {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        jf.write(f"Identifiant   : {RUN_ID}\n")
        jf.write(f"Source brute  : {BRUT}\nSource propre : {SRC}\nSorties       : {OUT}\n\n")

        for f, b, d, _ in choix:
            chemin = os.path.join(SRC_DIR, f)
            print(f"\n=== [{b}] {f} — {d}", flush=True)
            t0 = time.time()
            # La sortie est recopiée ligne par ligne, et non récupérée à la fin :
            # certaines étapes durent plus d'une heure, et un journal qui ne
            # s'écrit qu'au dernier instant ne permet pas de suivre l'exécution
            # ni de distinguer une étape lente d'une étape bloquée.
            jf.write(f"--- {f} [en cours] démarré à "
                     f"{time.strftime('%H:%M:%S')}\n")
            jf.flush()
            p = subprocess.Popen([sys.executable, "-u", chemin], cwd=SRC_DIR, env=ENV,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1,
                                 # sans quoi la lecture de la sortie d'une étape
                                 # échoue à son tour sur une console en cp1252
                                 encoding="utf-8", errors="replace")
            for ligne in p.stdout:
                jf.write(ligne); jf.flush()
                print(ligne, end="", flush=True)
            p.wait()
            dt = time.time() - t0
            etat = "ok" if p.returncode == 0 else f"ÉCHEC (code {p.returncode})"
            resultats.append((f, etat, dt))
            jf.write(f"--- {f} [{etat}] {dt:.0f} s\n\n")
            jf.flush()

    print("\n" + "=" * 70)
    print("RÉSUMÉ")
    print("=" * 70)
    for f, etat, dt in resultats:
        print(f"  {f:<32} {etat:<20} {dt:6.0f} s")
    echecs = [f for f, e, _ in resultats if e != "ok"]
    print(f"\n  Durée totale : {(time.time() - t_debut) / 60:.0f} min")
    print(f"  Identifiant  : {RUN_ID}")
    print(f"  Journal      : {journal}")
    print(f"  Sorties      : {OUT}")
    if echecs:
        print(f"\n  {len(echecs)} étape(s) en échec : {', '.join(echecs)}")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())
