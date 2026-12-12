# Pipeline d'analyse

**Modélisation par graphes des associations entre la schistosomiase urogénitale
et les infections bactériennes**

Tambat Trésor Mégane — Université du Québec en Outaouais

---

## 1. Ce que fait ce pipeline

Il part du fichier brut `data.xlsx` (342 enfants d'âge scolaire au Cameroun,
examinés pour *Schistosoma haematobium* et mis en culture urinaire) et produit
l'ensemble des tableaux et des figures du rapport final.

Il est organisé en **deux branches** qui répondent à deux questions distinctes :

| Branche | Question | Données |
|---|---|---|
| **A — biologique** | Existe-t-il une association entre le parasite et les bactéries, et les graphes la rendent-ils visible ? | nos 324 enfants |
| **B — méthodologique** | Dans quelles conditions une représentation en graphe apporte-t-elle une information que les modèles classiques ne captent pas ? | nos données + 5 jeux publics |

La branche B est nécessaire parce que la branche A donne un résultat négatif :
sans elle, on ne pourrait pas distinguer « il n'y a pas d'association » de
« la chaîne d'analyse ne sait pas en détecter ».

## 2. Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Cette archive de travail contient les fichiers externes dans `donnees/externes/`,
les données autorisées dans `donnees/brut/` et des CSV historiques dans `sorties/`.
Les données individuelles de santé ne doivent pas être publiées sans autorisation.

## 3. Exécution

```bash
python executer_tout.py --liste         # voir les étapes et leur durée
python executer_tout.py                 # tout (durée variable)
python executer_tout.py --branche A     # branche biologique seule (~19 min, mesuré)
python executer_tout.py --branche B     # branche méthodologique seule (~2 h)
python executer_tout.py --sauter-nettoyage   # repartir du fichier déjà nettoyé
```

Chaque étape est aussi un script autonome :

```bash
cd src && python a3_trois_questions.py
```

L'orchestrateur écrit `sorties/journal_execution.txt` : la sortie complète de
chaque étape, sa durée et son code de retour. Une étape qui échoue
n'interrompt pas les suivantes.

## 4. Arborescence

```
pipeline/
├── config.py              seul endroit où figurent des chemins
├── executer_tout.py       orchestrateur
├── requirements.txt
├── donnees/
│   ├── brut/data.xlsx             fichier d'origine, jamais modifié
│   ├── propre/data_nettoye.xlsx   produit par l'étape 0 (Donnees + Journal)
│   └── externes/                  5 jeux publics
├── src/                   une étape = un fichier
└── sorties/               tous les .csv, .png et le journal d'exécution
```

`config.py` fixe aussi la graine aléatoire (`GRAINE = 42`), le nombre de
permutations (`N_PERM = 99`) et le nombre de répétitions (`N_REP = 10`).
Modifier ces trois valeurs suffit à changer le compromis durée / précision de
tout le pipeline.

### Traçabilité des exécutions

Comparer les dates de modification ne suffit pas : deux fichiers écrits à
quelques minutes d'intervalle peuvent provenir de deux versions du code.

Chaque exécution reçoit donc un **identifiant**, que l'orchestrateur propage à
toutes ses étapes par la variable d'environnement `PIPELINE_RUN_ID`. À sa
fermeture, chaque script inscrit dans `sorties/manifeste_execution.jsonl` les
fichiers qu'il a **réellement créés ou modifiés** — l'état du dossier est
comparé à l'entrée et à la sortie, de sorte qu'un script qui se contente de
lire n'inscrit rien — avec l'empreinte MD5 de son propre code source.

`a6_tableau_definitif.py` et `verifier_livraison.py` autorisent plusieurs
campagnes identifiées, à condition que l'empreinte de CHAQUE fichier, du code
producteur et de la configuration concorde. Un fichier produit avant la
correction du code doit être recalculé, mais pas les autres expériences.

## 5. Les étapes

### Étape 0 — nettoyage

`etape0_nettoyage.py` : 342 lignes brutes → **324 enfants**. Neuf corrections,
chacune consignée avec son motif dans la feuille `Journal` du fichier produit
et dans `sorties/journal_nettoyage.csv`.

La plus lourde est l'étape 5 : le second bloc d'antibiogramme reproduisait le
premier à l'identique (97 cas sur 98) chez des enfants ne portant pas
*S. saprophyticus*. Deux explications restent possibles sans le cahier de
laboratoire (recopie accidentelle dans Excel, ou second panneau appliqué à la
même souche de *S. aureus*) ; dans les deux cas ces résultats portent sur
*S. aureus*, et les attribuer à *S. saprophyticus* serait une erreur. Le
correctif fait passer les antibiogrammes de *S. saprophyticus* de **125 à 30**.
Contrôle indépendant : la résistance à la novobiocine chez *S. saprophyticus*,
qui définit l'espèce, passe de 73,3 % à 96,7 %.

### Étape 0 — nettoyage

| Script | Produit |
|---|---|
| `etape0_nettoyage.py` | `data_nettoye.xlsx` (feuilles Donnees + Journal), `journal_nettoyage.csv`, `controle_novobiocine.csv` — chaque correction consignée avec son motif, plus le contrôle indépendant du correctif le plus lourd |

### Branche A — biologique

| Script | Produit |
|---|---|
| `a1_associations_mesurees.py` | `associations_mesurees.csv`, `graphe_associations.png` — rapports de prévalence (IC de Katz), Fisher exact, rho de Spearman, V de Cramér, correction de Benjamini–Hochberg |
| `a2_graphe_biologique.py` | `graphe_bio_aretes.csv`, `graphe_bio_noeuds.csv`, `graphe_biologique.png` — graphe hétérogène de 397 nœuds et 1470 arêtes, chaque arête portant un statut (**observé**, **supposé**, **hypothèse**) et sa référence |
| `a3_trois_questions.py` | `trois_questions.csv`, `aretes_schisto_bacteries.csv`, `aretes_toutes.csv`, `trois_questions.png` — les trois questions séparées : schistosomiase prédite depuis les bactéries ; portage bactérien prédit depuis le parasite ; arêtes directes dans le graphe |
| `a4_graphe_affections.py` | `graphe_affections_resultats_corrige.csv`, `densite_graphes.csv`, `graphe_affections.png` — graphe d'affections (nœuds = affections, chaque enfant est un signal), corrélation partielle contre co-occurrence |
| `a5_ablation_aretes.py` | `exp2_exp4_global.csv`, `exp2_exp4_parasitaire.csv`, `exp2_tests.csv`, `aretes_schisto_par_pli.csv`, `exp2_exp4.png` — retrait des seules arêtes schistosomiase ↔ bactéries, avec témoin, stabilité sur 10 tirages et les trois incertitudes |
| `a6_tableau_definitif.py` | `resultats_definitifs.csv` — relit toutes les sorties et les réunit en un tableau unique, avec la date de chaque source et un signalement des fichiers périmés |

### Branche B — méthodologique

| Script | Produit |
|---|---|
| `b0_jeux.py` | module de chargement : six jeux ramenés à une classe commune (`X`, `y`, groupes, coordonnées) |
| `b3_signature.py` / `b3b_signature_externes.py` | `signature_nos_donnees.csv`, `signature_tous_jeux.csv` — la même chaîne appliquée à chaque jeu |
| `b1_banc_homophilie.py` | `comparaison_homophilie.csv`, `comparaison_modeles.csv`, `comparaison_tests.csv`, `comparaison_jeux.png` — homophilie de Lim avec permutations intra-groupe, GCN / GAT / GraphSAGE contre modèles classiques |
| `b2_ablation_graphe.py` | `ablation_A.csv`, `ablation_B.csv`, `ablation_tous.csv` — cinq variantes de graphe (réel, appris, aléatoire, permuté, sans arêtes), validation imbriquée avec arrêt précoce |
| `b4_raretee.py` / `b4b_raretee_replique.py` | `raretee_etiquettes.csv`, `raretee_replique.csv` — le graphe aide-t-il quand les étiquettes sont rares ? réplication sur plusieurs tirages de masque |
| `b5_topologie.py` | `topologie_chemins.csv` — inventaire des relations structurelles, topologiques et indirectes |
| `b6_synthese.py` | `synthese_comparaison.csv` — tableau final inter-jeux |

## 6. Garanties méthodologiques

Ces points sont appliqués partout dans le pipeline ; ils expliquent pourquoi
plusieurs résultats intermédiaires ont été revus à la baisse en cours de
projet.

- **Validation par groupe exclu (LOGO).** Un groupe codé entier est retiré
  de l'entraînement à chaque pli. Une validation croisée ordinaire laisse des
  camarades de classe des deux côtés de la séparation et gonfle les scores.
- **Validation imbriquée.** Les hyperparamètres et l'arrêt précoce sont choisis
  sur un groupe d'entraînement mis de côté, jamais sur le groupe de test.
- **Test *t* corrigé de Nadeau–Bengio (2003).** Les plis se recouvrent : un test
  *t* ordinaire déclare significatifs des écarts qui ne le sont pas.
- **Permutations intra-groupe.** Un graphe peut paraître homophile simplement
  parce qu'il relie des enfants du même sexe ou de la même école. Permuter les
  statuts *à l'intérieur* des groupes mesure ce qui reste au-delà.
- **Benjamini–Hochberg** sur toutes les associations testées ensemble.
- **Exclusion des prédictions logiquement déterminées.** Les cinq indicateurs
  de résistance impliquent strictement leur espèce (0 contre-exemple sur 202) :
  les prédire serait une tautologie, elles sont retirées du calcul des scores.
- **Aucune arête construite à partir des étiquettes de test.**
- **Protocole de masquage identique pour le GNN et pour sa référence.** Le GNN
  s'entraîne sur des entrées dont la moitié des affections sont cachées et
  reçoit un canal indiquant lesquelles sont observées. La référence classique
  reçoit exactement le même traitement (dix copies masquées de l'ensemble
  d'entraînement, même indicateur, même critère). Dans la version initiale elle
  s'entraînait sur des lignes complètes et était testée sur des lignes trouées,
  sans pouvoir distinguer « absent » de « caché » : l'écart mesuré mêlait alors
  le gain du graphe et le handicap du protocole.
- **Trois incertitudes rapportées séparément** (`a5`) : variabilité entre
  tirages (stabilité), variabilité entre plis (dépendance au groupe exclu) et
  généralisation (test *t* corrigé de Nadeau–Bengio sur les différences de
  pli). Les dix tirages portent sur les mêmes 324 enfants : un test *t*
  ordinaire sur ces tirages mesure la stabilité, pas la généralisation, et il
  est anti-conservateur pour toute autre question. Les trois figurent dans
  `sorties/exp2_tests.csv`.

## 7. Note sur la borne « aucune arête »

Dans le graphe d'affections (`a4`, `a5`), un nœud masqué a pour seules entrées
`(0, 0)`, identiques pour tous les enfants. Sans arête, l'AUC vaut donc
**exactement 0,500 par construction** : c'est une borne mécanique, pas une
référence équitable. La seule comparaison honnête est la régression logistique
sans graphe, qui est calculée dans les mêmes scripts.

## 8. Limites

- 324 enfants : la puissance statistique est faible. Un résultat non
  significatif n'est pas une absence prouvée.
- La signification des préfixes de code (`A`, `B`, `CA`, `M`…) n'est pas
  documentée. Ils sont traités comme des groupes sans interprétation
  géographique.
- Deux comptages d'œufs sont censurés (`500+`), ramenés à 500, soit une borne
  inférieure.
- Les cinq jeux externes servent à valider la *chaîne d'analyse*, pas à
  confirmer les associations bactériennes observées au Cameroun : aucun d'eux
  ne contient de données bactériologiques.

---

## Avant de lancer : encodage de la console (Windows)

La console Windows écrit par défaut en **cp1252**, qui ne connaît pas les
caractères `↔`, `≥`, `Δ`, `→` ni le signe moins `−`. Ces caractères figurent
dans les messages de presque toutes les étapes. Sans précaution, treize des
dix-sept scripts s'arrêtent sur `UnicodeEncodeError` dès le premier affichage,
parfois **après une demi-heure de calcul déjà effectué**.

`config.py` corrige cela pour toutes les étapes : les flux de sortie sont
reconfigurés en UTF-8 avec `errors="replace"`, et l'orchestrateur transmet
`PYTHONIOENCODING=utf-8:replace` à ses sous-processus. Si votre terminal ne
sait pas dessiner un caractère, il affichera `?` — mais **aucun calcul ne sera
jamais interrompu**.

Pour un affichage correct des accents dans PowerShell, vous pouvez aussi
exécuter une fois :

```powershell
chcp 65001
```

## Vérifier une livraison sans rien calculer

```bash
python verifier_livraison.py
```

Cet audit ne lance aucun entraînement. Il contrôle en quelques secondes que
chaque sortie attendue existe, que chaque fichier est **traçable et intègre**, même si les campagnes sont distinctes, qu'aucune sortie du mode d'essai (`*_smoke_*`) ne traîne
dans le dossier, et que les dix-sept scripts compilent.

## Les deux dossiers de sorties

| Dossier | Contenu |
|---|---|
| `sorties/` | contient les CSV et figures d'anciennes campagnes traçables ; les scripts modifiés doivent produire de nouvelles sorties avant une nouvelle validation |
| `donnees/externes/` | contient les jeux externes et leurs tables annexes, conservés à la demande pour un usage autorisé |

Ne modifiez pas manuellement les CSV ni le manifeste : leurs empreintes
servent à distinguer les campagnes et les résultats effectivement recalculés.

## L'expérience du plan de travail, sous deux protocoles

| Étape | Population | Validation | Conclusion |
|---|---|---|---|
| `h1_experience_initiale.py` | 226 enfants (jeu initial) | croisée stratifiée 5 × 10 | la régression logistique (0,715) devance les trois GNN ; le graphe apporte +0,002 à +0,003 |
| `a7_gnn_patients.py` | 210 enfants (fichier nettoyé) | groupe exclu | la régression logistique (0,668) devance les trois GNN ; aucun écart significatif |

Deux protocoles indépendants, même conclusion. `h1` reproduit le protocole
annoncé au plan ; `a7` le durcit en validant par groupe exclu.

**Attention :** `h1` dispose d'un mode d'essai `--smoke` qui n'entraîne les GNN
que 2 époques sur 1 répétition. Il sert à vérifier que le script s'exécute, et
ses sorties (`h1_smoke_*`) ne sont **pas** des résultats. Le mode par défaut,
sans option, fait 10 répétitions et 70 époques.

## Révision méthodologique — décembre 2026

- **Encodage de groupe hors pli** : les enfants du groupe à encoder ne
  contribuent pas à l'estimation de la prévalence utilisée pour leur
  entraînement. Le groupe exclu reçoit un repli dérivé de l'entraînement.
  La règle est partagée par `b1_banc_homophilie.py` et `b2_ablation_graphe.py`.
- **Référence prédéfinie** : comparaison principale à la régression logistique
  pour `b1` et `b2`. Les « meilleurs » modèles a posteriori et la figure de
  classement demeurent uniquement descriptifs. Dans `b6`, GAT vs RL sert de
  comparaison prédéfinie ; plusieurs comparaisons restent exploratoires.
- **PR ajusté** : `e4_pr_ajuste_groupes.py` produit un rapport de prévalence
  ajusté pour l'âge et le sexe avec covariance sandwich groupée. Avec un faible
  nombre de groupes indépendants, les p et les IC sont exploratoires.
- **Validation** : `verifier_livraison.py` compare le manifeste aux empreintes
  (sorties, code producteur, configuration) sans exiger une seule campagne.
- **Trois protocoles distincts** : transductif = attributs du test visibles
  pour la construction des arêtes mais jamais ses étiquettes ; inductif =
  apprentissage sur les seuls nœuds d'entraînement et connexion des nouveaux
  nœuds selon une règle préétablie ; groupe exclu = ensemble des observations
  d'un groupe écarté de l'ajustement et utilisé uniquement pour évaluer.
- **Données sensibles** : la présence dans ce ZIP ne vaut pas permission de
  publication. Si les observations des enfants ne sont pas expressément
  autorisées pour diffusion, transmettre à l'évaluateur une archive SANS
  `donnees/brut/data.xlsx` et `donnees/propre/data_nettoye.xlsx`.

### Relancer uniquement ce qui a changé

```powershell
python -m unittest discover -s tests -v
python executer_corrections.py
python verifier_livraison.py
```

La première commande vérifie le code. La deuxième recalcule **uniquement**
les bancs `b1` et `b2`, l'analyse PR ajustée `e4`, puis les synthèses
`b6` et `a6` dans cet ordre. `b2` peut être coûteux ; les autres expériences
ne sont pas relancées. Les AUC contenues dans le ZIP au départ sont celles
**d'avant** les corrections, et ne doivent pas être attribuées au code révisé.
Après la réexécution, actualiser les tableaux et les conclusions du rapport.

**Reprise ciblée après interruption** : si `b1` a réussi mais `b2` a échoué,
utiliser `python executer_corrections.py --depuis b2_ablation_graphe.py`
plutôt que de recommencer `b1`. Les fichiers recalculés conservent leurs
identifiants de campagne respectifs.

**Sélection exploratoire** : `b3b_signature_externes.py` et les études de
rareté publient aussi les meilleurs scores observés sur les plis évalués.
Leur classement ne vaut pas sélection confirmatoire et leurs valeurs p
ne doivent pas être interprétées comme des tests corrigés de sélection
multiple. Les comparaisons confirmatoires du banc B utilisent une référence
préspécifiée : régression logistique, et GAT vs RL dans la synthèse.


## Révision méthodologique finale — 9 décembre 2026

- **Référence principale préspécifiée :** régression logistique dans `a7`, `b1` et `b2`. Les meilleurs classements par AUC de test sont seulement exploratoires.
- **Banc `b2` :** après sélection des hyperparamètres sur `i_val`, tous les modèles (classiques et GNN) sont entraînés seulement sur `i_fit`. Il n'y a pas de réentraînement final asymétrique. Le groupe test n'entre dans aucune perte ni sélection de paramètre.
- **Banc `b1` :** les graphes pour l'homophilie globale sont **transductifs et descriptifs**. Les graphes utilisés pour les AUC de validation par groupe sont **construits inductivement par pli** : arêtes train-train indépendantes des attributs test, rattachement des nœuds test uniquement à l'inférence.
- **Expérience `a7` :** graphes k-NN transductifs **sans étiquettes test**, standardisation sur les groupes d'entraînement. Ne pas confondre avec `b1`.
- **Groupes** : `group_edges` ne tronque plus silencieusement les groupes à 400 individus ; une limite explicite peut déclencher une erreur au lieu de produire un graphe tronqué.
- **Parties isolées** : `python executer_tout.py --branche A` ou `--branche B` ne déclenche pas automatiquement `a6_tableau_definitif.py`. Exécuter cette synthèse après les deux branches.
- **Recalcul ciblé** : `python executer_corrections.py` régénère `a7`, `b1`, `b2`, `b6` et `a6`, sans refaire les analyses biologiques précédentes.
- **Données** : l'archive contient les données camerounaises et les fichiers externes CSV. Ne pas la diffuser publiquement sans autorisation de partage des données individuelles relatives aux enfants.
- **Résultats conservés** : les CSV historiques du dossier `sorties` restent présents pour audit, mais leurs empreintes de scripts peuvent être obsolètes après cette révision. Les valeurs recalculées remplacent les anciennes ; exécuter `python verifier_livraison.py` après le recalcul ciblé.


RÉVISION DU PROTOCOLE (9 décembre 2026)
- b2 : modèle classique, GNN et régression avec prévalence de groupe utilisent
  tous i_fit pour ajuster le StandardScaler et pour les étiquettes d'entraînement.
  i_val sert exclusivement au choix des hyperparamètres et à l'arrêt anticipé.
  La variante prévalence de groupe reste une analyse descriptive et l'encodage
  d'entraînement exclut entièrement chaque groupe concerné.
- b2 : pendant l'optimisation GNN, seules les arêtes entre nœuds i_fit sont
  visibles ; le graphe de validation inclut i_fit et i_val et celui de prédiction
  finale inclut les nœuds évalués, dont les étiquettes restent cachées.
- b2 : les graphes spatiaux et k-NN prédictifs sont construits inductivement
  à partir de i_fit, puis les nœuds de validation/test sont rattachés sans
  reconstruire le sous-graphe train. Les graphes aléatoires servent de témoins.
- a7 : standardisation corrigée pour être ajustée sur i_fit, comme les modèles
  classiques (sa construction k-NN reste transductive sur les attributs).
- Les sorties historiques dans sorties/ précèdent ces changements : recalculer
  les cinq étapes de executer_corrections.py avant d'utiliser leurs AUC.
