# -*- coding: utf-8 -*-
"""
Configuration unique du pipeline.

Tous les scripts importent leurs chemins d'ici. Aucun chemin absolu
n'apparaît ailleurs : le dossier « pipeline » peut donc être déplacé
ou recopié tel quel sur une autre machine.
"""
import os
import sys as _sys_io

# ----- portabilité de l'affichage --------------------------------------
# La console Windows écrit par défaut en cp1252, qui ne connaît ni « ↔ », ni
# « ≥ », ni « Δ », ni « → », ni le signe moins « − ». Ces caractères figurent
# dans les messages de presque toutes les étapes : sans ces lignes, treize des
# seize scripts s'arrêtent sur UnicodeEncodeError au premier affichage, parfois
# après une demi-heure de calcul déjà effectué. errors="replace" garantit qu'un
# terminal incapable de représenter un caractère n'interrompt jamais un calcul :
# il affichera un point d'interrogation, ce qui est sans conséquence.
for _flux in (_sys_io.stdout, _sys_io.stderr):
    try:
        _flux.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
# Transmis aux sous-processus lancés par l'orchestrateur.
os.environ.setdefault("PYTHONIOENCODING", "utf-8:replace")

RACINE = os.path.dirname(os.path.abspath(__file__))

# ----- entrées ---------------------------------------------------------
BRUT = os.path.join(RACINE, "donnees", "brut", "data.xlsx")
SRC = os.path.join(RACINE, "donnees", "propre", "data_nettoye.xlsx")
ATT = os.path.join(RACINE, "donnees", "externes")

# ----- sorties ---------------------------------------------------------
# Tous les tableaux (.csv) et toutes les figures (.png) sont écrits ici.
OUT = os.path.join(RACINE, "sorties")
os.makedirs(OUT, exist_ok=True)

# ----- reproductibilité -------------------------------------------------
GRAINE = 42          # graine unique de tout le pipeline
N_PERM = 99          # permutations des tests (plancher de p = 1/100)
N_REP = 10           # répétitions des expériences de stabilité

# ----- traçabilité des exécutions ---------------------------------------
# Comparer les dates de modification ne suffit pas : deux fichiers écrits à
# quelques minutes d'intervalle peuvent provenir de deux versions du code.
# Chaque exécution reçoit donc un identifiant, propagé par l'orchestrateur à
# toutes ses étapes via la variable d'environnement PIPELINE_RUN_ID, et chaque
# fichier produit est inscrit au manifeste avec l'empreinte du script qui l'a
# écrit. a6_tableau_definitif.py refuse alors de mélanger deux exécutions.
import atexit as _atexit
import datetime as _dt
import hashlib as _hashlib
import json as _json
import sys as _sys
import uuid as _uuid

MANIFESTE = os.path.join(OUT, "manifeste_execution.jsonl")

RUN_ID = os.environ.get("PIPELINE_RUN_ID") or (
    _dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + _uuid.uuid4().hex[:6])


def _empreinte(chemin):
    """Condensé du code source, pour distinguer deux versions d'un script."""
    try:
        with open(chemin, "rb") as f:
            return _hashlib.md5(f.read()).hexdigest()[:12]
    except OSError:
        return ""


_SCRIPT = os.path.abspath(_sys.argv[0]) if _sys.argv and _sys.argv[0] else ""
_NOM_SCRIPT = os.path.basename(_SCRIPT) or "interactif"
_EMPREINTE = _empreinte(_SCRIPT) if _SCRIPT else ""

# Les 16 étapes dépendent toutes de ce fichier : une graine ou un chemin
# modifié ici change leurs résultats sans changer leur propre empreinte.
# On l'inscrit donc séparément.
_EMPREINTE_CONFIG = _empreinte(os.path.abspath(__file__))


def _etat_sorties():
    """Empreinte de chaque fichier de OUT, à un instant donné.

    On compare la TAILLE et le CONDENSÉ DU CONTENU, et non la date de
    modification. Le dossier de sorties est un montage réseau, où st_mtime
    n'est pas stable d'une lecture à l'autre : la fraction de seconde
    présente à l'écriture disparaît après un rafraîchissement du cache. Le
    couple (taille, date) changeait donc sans que le fichier ait bougé, et
    un script se voyait attribuer des fichiers écrits par les étapes
    précédentes. Les sorties sont petites : lire leur contenu coûte bien
    moins cher qu'une attribution fausse.

    Le journal d'exécution est exclu : l'orchestrateur y écrit en continu
    pendant que l'étape tourne, donc il change nécessairement.
    """
    e = {}
    exclus = {os.path.basename(MANIFESTE), "journal_execution.txt"}
    try:
        for nom in os.listdir(OUT):
            c = os.path.join(OUT, nom)
            if nom in exclus or not os.path.isfile(c):
                continue
            try:
                with open(c, "rb") as f:
                    e[nom] = (os.path.getsize(c), _hashlib.md5(f.read()).hexdigest())
            except OSError:
                continue            # fichier en cours d'écriture : on l'ignore
    except OSError:
        pass
    return e


_AVANT = _etat_sorties()


# L'orchestrateur importe lui aussi ce fichier. Sans cette exclusion, son
# propre crochet de sortie lui attribuait les quelque quarante fichiers écrits
# par ses étapes filles : il n'en produit aucun, il les lance.
_ORCHESTRATEUR = _NOM_SCRIPT == "executer_tout.py"


@_atexit.register
def _inscrire_au_manifeste():
    if _ORCHESTRATEUR:
        return
    """Inscrit au manifeste les seuls fichiers que CE script a réellement
    créés ou modifiés : on compare l'état de OUT à l'entrée et à la sortie.
    Un script qui se contente de lire n'inscrit donc rien."""
    try:
        apres = _etat_sorties()
        produits = sorted(n for n, v in apres.items() if _AVANT.get(n) != v)
        if not produits:
            return
        with open(MANIFESTE, "a", encoding="utf-8") as f:
            for nom in produits:
                f.write(_json.dumps({
                    "run_id": RUN_ID,
                    "script": _NOM_SCRIPT,
                    "empreinte_code": _EMPREINTE,
                    "empreinte_config": _EMPREINTE_CONFIG,
                    "empreinte_fichier": apres[nom][1],
                    "fichier": nom,
                    "ecrit_le": _dt.datetime.now().isoformat(timespec="seconds"),
                }, ensure_ascii=False) + "\n")
    except Exception:
        pass        # la traçabilité ne doit jamais faire échouer un calcul
