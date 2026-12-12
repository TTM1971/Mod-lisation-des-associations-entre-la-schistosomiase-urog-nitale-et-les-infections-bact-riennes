# -*- coding: utf-8 -*-
"""
e0 — Le schéma d'architecture du pipeline, dessiné par le pipeline lui-même.

Cette figure était auparavant produite par un outil externe (Mermaid), absent
de la plupart des machines. Elle est maintenant dessinée en Python pur, avec
les seules bibliothèques déjà requises : le schéma du rapport est donc
reproductible partout où le pipeline tourne.

Le contenu n'est pas codé en dur : la liste des étapes et leurs branches sont
lues depuis executer_tout.py. Si une étape est ajoutée au pipeline, la figure
la montre à la prochaine exécution, sans retouche.

Sortie : architecture.png
"""
import os as _os, sys as _sys, re as _re
_RACINE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _RACINE)
from config import OUT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ----- lire les étapes réellement déclarées dans l'orchestrateur -----------
src = open(_os.path.join(_RACINE, "executer_tout.py"), encoding="utf-8").read()
bloc = _re.search(r"ETAPES\s*=\s*\[(.*?)\n\]", src, _re.S).group(1)
etapes = [(m.group(1), m.group(2)) for m in
          _re.finditer(r'\(\s*"([^"]+\.py)"\s*,\s*"(.)"', bloc)]
par_branche = {"0": [], "A": [], "B": [], "Z": []}
for f, b in etapes:
    par_branche.setdefault(b, []).append(f.replace(".py", ""))
print(f"{len(etapes)} étapes lues dans executer_tout.py : "
      + ", ".join(f"{b} = {len(v)}" for b, v in par_branche.items() if v))

BLEU, SABLE, VERT, MAUVE, GRIS = "#e8f0fb", "#fdf0d5", "#e6f2e6", "#f2e6f0", "#eeeeee"
BORD = {BLEU: "#3b6ea5", SABLE: "#c08552", VERT: "#4a7c4a", MAUVE: "#7c4a73", GRIS: "#666666"}

fig, ax = plt.subplots(figsize=(13.5, 10.4), dpi=170)
ax.set_xlim(0, 100); ax.set_ylim(-4, 106); ax.axis("off")


def boite(x, y, w, h, titre, lignes=(), couleur=GRIS, taille=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                facecolor=couleur, edgecolor=BORD[couleur], linewidth=1.1))
    ax.text(x + w / 2, y + h - 2.6, titre, ha="center", va="top",
            fontsize=taille + .7, fontweight="bold", color="#1a1a1a")
    for i, l in enumerate(lignes):
        ax.text(x + w / 2, y + h - 6.0 - i * 3.0, l, ha="center", va="top",
                fontsize=taille - .8, color="#333333")
    return (x + w / 2, y), (x + w / 2, y + h)


def fleche(a, b, style="-|>", couleur="#444444", trait="-", lw=1.3, texte=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13,
                                 color=couleur, linewidth=lw, linestyle=trait,
                                 shrinkA=2, shrinkB=2,
                                 connectionstyle="arc3,rad=0"))
    if texte:
        # décalé AU-DESSUS du trait : centré dessus, la flèche le barrait
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 1.4, texte, fontsize=7,
                color=couleur, ha="center", va="bottom", style="italic")


# --- entrées ---------------------------------------------------------------
brut_b, brut_h = boite(3, 86, 27, 11, "donnees/brut/data.xlsx",
                       ["342 lignes, 2 feuilles", "jamais modifié"], BLEU)
ext_b, ext_h = boite(70, 86, 27, 11, "donnees/externes/",
                     ["5 jeux publics"], BLEU)

# --- socle -----------------------------------------------------------------
cfg_b, cfg_h = boite(36, 86, 28, 11, "config.py",
                     ["chemins · graine 42", "identifiant d'exécution"], SABLE)
orch_b, orch_h = boite(30, 70, 40, 11, "executer_tout.py",
                       [f"{len(etapes)} étapes, une par sous-processus",
                        "journal écrit au fil de l'eau"], SABLE)
net_b, net_h = boite(3, 70, 24, 11, par_branche["0"][0] if par_branche["0"] else "etape0",
                     ["nettoyage tracé"], SABLE)
prop_b, prop_h = boite(3, 55, 24, 10, "data_nettoye.xlsx",
                       ["324 enfants", "+ journal"], SABLE)

# --- branches --------------------------------------------------------------
a = par_branche["A"]
_hA = 9.5 + 3.0 * ((len(a) + 1) // 2)
boite(3, 51 - _hA, 43, _hA, "Branche A — question biologique",
      [" · ".join(a[i:i + 2]) for i in range(0, len(a), 2)], VERT, 8.8)
b = par_branche["B"]
_hB = 9.5 + 3.0 * ((len(b) + 1) // 2)
boite(54, 51 - _hB, 43, _hB, "Branche B — question méthodologique",
      [" · ".join(b[i:i + 2]) for i in range(0, len(b), 2)], MAUVE, 8.8)
_bas = 51 - max(_hA, _hB)

# --- fin de chaîne ---------------------------------------------------------
a6 = par_branche["Z"][0] if par_branche["Z"] else "a6_tableau_definitif"
boite(28, 11, 44, 9, a6, ["relit toutes les sorties · contrôle la provenance"], GRIS)
boite(3, 1.5, 30, 7, "sorties/", ["tableaux .csv · figures .png"], GRIS, 8)
boite(36, 1.5, 28, 7, "manifeste_execution.jsonl", ["identifiant + empreinte"], GRIS, 8)
boite(67, 1.5, 30, 7, "resultats_definitifs.csv", ["synthèse de toutes les étapes"], GRIS, 8)

# --- liens -----------------------------------------------------------------
fleche((16, 86), (16, 81))
fleche((50, 86), (50, 81), trait=":", texte="chemins, graine")
fleche((30, 75.5), (27, 75.5))
fleche((15, 70), (15, 65))
fleche((15, 55), (15, 51))
fleche((70, 73), (88, 73), trait=":", texte="PIPELINE_RUN_ID")
fleche((88, 86), (88, 51))
fleche((27, 60), (63, 60), style="-", couleur="#888888", lw=.9)
fleche((63, 60), (63, 51))
fleche((24, 51 - _hA), (42, 20.5))
fleche((76, 51 - _hB), (58, 20.5))
fleche((42, 11), (18, 8.8))
fleche((50, 11), (50, 8.8))
fleche((58, 11), (82, 8.8))

ax.text(50, 104.5, "Architecture du pipeline et circulation des données",
        ha="center", fontsize=13, fontweight="bold")
ax.text(50, 101.2, "Les entrées ne sont jamais modifiées · config.py est la seule source "
        "de chemins · chaque étape inscrit au manifeste les seuls fichiers qu'elle écrit",
        ha="center", fontsize=8.2, color="#555555", style="italic")

fig.savefig(f"{OUT}/architecture.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Écrit : architecture.png")
