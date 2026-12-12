"""
Graphe biologique hétérogène du jeu de données.

PRINCIPE CENTRAL : chaque arête porte un STATUT, et ce statut n'est jamais
implicite.
    observé  — mesuré dans le fichier, vérifiable ligne à ligne
    supposé  — issu de la littérature ou d'un caractère d'espèce de référence,
               non mesuré sur ces souches ; chaque arête porte sa source
    hypothèse — chaînon que personne n'a mesuré chez l'humain, conservé dans le
               graphe PARCE QU'il manque, et marqué comme tel

Les arêtes « hypothèse » ne doivent jamais servir à entraîner un modèle qui
prétendrait ensuite les découvrir : ce serait circulaire. Elles sont là pour
montrer où la chaîne se rompt.
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import pandas as pd, numpy as np, networkx as nx, warnings, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.simplefilter("ignore")




d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()
ESP = [c for c in d.columns if t(d[c]).isin(["Positif", "Négatif"]).mean() > .8]
BACT = [c for c in ESP if "Candida" not in c]
ATB = [c for c in d.columns if c.startswith(("SA_", "SS_"))]

G = nx.MultiDiGraph()
ARETES = []


def noeud(nid, typ, label=None):
    if nid not in G: G.add_node(nid, type=typ, label=label or nid.split(":", 1)[-1])


def arete(a, b, rel, statut, source=""):
    G.add_edge(a, b, rel=rel, statut=statut, source=source)
    ARETES.append({"source_noeud": a, "cible_noeud": b, "relation": rel,
                   "statut": statut, "référence": source})


# =====================================================================
# NIVEAU 1 — ce qui est OBSERVÉ dans le fichier
# =====================================================================
FICHIER = "Mesuré dans data_nettoye.xlsx"

for _, r in d.iterrows():
    e = f"enfant:{str(r['Code']).strip()}"
    noeud(e, "enfant")
    noeud(f"groupe:{str(r['Groupe']).strip()}", "groupe")
    arete(e, f"groupe:{str(r['Groupe']).strip()}", "scolarisé dans", "observé", FICHIER)

    # statut parasitaire, avec sa charge
    if str(r["Infection Schistosoma haematobium"]).strip() == "Positive":
        noeud("parasite:S. haematobium", "parasite")
        oe = pd.to_numeric(pd.Series([r["Densité (Nbre Œufs)"]]), errors="coerce").iloc[0]
        if pd.isna(oe):
            charge = "charge non comptée"
        else:
            charge = "charge lourde (≥ 50 œufs/10 mL)" if oe >= 50 else "charge légère (< 50)"
        arete(e, "parasite:S. haematobium", f"infecté par — {charge}", "observé",
              FICHIER + " ; seuil OMS")

    # espèces bactériennes isolées
    for c in BACT:
        if t(pd.Series([r[c]])).iloc[0] == "Positif":
            noeud(f"espèce:{c}", "espèce")
            arete(e, f"espèce:{c}", "porte", "observé", FICHIER)

    # levures
    for c in [x for x in ESP if "Candida" in x]:
        if t(pd.Series([r[c]])).iloc[0] == "Positif":
            noeud(f"levure:{c}", "levure")
            arete(e, f"levure:{c}", "porte", "observé", FICHIER)

# antibiogrammes : la relation observée relie la SOUCHE de l'enfant à l'antibiotique
DISQUES = {"AK": "amikacine", "RIF": "rifampicine", "F": "nitrofurantoïne",
           "PRL": "PRL (bêta-lactamine, identité à confirmer)", "OX": "oxacilline",
           "NOV": "novobiocine"}
for col in ATB:
    pref, code = col.split("_", 1)
    ab = DISQUES.get(code, code)
    noeud(f"antibiotique:{ab}", "antibiotique")
    esp = ("espèce:Staphylococcus aureus" if pref == "SA"
           else "espèce:Staphylococcus saprophyticus")
    noeud(esp, "espèce")
    for _, r in d.iterrows():
        v = str(r[col]).strip().upper()
        if v not in ("S", "I", "R"): continue
        e = f"enfant:{str(r['Code']).strip()}"
        rel = {"R": "souche résistante à", "I": "souche intermédiaire à",
               "S": "souche sensible à"}[v]
        arete(e, f"antibiotique:{ab}", f"{rel} ({esp.split(':')[1]})", "observé", FICHIER)

# =====================================================================
# NIVEAU 2 — ce qui est SUPPOSÉ : caractères d'espèce, de référence
# =====================================================================
SRC_MICRO = "Caractère d'espèce de référence (microbiologie médicale) — non mesuré sur ces souches"
SRC_URO = "Moreland R. B. et al. (2023) Front Urol 3"
CARACTERES = {
 "Staphylococcus aureus": ["coagulase", "uréase", "biofilm", "hémolysine", "Gram positif"],
 "Staphylococcus saprophyticus": ["uréase", "biofilm", "Gram positif",
                                  "résistance intrinsèque à la novobiocine"],
 "Staphylococcus epidermidis": ["uréase", "biofilm", "Gram positif"],
 "Escherichia coli": ["fimbriae de type 1 (FimH)", "mobilité", "Gram négatif"],
 "Klebsiella spp": ["uréase", "capsule", "fimbriae de type 1 (FimH)", "Gram négatif"],
 "Proteus spp": ["uréase", "essaimage", "mobilité", "Gram négatif"],
 "Providencia spp": ["uréase", "mobilité", "Gram négatif"],
 "Pseudomonas spp": ["oxydase", "biofilm", "mobilité", "Gram négatif"],
 "Enterobacter spp": ["uréase", "fimbriae de type 1 (FimH)", "Gram négatif"],
 "Serratia spp": ["mobilité", "biofilm", "Gram négatif"],
 "Micrococcus spp": ["Gram positif"],
 "Streptococcus spp": ["capsule", "hémolysine", "Gram positif"],
 "Acinetobacter": ["biofilm", "Gram négatif"],
 "Aeromonas spp": ["oxydase", "hémolysine", "mobilité", "Gram négatif"],
 "Hafnia alvei": ["mobilité", "Gram négatif"],
 "Pantoea spp": ["mobilité", "Gram négatif"],
}
UROPATH = ["Escherichia coli", "Klebsiella spp", "Proteus spp", "Providencia spp",
           "Enterobacter spp", "Serratia spp", "Pseudomonas spp",
           "Staphylococcus saprophyticus", "Staphylococcus aureus"]
for esp, cars in CARACTERES.items():
    n_esp = f"espèce:{esp}"
    if n_esp not in G: continue
    for c in cars:
        noeud(f"caractère:{c}", "caractère")
        arete(n_esp, f"caractère:{c}", "possède", "supposé", SRC_MICRO)
    if esp in UROPATH:
        noeud("statut:uropathogène reconnu", "statut")
        arete(n_esp, "statut:uropathogène reconnu", "a le statut", "supposé", SRC_URO)

# classes, cibles, mécanismes : relations de référence
PHARMACO = [
 ("oxacilline", "pénicilline M", "protéines liant la pénicilline", "paroi"),
 ("PRL (bêta-lactamine, identité à confirmer)", "bêta-lactamine",
  "protéines liant la pénicilline", "paroi"),
 ("amikacine", "aminoside", "ribosome 30S", "traduction"),
 ("rifampicine", "rifamycine", "ARN polymérase bêta", "transcription"),
 ("nitrofurantoïne", "nitrofurane", "cibles multiples", "plusieurs processus"),
 ("novobiocine", "aminocoumarine", "ADN gyrase B", "réplication"),
]
SRC_EUCAST = "EUCAST / pharmacologie de référence"
for ab, cl, cible, proc in PHARMACO:
    n_ab = f"antibiotique:{ab}"
    if n_ab not in G: continue
    for x, ty in [(f"classe:{cl}", "classe"), (f"cible:{cible}", "cible"),
                  (f"processus:{proc}", "processus")]:
        noeud(x, ty)
    arete(n_ab, f"classe:{cl}", "appartient à la classe", "supposé", SRC_EUCAST)
    arete(f"classe:{cl}", f"cible:{cible}", "attaque", "supposé", SRC_EUCAST)
    arete(f"cible:{cible}", f"processus:{proc}", "intervient dans", "supposé", SRC_EUCAST)

MECANISMES = [
 ("PLP2a (gène mecA)", ["pénicilline M", "bêta-lactamine"],
  "CDC — faible affinité pour toutes les bêta-lactamines"),
 ("pénicillinase (blaZ)", ["bêta-lactamine"], "Hydrolyse du cycle bêta-lactame"),
 ("mutation rpoB", ["rifamycine"], "Mutation de la cible de la rifampicine"),
 ("enzyme modifiant l'aminoside", ["aminoside"], "Acétyl-, phospho- ou nucléotidyl-transférases"),
]
for m, classes, src in MECANISMES:
    noeud(f"mécanisme:{m}", "mécanisme")
    for cl in classes:
        if f"classe:{cl}" in G:
            arete(f"mécanisme:{m}", f"classe:{cl}", "neutralise", "supposé", src)

# =====================================================================
# NIVEAU 3 — la chaîne HYPOTHÉTIQUE entre parasite et bactérie
# Conservée dans le graphe PARCE QU'elle n'est pas mesurée.
# =====================================================================
CHAINE = [
 ("parasite:S. haematobium", "mécanisme hôte:œufs dans la paroi vésicale",
  "dépose", "supposé", "OMS — cycle parasitaire établi"),
 ("mécanisme hôte:œufs dans la paroi vésicale",
  "mécanisme hôte:uroplakines et jonctions serrées réprimées",
  "réprime", "supposé", "Ray D. et al. (2012) PLoS Negl Trop Dis 6(11):e1912 — MODÈLE MURIN"),
 ("mécanisme hôte:uroplakines et jonctions serrées réprimées",
  "mécanisme hôte:barrière urothéliale fragilisée",
  "compromet", "supposé", "Ray D. et al. (2012)"),
 ("parasite:S. haematobium", "mécanisme hôte:hématurie",
  "provoque", "supposé", "OMS — signe cardinal"),
 ("mécanisme hôte:barrière urothéliale fragilisée", "statut:colonisation bactérienne",
  "favoriserait", "hypothèse",
  "AUCUNE SOURCE — jamais mesuré conjointement chez l'humain"),
 ("mécanisme hôte:hématurie", "statut:colonisation bactérienne",
  "favoriserait", "hypothèse", "AUCUNE SOURCE — hématurie non quantifiée ici"),
]
for a, b, rel, st, src in CHAINE:
    noeud(a, "mécanisme hôte" if a.startswith("mécanisme hôte") else a.split(":")[0])
    noeud(b, "mécanisme hôte" if b.startswith("mécanisme hôte") else b.split(":")[0])
    arete(a, b, rel, st, src)

# =====================================================================
# SORTIES
# =====================================================================
E = pd.DataFrame(ARETES)
N = pd.DataFrame([{"noeud": n, "type": D["type"], "label": D["label"],
                   "degré": G.degree(n)} for n, D in G.nodes(data=True)])
E.to_csv(f"{OUT}/graphe_bio_aretes.csv", index=False)
N.to_csv(f"{OUT}/graphe_bio_noeuds.csv", index=False)

print(f"{G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes\n")
print("NŒUDS PAR TYPE"); print(N.type.value_counts().to_string())
print("\nARÊTES PAR STATUT"); print(E.statut.value_counts().to_string())
print("\nARÊTES PAR RELATION ET STATUT")
print(E.groupby(["statut", "relation"]).size().sort_values(ascending=False).head(18).to_string())

# --- figure : agrégée par type, SAUF la chaîne hôte montrée nœud par nœud
def cle(n):
    """Les nœuds de la chaîne hôte et la colonisation gardent leur identité ;
    le reste est regroupé par type."""
    return n if n.startswith(("mécanisme hôte:", "parasite:")) or \
        n == "statut:colonisation bactérienne" else n.split(":")[0]

S = nx.DiGraph()
for _, r in E.iterrows():
    a, b = cle(r.source_noeud), cle(r.cible_noeud)
    if S.has_edge(a, b):
        S[a][b]["n"] += 1
        if r.statut == "hypothèse": S[a][b]["statut"] = "hypothèse"
    else:
        S.add_edge(a, b, n=1, statut=r.statut, rel=r.relation)

POS = {
  # chaîne hôte, en haut, de gauche à droite
  "parasite:S. haematobium":                                      (0.3, 4.4),
  "mécanisme hôte:œufs dans la paroi vésicale":                   (2.9, 5.3),
  "mécanisme hôte:uroplakines et jonctions serrées réprimées":    (5.6, 5.3),
  "mécanisme hôte:barrière urothéliale fragilisée":               (8.2, 4.5),
  "mécanisme hôte:hématurie":                                     (3.0, 3.4),
  "statut:colonisation bactérienne":                              (8.2, 2.6),
  # données observées, en bas
  "enfant": (0.3, 1.4), "groupe": (-2.0, 2.6), "espèce": (3.0, 0.9),
  "levure": (0.3, -0.7), "caractère": (3.0, -1.5), "statut": (5.6, 0.0),
  "antibiotique": (5.6, 1.6), "classe": (7.7, 1.2), "cible": (9.6, 1.2),
  "processus": (11.3, 1.2), "mécanisme": (7.7, -0.6),
}
ETIQ = {"parasite:S. haematobium": "S. haematobium\n(parasite)",
        "mécanisme hôte:œufs dans la paroi vésicale": "œufs dans\nla paroi",
        "mécanisme hôte:uroplakines et jonctions serrées réprimées": "uroplakines\nréprimées",
        "mécanisme hôte:barrière urothéliale fragilisée": "barrière\nfragilisée",
        "mécanisme hôte:hématurie": "hématurie",
        "statut:colonisation bactérienne": "colonisation\nbactérienne"}
COUL = {"enfant": "#2f4858", "groupe": "#8aa6b8", "espèce": "#a32a2a",
        "levure": "#d98b8b", "antibiotique": "#0f6d63", "classe": "#3fa37a",
        "cible": "#7fc8a9", "processus": "#bfe3d0", "mécanisme": "#b07410",
        "caractère": "#2e6f95", "statut": "#c14a3c"}
def coul(n):
    if n.startswith(("parasite:", "mécanisme hôte:")): return "#7b4b94"
    if n == "statut:colonisation bactérienne": return "#c14a3c"
    return COUL.get(n, "#999")

fig, ax = plt.subplots(figsize=(16.5, 9.5))
for a, b, D in S.edges(data=True):
    if a not in POS or b not in POS: continue
    st = D["statut"]
    style = {"observé": "-", "supposé": (0, (6, 4)), "hypothèse": (0, (1, 2.5))}[st]
    col = {"observé": "#13201f", "supposé": "#6b7b8c", "hypothèse": "#c14a3c"}[st]
    x1, y1 = POS[a]; x2, y2 = POS[b]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.0 + 1.6*(st=="observé"),
                                color=col, linestyle=style, alpha=.9,
                                connectionstyle="arc3,rad=0.10",
                                shrinkA=30, shrinkB=30))
    dx, dy = x2-x1, y2-y1
    L = max((dx*dx+dy*dy)**.5, 1e-6)
    mx, my = (x1+x2)/2 - dy/L*0.26, (y1+y2)/2 + dx/L*0.26
    lab = D["rel"] if len(D["rel"]) < 26 else D["rel"][:24] + "…"
    ax.text(mx, my, f"{lab}\n({D['n']})", fontsize=6.6, ha="center", va="center",
            color=col, style="italic",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.75))
for n, (x, y) in POS.items():
    if n not in S: continue
    lab = ETIQ.get(n, f"{n}\n{int((N.type == n).sum())}")
    ax.scatter([x], [y], s=2500, c=coul(n), zorder=3, edgecolors="white", linewidths=2)
    ax.text(x, y, lab, ha="center", va="center", fontsize=7.6, color="white",
            weight="bold", zorder=4, linespacing=1.25)
ax.annotate("la chaîne se rompt ici", xy=(8.2, 3.5), xytext=(10.4, 3.6),
            fontsize=9.5, color="#c14a3c", weight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color="#c14a3c", lw=1.3))
ax.legend(handles=[
    Line2D([0],[0], color="#13201f", lw=2.6, label="observé — mesuré dans le fichier (1382 arêtes)"),
    Line2D([0],[0], color="#6b7b8c", lw=1.3, ls="--",
           label="supposé — littérature ou caractère d'espèce, non mesuré ici (86)"),
    Line2D([0],[0], color="#c14a3c", lw=1.3, ls=":",
           label="hypothèse — jamais mesuré chez l'humain (2)")],
    loc="lower left", frameon=False, fontsize=9.5)
ax.set_title("Graphe biologique — chaque relation porte son statut de preuve\n"
             "Le chiffre sous un type est son nombre de nœuds ; entre parenthèses, "
             "le nombre d'arêtes portées par la flèche",
             loc="left", fontsize=11.5)
ax.set_xlim(-3.2, 13.2); ax.set_ylim(-2.4, 6.2)
ax.axis("off"); fig.tight_layout()
fig.savefig(f"{OUT}/graphe_biologique.png", dpi=150, bbox_inches="tight")

print("\nLA CHAÎNE PARASITE → BACTÉRIE")
for _, r in E[E.source_noeud.str.startswith(("parasite", "mécanisme hôte"))].iterrows():
    marque = "  [!!]" if r.statut == "hypothèse" else "      "
    print(f"{marque} {r.source_noeud.split(':')[1][:44]:46s} --{r.relation:14s}--> "
          f"{r.cible_noeud.split(':')[1][:34]:36s} [{r.statut}]")
print("\nÉcrit : graphe_bio_aretes.csv, graphe_bio_noeuds.csv, graphe_biologique.png")
