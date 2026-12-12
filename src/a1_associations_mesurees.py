"""
Graphe des associations MESURÉES.

Pendant du graphe biologique : celui-ci ne contient que ce que les données
disent, avec la taille d'effet et la valeur p de chaque lien. Aucune arête
issue de la littérature.

Toutes les valeurs sont recalculées sur data_nettoye.xlsx (324 enfants).
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import pandas as pd, numpy as np, warnings, os
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.simplefilter("ignore")




d = pd.read_excel(SRC, sheet_name="Donnees")
t = lambda s: s.astype(str).str.strip()
sch = (t(d["Infection Schistosoma haematobium"]) == "Positive").astype(int).values
oeufs = pd.to_numeric(d["Densité (Nbre Œufs)"], errors="coerce").values
cult = d["culture_bacterienne_positive"].astype(int).values
sa = (t(d["Staphylococcus aureus"]) == "Positif").astype(int).values
grp = t(d.Groupe).values
sexe_m = (t(d.Sexe).str.upper().str[0] == "M").astype(int).values
ATB = [c for c in d.columns if c.startswith(("SA_", "SS_"))]
nR = d[ATB].apply(lambda s: t(s).eq("R")).sum(axis=1).values
nT = d[ATB].apply(lambda s: t(s).isin(["S", "I", "R"])).sum(axis=1).values

R = []
def ajoute(a, b, mesure, valeur, ic, p, n, note=""):
    R.append({"de": a, "vers": b, "mesure": mesure, "valeur": valeur,
              "IC bas": ic[0], "IC haut": ic[1], "p": p, "n": n, "note": note})

def pr_2x2(x, y, nom_a, nom_b, note=""):
    """Rapport de prévalence de y selon x, avec IC de Katz et test exact."""
    m = ~(np.isnan(x.astype(float)) | np.isnan(y.astype(float)))
    x, y = x[m].astype(int), y[m].astype(int)
    a = int(((x == 1) & (y == 1)).sum()); b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum()); e = int(((x == 0) & (y == 0)).sum())
    if min(a + b, c + e) == 0 or a == 0 or c == 0:
        return None
    p1, p0 = a / (a + b), c / (c + e)
    pr = p1 / p0
    se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + e))
    pval = stats.fisher_exact([[a, b], [c, e]])[1]
    ajoute(nom_a, nom_b, "rapport de prévalence", pr,
           (pr * np.exp(-1.96 * se), pr * np.exp(1.96 * se)), pval, int(m.sum()), note)
    return pr, pval, p1, p0, int(m.sum())

print("=" * 78); print("ASSOCIATIONS MESURÉES — fichier nettoyé, 324 enfants"); print("=" * 78)

# 1. schistosomiase <-> culture bactérienne
r = pr_2x2(sch, cult, "Schistosomiase", "Culture bactérienne positive")
print(f"\n1. Schistosomiase ↔ culture bactérienne")
print(f"   parasités {100*r[2]:.1f} %  |  non parasités {100*r[3]:.1f} %")
print(f"   PR = {r[0]:.2f}  p = {r[1]:.3f}  (n = {r[4]})")

# 2. charge parasitaire <-> portage bactérien (chez les parasités seulement)
mp = (sch == 1) & ~np.isnan(oeufs)
lourde = (oeufs[mp] >= 50).astype(int)
r2 = pr_2x2(lourde, cult[mp], "Charge parasitaire lourde", "Culture bactérienne positive",
            "parmi les enfants parasités avec comptage")
print(f"\n2. Charge lourde (≥ 50 œufs) ↔ culture bactérienne, parmi les parasités")
print(f"   charge lourde {100*r2[2]:.1f} %  |  charge légère {100*r2[3]:.1f} %")
print(f"   PR = {r2[0]:.2f}  p = {r2[1]:.3f}  (n = {r2[4]})")
rho, prho = stats.spearmanr(oeufs[mp], cult[mp])
ajoute("Charge parasitaire (continue)", "Culture bactérienne positive",
       "rho de Spearman", rho, (np.nan, np.nan), prho, int(mp.sum()),
       "charge en continu")
print(f"   en continu : rho = {rho:+.3f}, p = {prho:.3f}")

# 3. schistosomiase <-> S. aureus
r3 = pr_2x2(sch, sa, "Schistosomiase", "Portage de S. aureus")
print(f"\n3. Schistosomiase ↔ S. aureus")
print(f"   parasités {100*r3[2]:.1f} %  |  non parasités {100*r3[3]:.1f} %")
print(f"   PR = {r3[0]:.2f}  p = {r3[1]:.3f}  (n = {r3[4]})")

# 4. charge parasitaire <-> nombre de résistances
mr = mp & (nT > 0)
rho4, p4 = stats.spearmanr(oeufs[mr], nR[mr])
ajoute("Charge parasitaire (continue)", "Nombre de résistances", "rho de Spearman",
       rho4, (np.nan, np.nan), p4, int(mr.sum()), "enfants parasités avec antibiogramme")
print(f"\n4. Charge parasitaire ↔ nombre de résistances")
print(f"   rho = {rho4:+.3f}, p = {p4:.3f}  (n = {int(mr.sum())})")

# 5. groupe scolaire <-> profils bactériens
def cramer_v(x, y):
    T = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(T)[0]
    n = T.values.sum(); k = min(T.shape) - 1
    return np.sqrt(chi2 / (n * k)) if k > 0 else np.nan, stats.chi2_contingency(T)[1]

print(f"\n5. Groupe scolaire ↔ profils bactériens")
for nom, y in [("Culture bactérienne positive", cult), ("Portage de S. aureus", sa)]:
    v, p = cramer_v(grp, y)
    ajoute("Groupe scolaire", nom, "V de Cramér", v, (np.nan, np.nan), p, len(d))
    print(f"   groupe × {nom:30s} V = {v:.3f}  p = {p:.4f}")
# concordance des profils d'antibiogramme intra vs inter groupe
_P = d[ATB].to_numpy(dtype=object)
prof = np.array(["|".join(str(v).strip() for v in row) for row in _P])
ok = nT > 0
same_in, same_out = [], []
idx = np.where(ok)[0]
for i in range(len(idx)):
    for j in range(i + 1, len(idx)):
        a, b = idx[i], idx[j]
        (same_in if grp[a] == grp[b] else same_out).append(prof[a] == prof[b])
pi, po = np.mean(same_in), np.mean(same_out)
chi = stats.chi2_contingency([[sum(same_in), len(same_in) - sum(same_in)],
                              [sum(same_out), len(same_out) - sum(same_out)]])
ajoute("Groupe scolaire", "Profil d'antibiogramme identique", "écart de concordance",
       pi - po, (np.nan, np.nan), chi.pvalue, int(ok.sum()),
       f"{100*pi:.1f} % intra-groupe contre {100*po:.1f} % inter-groupe")
print(f"   profils identiques : {100*pi:.1f} % intra-groupe contre {100*po:.1f} % inter-groupe, "
      f"p = {chi.pvalue:.2g}")

# témoin positif : le sexe, facteur le plus fort du jeu
r6 = pr_2x2(sexe_m, cult, "Sexe masculin", "Culture bactérienne positive",
            "témoin positif : facteur le plus fort du jeu")
print(f"\n6. [témoin] Sexe masculin ↔ culture bactérienne")
print(f"   garçons {100*r6[2]:.1f} %  |  filles {100*r6[3]:.1f} %  "
      f"PR = {r6[0]:.2f}  p = {r6[1]:.2g}")

T = pd.DataFrame(R)
T["q (BH)"] = multipletests(T.p, method="fdr_bh")[1]
T["significatif"] = T["q (BH)"] < 0.05
T.to_csv(f"{OUT}/associations_mesurees.csv", index=False)
print("\n" + "=" * 78)
print(T[["de", "vers", "mesure", "valeur", "p", "q (BH)", "significatif", "n"]]
      .round(3).to_string(index=False))

# ----------------------------------------------------------------- figure
POS = {"Schistosomiase": (0, 2.6), "Charge parasitaire (continue)": (0, 0.5),
       "Charge parasitaire lourde": (0, -1.1), "Groupe scolaire": (4.6, 2.9),
       "Sexe masculin": (4.6, -2.3),
       "Culture bactérienne positive": (4.6, 0.9), "Portage de S. aureus": (8.6, 1.6),
       "Nombre de résistances": (8.6, -0.8), "Profil d'antibiogramme identique": (8.6, 3.5)}
EXPO = ["Schistosomiase", "Charge parasitaire (continue)", "Charge parasitaire lourde",
        "Groupe scolaire", "Sexe masculin"]
fig, ax = plt.subplots(figsize=(15, 8.2))
for _, r in T.iterrows():
    if r.de not in POS or r.vers not in POS: continue
    sig = r["significatif"]
    col = "#1b7f5e" if sig else "#95a3ad"
    x1, y1 = POS[r.de]; x2, y2 = POS[r.vers]
    if r.mesure == "rapport de prévalence":
        force = abs(np.log(r.valeur)); txt = f"PR {r.valeur:.2f}"
    elif r.mesure == "rho de Spearman":
        force = abs(r.valeur); txt = f"rho {r.valeur:+.3f}"
    else:
        force = abs(r.valeur); txt = f"{'V' if 'Cramér' in r.mesure else 'Δ'} {r.valeur:.3f}"
    lw = 1.0 + 5.5 * min(force, 1.2)
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=col,
                                linestyle="-" if sig else (0, (5, 4)), alpha=.9,
                                connectionstyle="arc3,rad=0.13", shrinkA=52, shrinkB=52))
    dx, dy = x2 - x1, y2 - y1; L = max((dx * dx + dy * dy) ** .5, 1e-6)
    mx, my = (x1 + x2) / 2 - dy / L * 0.3, (y1 + y2) / 2 + dx / L * 0.3
    ax.text(mx, my, f"{txt}\np = {r.p:.3f}", fontsize=7.8, ha="center", va="center",
            color=col, weight="bold" if sig else "normal",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, lw=.7, alpha=.95))
for n, (x, y) in POS.items():
    c = "#7b4b94" if "Charge" in n or n == "Schistosomiase" else (
        "#2f4858" if n in EXPO else "#a32a2a")
    ax.scatter([x], [y], s=4600, c=c, zorder=3, edgecolors="white", linewidths=2.5)
    COURT = {"Schistosomiase": "Schisto-\nsomiase",
             "Charge parasitaire (continue)": "Charge\n(continue)",
             "Charge parasitaire lourde": "Charge\nlourde",
             "Groupe scolaire": "Groupe\nscolaire", "Sexe masculin": "Sexe\nmasculin",
             "Culture bactérienne positive": "Culture\nbactérienne",
             "Portage de S. aureus": "Portage\nS. aureus",
             "Nombre de résistances": "Nombre de\nrésistances",
             "Profil d'antibiogramme identique": "Profils\nidentiques"}
    lab = COURT.get(n, n)
    ax.text(x, y, lab, ha="center", va="center", fontsize=7.8, color="white",
            weight="bold", zorder=4, linespacing=1.2)
ax.legend(handles=[
    Line2D([0], [0], color="#1b7f5e", lw=3.4, label="association significative (q < 0,05)"),
    Line2D([0], [0], color="#95a3ad", lw=1.6, ls="--", label="non significative"),
    Line2D([0], [0], color="white", lw=0, label="épaisseur ∝ taille de l'effet")],
    loc="lower left", frameon=False, fontsize=9.5)
ax.set_title("Graphe des associations mesurées — 324 enfants, fichier nettoyé\n"
             "Correction de Benjamini-Hochberg appliquée aux 9 tests de cette figure",
             loc="left", fontsize=11.5)
ax.set_xlim(-1.8, 10.6); ax.set_ylim(-3.4, 4.5); ax.axis("off")
fig.tight_layout(); fig.savefig(f"{OUT}/graphe_associations.png", dpi=150, bbox_inches="tight")
print("\nÉcrit : associations_mesurees.csv, graphe_associations.png")
