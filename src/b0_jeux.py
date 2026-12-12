"""
Chargeurs : cinq jeux de données externes + le nôtre, ramenés à une forme commune.

Forme commune pour chaque jeu :
    X       variables explicatives (n x d), standardisées plus tard
    y       cible binaire (0/1)
    g       appartenance de groupe, pour la validation par groupe laissé de côté
    coords  latitude/longitude si disponibles, sinon None
    nom, unite, source
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import numpy as np, pandas as pd, os



DL = ATT

class Jeu:
    def __init__(self, nom, unite, X, y, g, coords, noms_X, source, cible):
        m = ~(np.isnan(X).any(1) | np.isnan(y))
        self.nom, self.unite, self.source, self.cible = nom, unite, source, cible
        self.X, self.y, self.g = X[m], y[m].astype(int), np.asarray(g, dtype=object)[m]
        self.coords = coords[m] if coords is not None else None
        self.noms_X = noms_X
    def __repr__(self):
        return (f"{self.nom:22s} n={len(self.y):5d}  groupes={len(set(self.g)):3d}  "
                f"d={self.X.shape[1]}  prév={100*self.y.mean():5.1f}%  "
                f"coords={'oui' if self.coords is not None else 'non'}")


def num(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


# ---------------------------------------------------------------- 1. ESPEN Nigeria
def espen_nigeria():
    d = pd.read_csv(f"{DL}/jn_dataset.csv", low_memory=False)
    d = d[num(d.Examined) >= 20].copy()                   # sites trop petits écartés
    prev = num(d.Prevalence)
    prev = np.where(prev > 1, prev / 100, prev)           # certaines sources en %
    d["_y"] = (prev >= 0.10).astype(float)                # seuil OMS de traitement de masse
    # Âge et urbanisation sont manquants à 94 % et 100 % : écartés.
    # Les coordonnées figurent AUSSI dans X, pour que les modèles classiques disposent
    # de l'information spatiale brute : le graphe doit apporter quelque chose EN PLUS.
    X = np.column_stack([num(d.SurveyYear), np.log10(num(d.Examined) + 1),
                         d.SCH_spp.astype(str).str.contains("haemato").astype(float),
                         num(d.Latitude), num(d.Longitude)])
    return Jeu("ESPEN Nigeria", "site d'enquête", X, d._y.values,
               d.ADMIN1_NAME.astype(str).fillna("?").values,
               np.column_stack([num(d.Latitude), num(d.Longitude)]),
               ["année", "log(examinés)", "S. haematobium", "latitude", "longitude"],
               "ESPEN / WHO AFRO, compilation Nigeria",
               "prévalence ≥ 10 % (seuil OMS de traitement de masse)")


# ---------------------------------------------------------------- 2. Mbita, Kenya
def mbita_kenya():
    d = pd.read_csv(f"{DL}/mbita_schisto.csv")
    d = d[d.kk_pos.notna()].copy()
    X = np.column_stack([num(d.agey), (d.sex.astype(str).str.lower().str[0] == "m").astype(float),
                         num(d.year)])
    return Jeu("Mbita (Kenya)", "enfant", X, num(d.kk_pos).values, d.vid.astype(str).values, None,
               ["âge", "sexe masculin", "année"],
               "Arnold et al. (2020) PNAS, dépôt ben-arnold/mbita-schisto, CC0",
               "S. mansoni positif au Kato-Katz")


# ---------------------------------------------------------------- 3. Burkina Faso, villages
def burkina_villages():
    d = pd.read_csv(f"{DL}/eco_village.csv", low_memory=False)
    dams = pd.read_csv(f"{DL}/eco_dams.csv", low_memory=False)
    dd = dams.groupby("vid").agg(dam_dist=("dam_dist", "min"),
                                 dam_surface=("dam_surface", "max")).reset_index()
    d = d.merge(dd, on="vid", how="left")
    d["_y"] = (num(d.prev) >= num(d.prev).median()).astype(float)
    cols = ["annee", "agemoyen", "nchildren", "nmem", "precip_sum", "precip_wet",
            "temp_mean", "dspell_mean", "surf_mean", "totanim", "dam_dist", "dam_surface"]
    X = np.column_stack([num(d[c]) for c in cols])
    # région approchée par le préfixe du code village (R10P20C1V1 -> R10)
    reg = d.vid.astype(str).str.extract(r"^(R\d+)")[0].fillna("?")
    return Jeu("Burkina Faso", "village-année", X, d._y.values, reg.values,
               np.column_stack([num(d.lat), num(d.long)]), cols,
               "Rinaldo et al. (2021), dépôt daniele-rinaldo/economic_impact_schisto",
               "prévalence au-dessus de la médiane")


# ---------------------------------------------------------------- 4. ESPEN agrégé au district
def espen_districts():
    """Mêmes données qu'au point 1, mais agrégées à l'unité d'implémentation (district).
    Permet de tester si l'échelle d'analyse change ce que les graphes détectent."""
    d = pd.read_csv(f"{DL}/jn_dataset.csv", low_memory=False)
    d["_ex"], d["_po"] = num(d.Examined), num(d.Positive)
    a = d.groupby("IU_ID").agg(ex=("_ex", "sum"), po=("_po", "sum"),
                               lat=("Latitude", "mean"), lon=("Longitude", "mean"),
                               an=("SurveyYear", "mean"), nsites=("IU_ID", "size"),
                               adm=("ADMIN1_NAME", "first")).reset_index()
    a = a[(a.ex >= 50) & num(a.lat).notna()].copy()
    a["_y"] = ((a.po / a.ex) >= 0.10).astype(float)
    X = np.column_stack([num(a.an), np.log10(num(a.ex) + 1), np.log10(num(a.nsites) + 1),
                         num(a.lat), num(a.lon)])
    return Jeu("ESPEN districts", "district (IU)", X, a._y.values, a.adm.astype(str).values,
               np.column_stack([num(a.lat), num(a.lon)]),
               ["année moyenne", "log(examinés)", "log(nb sites)", "latitude", "longitude"],
               "ESPEN / WHO AFRO, Nigeria, agrégé par unité d'implémentation",
               "prévalence poolée ≥ 10 %")


# ---------------------------------------------------------------- 5. DDNTD multi-pays
def ddntd():
    d = pd.read_csv(f"{DL}/ddntd_schisto.csv", low_memory=False)
    d = d[num(d.Prevalence).notna() & (num(d.Sample_size) >= 20)].copy()
    p = num(d.Prevalence); p = np.where(p > 1, p / 100, p)
    d["_y"] = (p >= 0.5).astype(float)
    X = np.column_stack([num(d.Observation_year).fillna(num(d.Publication_year)),
                         num(d.Sample_size),
                         (d.Species.astype(str).str.contains("haematobium")).astype(float)])
    return Jeu("DDNTD multi-pays", "site publié", X, d._y.values, d.Country.fillna("?").astype(str).values,
               None, ["année", "taille d'échantillon", "S. haematobium"],
               "Hoover et al., dépôt cmhoove14/DDNTD, compilation de la littérature",
               "prévalence ≥ 50 %")


# ---------------------------------------------------------------- 6. nos données
def notre_jeu():
    f = SRC
    if not os.path.exists(f):
        return None
    d = pd.read_excel(f, sheet_name="Donnees")
    t = lambda s: s.astype(str).str.strip()
    y = (t(d["Staphylococcus aureus"]) == "Positif").astype(float).values
    X = np.column_stack([num(d["Age (Ans)"]), (t(d.Sexe).str.upper().str[0] == "M").astype(float),
                         (t(d["Infection Schistosoma haematobium"]) == "Positive").astype(float)])
    return Jeu("Nos données", "enfant", X, y, t(d.Groupe).values, None,
               ["âge", "sexe masculin", "schistosomiase"],
               "Tambat T. M., 324 enfants, Cameroun",
               "portage de S. aureus")


TOUS = [espen_nigeria, espen_districts, mbita_kenya, burkina_villages, ddntd, notre_jeu]

if __name__ == "__main__":
    for f in TOUS:
        try:
            j = f()
            print(j if j else f"{f.__name__} : fichier absent")
        except Exception as e:
            print(f"{f.__name__:22s} ERREUR : {type(e).__name__} {e}")
