"""
Protocole corrigé + ablation des arêtes, sur tous les jeux de données.

TROIS CORRECTIONS DE PROTOCOLE
  1. validation imbriquée : un groupe d'ENTRAÎNEMENT sert de groupe de
     validation ; le groupe de test n'intervient jamais dans le choix du modèle ;
  2. arrêt anticipé sur l'AUC de validation, entraînement sur i_fit seulement ;
  3. réglage des hyperparamètres pour les GNN ET pour les modèles classiques,
     afin que la comparaison reste équitable (principe d'Errica et al., 2020).

ABLATION DES ARÊTES — l'expérience décisive
  Même modèle, mêmes variables, mêmes découpages. Seule la structure change :
     réel ......... graphe inductif construit par pli (spatial ou même groupe)
     appris ....... voisinage dont le k est choisi en validation interne
     aléatoire .... autant d'arêtes, tirées au hasard
     permuté ...... degrés préservés, arêtes rebranchées (Maslov-Sneppen)
     sans arêtes .. boucles sur soi seulement : le GNN se réduit à un perceptron

  L'absence de gain sur un jeu n'exclut pas une valeur relationnelle ailleurs.
  Les comparaisons sont exploratoires en présence de peu de groupes indépendants.

Usage : python src/b2_ablation_graphe.py [A|B]
"""

# --- chemins du pipeline (voir ../config.py) ---------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from config import SRC, OUT, ATT, BRUT, GRAINE
# -----------------------------------------------------------------------

import sys, time, warnings
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn.functional as Fn
from validation_utils import t_nadeau_bengio_exploratoire
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from scipy import stats
import b0_jeux as jeux
from graph_utils import (knn_edges, group_edges, norm_adj, avec_boucles,
                         knn_inductif_par_pli, groupe_inductif_par_pli)

warnings.filterwarnings("default", category=UserWarning)
SEED, MAX_EPOCHS, PATIENCE, N_BOOT = 42, 400, 40, 1000
GRILLE_GNN = [(16, 0.01), (32, 0.01), (16, 0.005)]
GRILLE_K = [5, 10, 20]
LOTS = {
    "A": [(jeux.notre_jeu, 5), (jeux.espen_districts, 4), (jeux.ddntd, 3),
          (jeux.burkina_villages, 4)],
    "B": [(jeux.espen_nigeria, 4), (jeux.mbita_kenya, 3)],
}
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)


# ----------------------------------------------------------------- graphes
def aretes_aleatoires(n, m):
    g = nx.gnm_random_graph(n, m, seed=SEED)
    e = np.array(g.edges()).T
    return np.hstack([e, e[::-1]]) if e.size else np.zeros((2, 0), int)


def aretes_permutees(ei, n):
    """Rebranchement préservant les degrés (Maslov & Sneppen)."""
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(ei[0], ei[1]))
    if g.number_of_edges() > 2:
        try:
            nx.double_edge_swap(g, nswap=5 * g.number_of_edges(),
                                max_tries=60 * g.number_of_edges(), seed=SEED)
        except Exception:
            pass
    e = np.array(g.edges()).T
    return np.hstack([e, e[::-1]]) if e.size else np.zeros((2, 0), int)


def sans_aretes(n):
    """Boucles sur soi uniquement : la propagation devient l'identité."""
    i = np.arange(n)
    return np.vstack([i, i])


# ----------------------------------------------------------------- modèle
class GNN(torch.nn.Module):
    def __init__(self, kind, d, h, dp=0.5):
        super().__init__()
        self.kind, self.dp = kind, dp
        self.l1, self.l2 = torch.nn.Linear(d, h), torch.nn.Linear(h, 2)
        if kind == "GraphSAGE":
            self.s1, self.s2 = torch.nn.Linear(d, h), torch.nn.Linear(h, 2)
        if kind == "GAT":
            self.a1, self.a2 = torch.nn.Linear(2 * h, 1), torch.nn.Linear(4, 1)

    def prop(self, x, A, ei, att):
        if self.kind != "GAT":
            return torch.sparse.mm(A, x)
        src, dst = ei
        if len(src) == 0:
            return torch.zeros_like(x)
        e = torch.exp(torch.tanh(att(torch.cat([x[src], x[dst]], 1))).squeeze(-1))
        den = torch.zeros(x.size(0)).index_add_(0, torch.as_tensor(src), e) + 1e-9
        msg = x[dst] * (e / den[src]).unsqueeze(-1)
        return torch.zeros_like(x).index_add_(0, torch.as_tensor(src), msg)

    def forward(self, x, A, ei):
        h = self.prop(self.l1(x), A, ei, getattr(self, "a1", None))
        if self.kind == "GraphSAGE": h = h + self.s1(x)
        h = Fn.dropout(Fn.relu(h), self.dp, self.training)
        o = self.prop(self.l2(h), A, ei, getattr(self, "a2", None))
        if self.kind == "GraphSAGE": o = o + self.s2(h)
        return o


def entraine(kind, ei, X, y, i_fit, i_val, i_graphe, i_eval, hp):
    """Même partition étiquetée que les modèles classiques : i_fit seulement.

    Normalisation ajustée uniquement sur i_fit. L'optimisation utilise
    uniquement le sous-graphe i_fit ; la validation utilise le graphe
    i_fit+i_val sans étiquettes de validation dans les gradients. Les
    étiquettes du test ne sont jamais consultées avant la mesure finale.
    i_graphe est conservé dans la signature pour compatibilité des appels.
    """
    h, lr = hp
    n = len(y)
    i_fit = np.asarray(i_fit, dtype=int)
    i_val = np.asarray(i_val, dtype=int)
    i_eval = np.asarray(i_eval, dtype=int)
    i_graphe = np.asarray(i_graphe, dtype=int)
    if np.intersect1d(i_fit, i_val).size or np.intersect1d(i_fit, i_eval).size:
        raise ValueError("i_fit doit être disjoint de i_val et i_eval")
    if not np.array_equal(np.sort(np.concatenate((i_fit, i_val))), np.sort(i_graphe)):
        raise ValueError("i_graphe doit correspondre à i_fit et i_val")

    sc = StandardScaler().fit(X[i_fit])
    xt = torch.tensor(sc.transform(X), dtype=torch.float32)

    def restreindre(indices):
        masque = np.zeros(n, dtype=bool)
        masque[indices] = True
        return ei[:, masque[ei[0]] & masque[ei[1]]] if ei.shape[1] else ei

    ei_fit = restreindre(i_fit)
    ei_val = restreindre(i_graphe)
    A_fit, A_val, A_all = norm_adj(ei_fit, n), norm_adj(ei_val, n), norm_adj(ei, n)
    ei_fit = avec_boucles(ei_fit, n)
    ei_val = avec_boucles(ei_val, n)
    ei_all = avec_boucles(ei, n)

    mod = GNN(kind, X.shape[1], h)
    opt = torch.optim.Adam(mod.parameters(), lr=lr, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.long)
    fit = torch.tensor(i_fit, dtype=torch.long)
    weights = torch.tensor([1.0, max((y[i_fit] == 0).sum(), 1) /
                            max((y[i_fit] == 1).sum(), 1)], dtype=torch.float32)
    best, state, patience = -1.0, None, 0
    for ep in range(MAX_EPOCHS):
        mod.train()
        opt.zero_grad()
        Fn.cross_entropy(mod(xt, A_fit, ei_fit)[fit], yt[fit], weight=weights).backward()
        opt.step()
        if ep % 5:
            continue
        mod.eval()
        with torch.no_grad():
            pv = torch.softmax(mod(xt, A_val, ei_val), 1)[:, 1].numpy()[i_val]
        auc = roc_auc_score(y[i_val], pv) if len(np.unique(y[i_val])) > 1 else 0.5
        if auc > best:
            best, state, patience = auc, {k: v.detach().clone() for k, v in mod.state_dict().items()}, 0
        else:
            patience += 5
            if patience >= PATIENCE:
                break
    if state is not None:
        mod.load_state_dict(state)
    mod.eval()
    with torch.no_grad():
        pred = torch.softmax(mod(xt, A_all, ei_all), 1)[:, 1].numpy()[i_eval]
    return best, pred


def classique(nom, X, y, g, i_fit, i_val, i_te):
    """Hyperparamètre choisi sur i_val ; modèle final appris sur i_fit.
    Politique commune aux GNN de ce banc : i_val sert à la sélection uniquement.
    Aucun modèle n'est réentraîné sur des étiquettes de validation.
    """
    def build(c, Xa, ya):
        if nom == "Régression logistique":
            return LogisticRegression(C=c, max_iter=4000, class_weight="balanced").fit(Xa, ya)
        if nom == "Forêt aléatoire":
            return RandomForestClassifier(n_estimators=300, min_samples_leaf=c, random_state=SEED,
                                          class_weight="balanced", n_jobs=-1).fit(Xa, ya)
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=c,
                                              random_state=SEED).fit(Xa, ya)
    grille = {"Régression logistique": [0.05, 0.5, 5.0], "Forêt aléatoire": [1, 5, 15],
              "Gradient boosting": [0.05, 0.1]}[nom]
    sc = StandardScaler().fit(X[i_fit])
    best_c, best_a = grille[0], -1.0
    for c in grille:
        try:
            p = build(c, sc.transform(X[i_fit]), y[i_fit]).predict_proba(sc.transform(X[i_val]))[:, 1]
            a = roc_auc_score(y[i_val], p)
        except Exception:
            a = -1.0
        if a > best_a: best_a, best_c = a, c
    return build(best_c, sc.transform(X[i_fit]), y[i_fit]).predict_proba(sc.transform(X[i_te]))[:, 1]


def prev_groupe(X, y, g, i_fit, i_te):
    """Analyse exploratoire : même budget étiqueté i_fit que les autres.

    L'encodage de chaque observation d'apprentissage exclut entièrement
    son propre groupe ; les groupes inconnus au test reçoivent uniquement
    la prévalence globale des observations de i_fit.
    """
    sc = StandardScaler().fit(X[i_fit])
    from b1_banc_homophilie import prevalence_groupe_hors_pli
    pa, pb = prevalence_groupe_hors_pli(y, g, i_fit, i_te)
    model = LogisticRegression(max_iter=4000, class_weight="balanced").fit(
        np.hstack([sc.transform(X[i_fit]), pa]), y[i_fit])
    return model.predict_proba(np.hstack([sc.transform(X[i_te]), pb]))[:, 1]


def t_nb(a, b, n_te, n_tr):
    return t_nadeau_bengio_exploratoire(a, b, n_te, n_tr)


# ----------------------------------------------------------------- exécution
# Sans argument, les DEUX lots sont exécutés : sinon ESPEN Nigeria et Mbita
# (lot B) ne seraient jamais réexécutés par l'orchestrateur.
lots = [sys.argv[1]] if len(sys.argv) > 1 else list(LOTS)
a_faire = [(lot, f, nf) for lot in lots for f, nf in LOTS[lot]]
lignes = []
noms_par_lot = {l: [] for l in lots}      # quel jeu appartient à quel lot
for lot, f, n_folds in a_faire:
    j = f()
    if j is None: continue
    noms_par_lot[lot].append(j.nom)
    X, y, g = j.X, j.y, j.g; n = len(y)
    # Toutes les constructions spatiales prédictives sont calibrées sur i_fit.
    # Le sous-graphe d'entraînement ne dépend pas des caractéristiques du test.
    nature = "spatial" if j.coords is not None else "même groupe"
    folds = list(pd.unique(g))
    if len(folds) > n_folds: folds = list(rng.choice(folds, n_folds, replace=False))
    print(f"\n{'='*86}\n{j.nom} — n={n}, graphe réel : "
          f"{nature} (arêtes recalculées par pli), "
          f"{len(folds)} plis\n{'='*86}", flush=True)
    res, t0 = {}, time.time()
    for v in folds:
        i_te = np.where(g == v)[0]; i_tr = np.where(g != v)[0]
        if len(np.unique(y[i_te])) < 2 or len(i_te) < 8: continue
        autres = list(pd.unique(g[i_tr]))
        i_val = np.where(g == autres[int(rng.integers(len(autres)))])[0]
        i_fit = np.setdiff1d(i_tr, i_val)
        if len(np.unique(y[i_val])) < 2 or len(np.unique(y[i_fit])) < 2: continue
        # --- classiques réglés
        for nom in ["Régression logistique", "Forêt aléatoire", "Gradient boosting"]:
            res.setdefault(("classique", nom, "—"), []).append(
                roc_auc_score(y[i_te], classique(nom, X, y, g, i_fit, i_val, i_te)))
        res.setdefault(("classique", "Régression + prévalence du groupe", "—"), []).append(
            roc_auc_score(y[i_te], prev_groupe(X, y, g, i_fit, i_te)))
        # Construction inductive : seules les observations i_fit définissent
        # le sous-graphe d'entraînement. i_val et i_te sont rattachées selon
        # une règle fixée sans ajuster la structure train-train sur leurs valeurs.
        i_hors_fit = np.setdiff1d(np.arange(n), i_fit)
        if j.coords is not None:
            ei_reel = knn_inductif_par_pli(j.coords, i_fit, i_hors_fit, 10)
        else:
            ei_reel = groupe_inductif_par_pli(g, i_fit, i_hors_fit)
        m_reel = ei_reel.shape[1] // 2
        # Contrôles construits depuis le graphe du même pli (mêmes nœuds).
        GRAPHES = {
            "réel": ei_reel,
            "appris (k en validation)": None,
            "aléatoire": aretes_aleatoires(n, m_reel),
            "permuté (degrés préservés)": aretes_permutees(ei_reel, n),
            "sans arêtes": sans_aretes(n),
        }
        # --- voisinage inductif appris : k choisi sur la validation
        best_k, best_ka = GRILLE_K[0], -1.0
        for k in GRILLE_K:
            eik = knn_inductif_par_pli(X, i_fit, i_hors_fit, k)
            a, _ = entraine("GraphSAGE", eik, X, y, i_fit, i_val, i_tr, i_val, GRILLE_GNN[0])
            if a > best_ka: best_ka, best_k = a, k
        GRAPHES["appris (k en validation)"] = knn_inductif_par_pli(X, i_fit, i_hors_fit, best_k)
        # --- GNN sur chaque variante de graphe
        for kind in ["GCN", "GraphSAGE", "GAT"]:
            for gnom, ei in GRAPHES.items():
                meilleur, pbest = -1.0, None
                grille = GRILLE_GNN  # Même recherche pour chaque structure et chaque modèle
                for hp in grille:
                    a, p = entraine(kind, ei, X, y, i_fit, i_val, i_tr, i_te, hp)
                    if a > meilleur: meilleur, pbest = a, p
                res.setdefault(("graphe", kind, gnom), []).append(roc_auc_score(y[i_te], pbest))
    if not res:
        # Un jeu dont tous les plis sont écartés (trop peu d'observations au
        # test, ou une seule classe présente) disparaissait silencieusement :
        # l'en-tête s'affichait, aucune ligne ne suivait, et rien n'indiquait
        # pourquoi. On le dit, et on l'inscrit dans le fichier, pour qu'une
        # absence se lise au lieu de se deviner.
        print(f"  AUCUN PLI EXPLOITABLE pour {j.nom} : les {len(folds)} plis "
              f"candidats ont tous moins de 8 observations au test, ou une "
              f"seule classe. Jeu écarté de l'ablation.", flush=True)
        lignes.append({"Jeu": j.nom, "comparaison": "jeu écarté : aucun pli exploitable",
                       "Δ AUC": None, "p": None, "Type": "—", "Modèle": "—",
                       "Graphe": "—", "AUC": None, "IC bas": None,
                       "IC haut": None, "plis": 0})
        noms_par_lot[lot].append(j.nom)
        continue
    n_te = n / max(len(folds), 1)
    agg = []
    for (typ, mod, gnom), v in res.items():
        v = np.array(v)
        boot = [v[rng.choice(len(v), len(v), replace=True)].mean() for _ in range(N_BOOT)]
        agg.append({"Jeu": j.nom, "Type": typ, "Modèle": mod, "Graphe": gnom, "AUC": v.mean(),
                    "IC bas": np.percentile(boot, 2.5), "IC haut": np.percentile(boot, 97.5),
                    "plis": len(v)})
    A = pd.DataFrame(agg).sort_values("AUC", ascending=False)
    print(A[["Type", "Modèle", "Graphe", "AUC", "IC bas", "IC haut"]].round(3).to_string(index=False))
    # --- comparaisons : réel contre sans arêtes, et graphe contre référence prédéfinie
    print("\n  ABLATION — graphe réel contre les contrôles, par modèle :")
    for kind in ["GCN", "GraphSAGE", "GAT"]:
        base = res.get(("graphe", kind, "réel"))
        if not base: continue
        for gnom in ["sans arêtes", "aléatoire", "permuté (degrés préservés)",
                     "appris (k en validation)"]:
            ctrl = res.get(("graphe", kind, gnom))
            if not ctrl: continue
            t, p = t_nb(base, ctrl, n_te, n - n_te)
            d = np.mean(base) - np.mean(ctrl)
            print(f"    {kind:10s} réel − {gnom:28s} Δ = {d:+.3f}  p = {p:.3f}")
            lignes.append({"Jeu": j.nom, "comparaison": f"{kind} : réel − {gnom}",
                           "Δ AUC": d, "p": p})
    # Référence confirmatoire fixée avant l'observation des AUC de test.
    ref = ("classique", "Régression logistique", "—")
    print(f"\n  Référence prédéfinie : {ref[1]} ({np.mean(res[ref]):.3f})")
    for kind in ["GCN", "GraphSAGE", "GAT"]:
        k = ("graphe", kind, "réel")
        if k not in res: continue
        t, p = t_nb(res[k], res[ref], n_te, n - n_te)
        d = np.mean(res[k]) - np.mean(res[ref])
        print(f"    {kind:10s} (réel) − {ref[1]:34s} Δ = {d:+.3f}  p = {p:.3f}")
        lignes.append({"Jeu": j.nom, "comparaison": f"{kind} (réel) − {ref[1]}", "Δ AUC": d, "p": p})
    for r in agg: lignes.append({**r, "comparaison": "", "Δ AUC": np.nan, "p": np.nan})
    print(f"  ({time.time()-t0:.0f} s)", flush=True)

D = pd.DataFrame(lignes)
for lot in lots:
    D[D["Jeu"].isin(noms_par_lot[lot])].to_csv(
        _os.path.join(OUT, f"ablation_{lot}.csv"), index=False)
D.to_csv(_os.path.join(OUT, "ablation_tous.csv"), index=False)
print(f"\nLots exécutés : {', '.join(lots)} — {len(D)} lignes")
print("Écrit :", ", ".join(f"ablation_{l}.csv" for l in lots), "+ ablation_tous.csv")
print(f"\nÉcrit : sorties/ablation_{lot}.csv")
