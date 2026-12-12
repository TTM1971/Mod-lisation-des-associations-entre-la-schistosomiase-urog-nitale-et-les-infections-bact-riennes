# -*- coding: utf-8 -*-
"""Phase du PLAN INITIAL : classification bactérienne chez les enfants parasités.

Reconstruction reproductible depuis la feuille Infection BRUTE. Les résultats produits
ici ne sont PAS revendiqués comme une réexécution exacte des notebooks historiques :
les règles de dérivation de la cible et le détail de leur ancienne configuration ne
sont pas intégralement archivés. Les CSV portent explicitement ce statut.

Variables : âge, sexe, log2(1 + nombre d'œufs) ; cible : au moins une espèce
bactérienne isolée (Candida exclu), et non infection urinaire clinique confirmée.
Comparaisons : RL, forêt aléatoire, MLP, GCN, GAT, GraphSAGE ; mêmes partitions.
Un contrôle sans arêtes compare les GNN à leur version tabulaire.

Par défaut : 5 plis x 10 répétitions, 70 époques, k=5. Mode smoke :
    python src/h1_experience_initiale.py --smoke
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import BRUT, OUT, GRAINE

# Les espèces sont celles du script de nettoyage ; aucune résistance d'antibiogramme
# n'entre dans les variables explicatives ou la cible primaire.
BACTERIES = [
    'Acinetobacter', 'Aeromonas spp', 'Enterobacter spp', 'Escherichia coli',
    'Hafnia alvei', 'Klebsiella spp', 'Proteus spp', 'Providencia spp',
    'Pseudomonas spp', 'Pantoea spp', 'Serratia spp', 'Micrococcus spp',
    'Staphylococcus aureus', 'Staphylococcus epidermidis',
    'Staphylococcus saprophyticus', 'Streptococcus spp',
]


def cohorte_initiale():
    raw = pd.read_excel(BRUT, sheet_name='Infection')
    raw.columns = [str(c).strip() for c in raw.columns]
    col_sch = 'Infection Schistosoma haematobium'
    col_oeufs = 'Densité (Nbre Œufs)'
    col_age = 'Age (Ans)'
    manquantes = [c for c in [col_sch, col_oeufs, col_age, 'Sexe', *BACTERIES] if c not in raw]
    if manquantes:
        raise ValueError(f'Colonnes source manquantes : {manquantes}')
    positive = raw[col_sch].astype(str).str.strip().str.lower().isin(('positive', 'positif'))
    d = raw.loc[positive].copy()
    d['oeufs_num'] = pd.to_numeric(d[col_oeufs].astype(str).str.strip().str.replace('+', '', regex=False), errors='coerce')
    d['age_num'] = pd.to_numeric(d[col_age], errors='coerce')
    d['sexe_num'] = d['Sexe'].astype(str).str.strip().str.upper().map({'F': 0, 'M': 1})
    val = d[BACTERIES].astype(str).apply(lambda c: c.str.strip().str.lower().eq('positif'))
    d['cible_bacterie'] = val.any(axis=1).astype(int)
    n_pos = len(d)
    d = d.dropna(subset=['oeufs_num', 'age_num', 'sexe_num']).copy()
    # Code et préfixe conservés à titre de description, jamais comme features.
    d['Groupe'] = d['Code'].astype(str).str.extract(r'^([A-Za-z]+)')[0]
    X_a = np.column_stack([d['age_num'], d['sexe_num']]).astype(float)
    X_b = np.column_stack([X_a, np.log2(1 + np.maximum(d['oeufs_num'].to_numpy(float), 0))])
    # Jeu C du plan de travail : B augmenté du groupe, encodé en indicatrices.
    # Le gain qu'il apporte ne vaut que si les groupes du test sont représentés
    # à l'entraînement ; il ne dit rien d'un groupe inédit. Il est donc mesuré
    # ici, et la validation par groupe exclu (a7) en montre la fragilité.
    X_c = np.column_stack([X_b, pd.get_dummies(d['Groupe'], dtype=float).to_numpy()])
    y = d['cible_bacterie'].to_numpy(int)
    return d, X_a, X_b, X_c, y, {'n_brut': len(raw), 'n_positifs_brut': n_pos, 'n_analytiques': len(d), 'n_bacteries_positives': int(y.sum())}


def edges_knn(X, k=5):
    n = len(X)
    nn = NearestNeighbors(n_neighbors=min(n, k+1)).fit(X)
    neigh = nn.kneighbors(X, return_distance=False)
    A = np.zeros((n, n), np.float32)
    for i, voisins in enumerate(neigh):
        js = [int(j) for j in voisins if int(j) != i][:k]
        A[i, js] = 1
    return np.maximum(A, A.T)


def run_gnn(X, y, train, test, architecture, A, epochs, seed):
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    tx = torch.as_tensor(X, dtype=torch.float32)
    ty = torch.as_tensor(y, dtype=torch.long)
    ta = torch.as_tensor(A, dtype=torch.float32)
    ta.fill_diagonal_(1)
    norm = ta / torch.clamp(ta.sum(dim=1, keepdim=True), min=1)
    deg = torch.clamp(ta.sum(dim=1), min=1)
    sym = ta / torch.sqrt(deg[:, None] * deg[None, :])

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(tx.shape[1], 24)
            self.l2 = nn.Linear(24, 2)
            if architecture == 'GraphSAGE':
                self.s1 = nn.Linear(tx.shape[1], 24)
                self.s2 = nn.Linear(24, 2)
            if architecture == 'GAT':
                self.a1 = nn.Linear(48, 1)
                self.a2 = nn.Linear(4, 1)

        def aggregate(self, h, att=None):
            if architecture == 'GAT':
                # Attention normalisée sur les voisins existants ; aucune étiquette
                # d'entraînement ou de test ne participe au calcul des arêtes.
                hi = h.unsqueeze(1).expand(-1, h.shape[0], -1)
                hj = h.unsqueeze(0).expand(h.shape[0], -1, -1)
                scores = F.leaky_relu(att(torch.cat((hi, hj), dim=-1)).squeeze(-1), .2)
                scores = scores.masked_fill(ta == 0, -1e9)
                return torch.softmax(scores, dim=1) @ h
            return (sym if architecture == 'GCN' else norm) @ h

        def forward(self, z):
            h = self.l1(z)
            h = self.aggregate(h, self.a1 if architecture == 'GAT' else None)
            if architecture == 'GraphSAGE':
                h = h + self.s1(z)
            h = F.relu(h)
            out = self.l2(h)
            out = self.aggregate(out, self.a2 if architecture == 'GAT' else None)
            if architecture == 'GraphSAGE':
                out = out + self.s2(h)
            return out

    model = Network()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    tr = torch.as_tensor(train, dtype=torch.long)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(tx)[tr], ty[tr]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = torch.softmax(model(tx), dim=1).cpu().numpy()[:, 1]
    return pred[test]


def experiment(smoke=False, repetitions=10, epochs=70):
    d, Xa, Xb, Xc, y, metadata = cohorte_initiale()
    if smoke:
        repetitions, epochs = 1, 2
    if len(d) < 30 or len(np.unique(y)) != 2:
        raise RuntimeError(f'Cohorte inexploitable : {metadata}')
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=repetitions, random_state=GRAINE).split(Xb, y))
    rows = []
    for fold, (tr, te) in enumerate(splits):
        for jeu, x in [('A_age_sexe', Xa), ('B_age_sexe_oeufs', Xb),
                       ('C_age_sexe_oeufs_groupe', Xc)]:
            cl = {
                'Régression logistique': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                'Random Forest': RandomForestClassifier(n_estimators=100 if smoke else 300, min_samples_leaf=5, random_state=GRAINE+fold, n_jobs=1),
                'MLP': make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32,16), alpha=.01, max_iter=200 if smoke else 750, random_state=GRAINE+fold)),
            }
            for name, model in cl.items():
                model.fit(x[tr], y[tr]); pred = model.predict_proba(x[te])[:, 1]
                rows.append({'experience': 'reconstruction_plan_initial', 'jeu': jeu, 'modele': name,
                             'graphe': 'sans graphe', 'pli': fold, 'n_train': len(tr), 'n_test': len(te),
                             'auc': roc_auc_score(y[te], pred), 'balanced_accuracy': balanced_accuracy_score(y[te], pred>=0.5)})
            if jeu != 'B_age_sexe_oeufs':
                continue
            # Standardisation ajustée exclusivement sur l'entraînement.
            scaler = StandardScaler().fit(x[tr]); z = scaler.transform(x)
            for graphe in ('knn5_union', 'sans_aretes'):
                adj = edges_knn(z, 5) if graphe == 'knn5_union' else np.zeros((len(z), len(z)), np.float32)
                for architecture in ('GCN', 'GAT', 'GraphSAGE'):
                    pred = run_gnn(z, y, tr, te, architecture, adj.copy(), epochs, GRAINE + fold)
                    rows.append({'experience': 'reconstruction_plan_initial', 'jeu': jeu, 'modele': architecture,
                                 'graphe': graphe, 'pli': fold, 'n_train': len(tr), 'n_test': len(te),
                                 'auc': roc_auc_score(y[te], pred), 'balanced_accuracy': balanced_accuracy_score(y[te], pred>=0.5)})
        if fold % 5 == 4:
            print(f'Expérience historique reconstruite : {fold+1}/{len(splits)} plis', flush=True)
    dest = Path(OUT)
    dest.mkdir(parents=True, exist_ok=True)
    prefix = 'h1_smoke_' if smoke else 'h1_'
    pd.DataFrame(rows).to_csv(dest / f'{prefix}scores_plis.csv', index=False)
    table = pd.DataFrame(rows).groupby(['jeu','modele','graphe'], as_index=False).agg(
        auc_moyenne=('auc','mean'), auc_ecart_type=('auc','std'), balanced_accuracy_moyenne=('balanced_accuracy','mean'), plis=('pli','nunique'))
    table.to_csv(dest / f'{prefix}comparaison_initiale.csv', index=False)
    metadata.update({'protocole': 'reconstruction explicite, pas reproduction certifiée des notebooks historiques',
                     'cible': 'culture bactérienne positive dérivée des 16 espèces, Candida exclu',
                     'splits': f'5 plis x {repetitions} repetitions', 'epochs_GNN': epochs,
                     'graphe': 'knn k=5 union, transductif sans étiquettes de test',
                     'controle': 'modèle sans arêtes / mêmes partitions'})
    (dest / f'{prefix}metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Résultats historiques RECONSTRUITS :',len(table),'configurations',metadata)
    return metadata

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--repetitions', type=int, default=10)
    p.add_argument('--epochs', type=int, default=70)
    a = p.parse_args()
    experiment(a.smoke, a.repetitions, a.epochs)
