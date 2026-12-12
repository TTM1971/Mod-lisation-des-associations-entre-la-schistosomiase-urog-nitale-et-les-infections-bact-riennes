"""Construction de voisinages et normalisation testables indépendamment des expériences."""
import numpy as np
import torch
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def dedup(src, dst, n):
    if len(src) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
    keys = src * n + dst
    _, ix = np.unique(keys, return_index=True)
    return np.vstack((src[ix], dst[ix]))


def knn_edges(X, k):
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n <= 1:
        return np.zeros((2, 0), dtype=np.int64)
    neigh = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(X)
    _, indices = neigh.kneighbors(X)
    src, dst = [], []
    for a, row in enumerate(indices):
        for b in [int(j) for j in row if j != a][:k]:
            src.extend((a, b)); dst.extend((b, a))
    return dedup(src, dst, n)


def group_edges(groups, max_group_size=None):
    groups = np.asarray(groups)
    n = len(groups)
    src, dst = [], []
    for val in pd.unique(groups):
        ix = np.flatnonzero(groups == val)
        if max_group_size is not None and len(ix) > max_group_size:
            raise ValueError(f"Groupe {val!r} : {len(ix)} individus, dépasse la limite explicite {max_group_size}. "
                             "Aucun individu n'a été exclu silencieusement.")
        for pos, a in enumerate(ix):
            for b in ix[pos + 1:]:
                src.extend((int(a), int(b))); dst.extend((int(b), int(a)))
    return dedup(src, dst, n)


def avec_boucles(ei, n):
    ei = np.asarray(ei, dtype=np.int64).reshape(2, -1)
    if ei.size:
        ei = ei[:, ei[0] != ei[1]]
    ids = np.arange(n, dtype=np.int64)
    return dedup(np.hstack((ei[0], ids)), np.hstack((ei[1], ids)), n)


def norm_adj(ei, n):
    src, dst = avec_boucles(ei, n)
    deg = np.bincount(src, minlength=n).astype(np.float32)
    weights = (1.0 / np.sqrt(deg[src] * deg[dst])).astype(np.float32)
    return torch.sparse_coo_tensor(torch.tensor(np.vstack((src, dst)), dtype=torch.long),
                                   torch.from_numpy(weights), (n, n)).coalesce()


def voisinage_spatial_par_pli(coords, i_fit, k=10):
    """Calibre uniquement sur i_fit, puis rattache les autres nœuds transductivement."""
    coords = np.asarray(coords, dtype=float)
    scaled = StandardScaler().fit(coords[np.asarray(i_fit, dtype=int)]).transform(coords)
    return knn_edges(scaled, k)


def encoder_sexe(series):
    """Code M/F explicite, sexe manquant/ambigu = invalide (non assimilé à F)."""
    raw = series.astype('string').str.strip().str.upper().str[0]
    valid = raw.isin(['M', 'F']).fillna(False)
    male = raw.eq('M').fillna(False)
    return male, valid


def knn_inductif_par_pli(features, i_tr, i_te, k=10):
    """Graphe inductif : voisins train-train sans accès aux attributs test.

    Au moment de la prédiction, les nœuds test sont connectés seulement aux
    nœuds train selon une règle fixée. Le sous-graphe train est invariant
    sous toute perturbation des attributs des nœuds test.
    """
    X = np.asarray(features, dtype=float)
    i_tr, i_te = np.asarray(i_tr, dtype=int), np.asarray(i_te, dtype=int)
    if len(i_tr) < 2:
        return np.zeros((2, 0), dtype=np.int64)
    sc = StandardScaler().fit(X[i_tr]); train = sc.transform(X[i_tr])
    test = sc.transform(X[i_te])
    local = knn_edges(train, min(k, len(i_tr)-1))
    src = i_tr[local[0]].tolist(); dst = i_tr[local[1]].tolist()
    if len(i_te):
        nn = NearestNeighbors(n_neighbors=min(k, len(i_tr))).fit(train)
        for node, row in zip(i_te, nn.kneighbors(test, return_distance=False)):
            for near in row:
                src.extend([int(node), int(i_tr[near])]); dst.extend([int(i_tr[near]), int(node)])
    return dedup(np.asarray(src,dtype=int), np.asarray(dst,dtype=int), len(X))


def groupe_inductif_par_pli(groupes, i_tr, i_te):
    """Même groupe : arêtes train-train, rattachement test uniquement aux
    observations train du même groupe. Un groupe LOGO inédit est isolé.
    """
    g=np.asarray(groupes); it=np.asarray(i_tr,dtype=int); ie=np.asarray(i_te,dtype=int)
    n=len(g); src=[]; dst=[]
    for val in pd.unique(g[it]):
        tr=it[g[it]==val]; te=ie[g[ie]==val]
        for a_pos,a in enumerate(tr):
            for b in tr[a_pos+1:]:
                src.extend((int(a),int(b)));dst.extend((int(b),int(a)))
        for a in te:
            for b in tr:
                src.extend((int(a),int(b)));dst.extend((int(b),int(a)))
    return dedup(np.asarray(src,dtype=int),np.asarray(dst,dtype=int),n)
