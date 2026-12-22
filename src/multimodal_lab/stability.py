"""Two-view association and independent refits on disjoint patient groups."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from cca_zoo.linear import CCA, RidgeCCA, PLS
from cca_zoo.sparse import OrthogonalMatchingPursuitCCA
from cca_zoo.nonparametric import KCCA
from cca_zoo.deep import DCCA, DCCAEY, MultiviewDataset
from lightning.pytorch import Trainer


def cohort(frames, meta):
    ids = meta.sample_id
    for col in ['sample_id', 'patient_id', 'cancer']:
        if meta[col].isna().any() or meta[col].str.strip().eq('').any():
            raise ValueError('Missing cohort annotation')
    if ids.duplicated().any() or meta.patient_id.duplicated().any():
        raise ValueError('Select one sample per patient')
    if meta.cancer.value_counts().min() < 2:
        raise ValueError('Each cancer must be represented in both halves')
    views = []
    for f in frames:
        if (not f.index.is_unique or f.index.hasnans or not f.columns.is_unique
                or f.columns.hasnans or isinstance(f.columns, pd.RangeIndex)
                or not ids.isin(f.index).all()):
            raise ValueError('Check sample IDs, feature names and orientation')
        x = f.loc[ids].astype('float32')
        if not np.isfinite(x.values).all():
            raise ValueError('Review non-finite data before fitting')
        views.append(x)
    return views, meta.cancer.to_numpy()


def simulated():
    rng = np.random.default_rng(7)
    z = rng.standard_normal((400, 1))
    views = []
    for prefix, width, sign in [('gene', 48, 1), ('region', 60, -1)]:
        x = rng.standard_normal((400, width))
        x[:, :5] += sign * z
        views.append(pd.DataFrame(x, columns=[f'{prefix}_{i}' for i in range(width)]))
    return views, np.repeat(['A', 'B'], 200)


def project(views, a, b, rank, seed):
    train, other = [], []
    for frame in views:
        x = frame.to_numpy()
        scale = StandardScaler().fit(x[a])
        pca = PCA(rank, svd_solver='randomized', random_state=seed)
        pca.fit(scale.transform(x[a]))
        u = pca.transform(scale.transform(x[a]))
        # One scale per view preserves relative PC variances.
        norm = np.sqrt(np.mean(u**2))
        train.append(u / norm)
        other.append(pca.transform(scale.transform(x[b])) / norm)
    return train, other


def fit_scores(name, train, other, seed, epochs):
    shallow = {
        'CCA': CCA(), 'Ridge': RidgeCCA(shrinkage=.5), 'PLS': PLS(),
        'OMP': OrthogonalMatchingPursuitCCA(n_nonzero_coefs=3, random_state=seed),
        'RBF': KCCA(kernel='rbf', gamma=0.5/train[0].shape[1], shrinkage=.1)
    }
    if name in shallow:
        model = shallow[name].fit(train)
        predict = model.transform
    else:
        torch.manual_seed(seed)
        encoders = [nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1))
                    for x in train]
        model = {'DCCA': DCCA, 'DCCA-EY': DCCAEY}[name](n_components=1, encoders=encoders)
        data = MultiviewDataset([x.astype('float32') for x in train])
        loader = torch.utils.data.DataLoader(data, batch_size=min(128, len(data)),
                                             shuffle=True, drop_last=True)
        Trainer(max_epochs=epochs, accelerator='cpu', devices=1, logger=False,
                enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False).fit(model, loader)
        model.eval()

        @torch.no_grad()
        def predict(xs):
            return [v.numpy() for v in model([torch.as_tensor(x, dtype=torch.float32) for x in xs])]

    u, v = [x.ravel() for x in predict(train)]
    p, q = [x.ravel() for x in predict(other)]
    sign = -1 if corr(u, v) < 0 else 1
    return p, sign * q


def corr(x, y):
    r = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(r):
        raise ValueError('Collapsed or nonfinite score')
    return r


def cross_loadings(frame, idx, opposite):
    # Chunk to avoid allocating another copy of a full omics matrix.
    y = opposite.astype(float) - opposite.mean(dtype=float)
    y /= np.linalg.norm(y)
    result = []
    for start in range(0, frame.shape[1], 1024):
        x = frame.values[idx, start:start+1024].astype(float)
        x -= x.mean(0)
        length = np.linalg.norm(x, axis=0)
        result.extend((y @ x) / np.where(length > 0, length, np.nan))
    return pd.Series(result, index=frame.columns)


def permutations(labels, seed, count):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    for _ in range(count):
        order = np.arange(len(labels))
        for group in groups:
            order[group] = rng.permutation(group)
        yield order


def compare(views, labels, methods, seeds, rank, epochs, top, shuffles=99):
    metrics, candidates = [], []
    for seed in seeds:
        a, b = next(StratifiedKFold(2, shuffle=True, random_state=seed).split(views[0], labels))
        runs = {m: [] for m in methods}
        for side, (fit, check) in enumerate([(a, b), (b, a)]):
            train, other = project(views, fit, check, rank, seed+side)
            orders = list(permutations(labels[check], seed+side, shuffles))
            for m in methods:
                p, q = fit_scores(m, train, other, seed+side, epochs)
                r = corr(p, q)
                null = np.mean([corr(p, q[o]) for o in orders])
                profiles = [cross_loadings(x, check, s) for x, s in zip(views, [q, p])]
                runs[m].append((r, null, profiles))
        for m, halves in runs.items():
            r, null = np.mean([h[:2] for h in halves], axis=0)
            overlaps, shared = [], []
            for left, right in zip(halves[0][2], halves[1][2]):
                sets = [set(x.dropna().abs().nlargest(top).index) for x in (left, right)]
                if min(map(len, sets)) < top:
                    raise ValueError('Reduce top or check constant features')
                common = sorted(sets[0] & sets[1])
                overlaps.append(len(common)/top)
                shared.append(common)
            metrics.append((seed, m, r, null, r-null, *overlaps))
            for gene in shared[0]:
                for region in shared[1]:
                    x, y = views[0][gene].values, views[1][region].values
                    candidates.append((seed, m, gene, region, corr(x[a], y[a]), corr(x[b], y[b])))
    return (pd.DataFrame(metrics, columns=['seed','method','r','shuffle','excess','GE','METH']),
            pd.DataFrame(candidates, columns=['seed','method','gene','region','r_A','r_B']))
