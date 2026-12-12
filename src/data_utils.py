"""Local-only input validation and evaluation splits."""
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit

def normalize_rows(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not len(x) or x.shape[1] != 300 or not np.isfinite(x).all():
        raise ValueError('Expected a finite nonempty N x 300 feature matrix.')
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    return (x-lo)/np.where(hi==lo, 1, hi-lo)

def split_indices(y, groups=None, seed=42):
    y = np.asarray(y)
    if y.ndim != 1 or set(np.unique(y)) != {0,1,2}:
        raise ValueError('Expected all three anonymous class IDs: 0, 1, 2.')
    idx = np.arange(len(y))
    if groups is None:
        trainval, test = train_test_split(idx, test_size=.2, stratify=y, random_state=seed)
        train, val = train_test_split(trainval, test_size=.25, stratify=y[trainval], random_state=seed+1)
    else:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(y):
            raise ValueError('Invalid local group vector.')
        trainval, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(idx,y,groups))
        a,b = next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1).split(trainval,y[trainval],groups[trainval]))
        train,val = trainval[a],trainval[b]
    for part in (train,val,test):
        if set(np.unique(y[part])) != {0,1,2}:
            raise ValueError('Each partition must contain all classes. Revise the local group/split design.')
    return train,val,test
