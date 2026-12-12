import numpy as np
from scipy import sparse


def oversample(X, y, seed: int) -> tuple:
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2:
        return X, y_arr

    max_count = int(np.max(counts))
    rng = np.random.default_rng(seed)
    chosen_indices = []

    for cls, count in zip(classes, counts):
        cls_indices = np.where(y_arr == cls)[0]
        chosen_indices.append(cls_indices)
        if count < max_count:
            extra = rng.choice(cls_indices, size=max_count - int(count), replace=True)
            chosen_indices.append(extra)

    all_indices = np.concatenate(chosen_indices)
    rng.shuffle(all_indices)

    if sparse.issparse(X):
        X_csr = X.tocsr()
        return X_csr[all_indices], y_arr[all_indices]
    X_arr = np.asarray(X)
    return X_arr[all_indices], y_arr[all_indices]


def compute_class_weights(y) -> dict:
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    n_samples = len(y_arr)
    n_classes = len(classes)
    return {
        int(cls): float(n_samples / (n_classes * int(count)))
        for cls, count in zip(classes, counts)
    }
