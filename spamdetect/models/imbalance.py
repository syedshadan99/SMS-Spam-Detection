import numpy as np
from scipy import sparse


def oversample(X, y, seed: int) -> tuple:
    y_arr = np.asarray(y)
    X = X if sparse.issparse(X) else np.asarray(X)
    if getattr(X, "ndim", None) != 2 or y_arr.ndim != 1 or X.shape[0] != y_arr.shape[0]:
        raise ValueError("y must be one-dimensional and match the rows of X")
    if y_arr.size == 0:
        raise ValueError("Cannot oversample an empty dataset")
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
    if y_arr.ndim != 1 or set(np.unique(y_arr)) != {0, 1}:
        raise ValueError("Class weights require both encoded classes 0 and 1")
    classes, counts = np.unique(y_arr, return_counts=True)
    n_samples = len(y_arr)
    return {
        int(cls): float(n_samples / (2 * int(count)))
        for cls, count in zip(classes, counts)
    }
