# -*- coding: utf-8 -*-
# io.py: cache and path helpers
import os
import hashlib

def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def md5_uids(uids):
    # md5 of sorted unique uids
    return hashlib.md5(",".join(sorted(set(uids))).encode()).hexdigest()


def resolve_base(subdir=None):
    # repository root
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def data_dir(base):
    return os.path.join(base, "data")


def out_dir(base):
    # folder of recomputed outputs
    return os.path.join(base, "data", "out")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def cache_path(base, name, sub="data"):
    return os.path.join(base, sub, name)


def _kind_of(path, kind):
    if kind is not None:
        return kind
    ext = os.path.splitext(path)[1].lower()
    return {
        ".pt": "torch", ".pth": "torch",
        ".csv": "csv",
        ".json": "json",
        ".npy": "npy", ".npz": "npz",
        ".parquet": "parquet",
    }.get(ext, "pickle")


def load_artifact(path, kind=None):
    # load by file extension
    k = _kind_of(path, kind)
    if k == "torch":
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)
    if k == "csv":
        import pandas as pd
        return pd.read_csv(path)
    if k == "parquet":
        import pandas as pd
        return pd.read_parquet(path)
    if k == "json":
        import json
        with open(path) as f:
            return json.load(f)
    if k == "npy":
        import numpy as np
        return np.load(path, allow_pickle=True)
    if k == "npz":
        import numpy as np
        return np.load(path, allow_pickle=True)
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def save_artifact(path, obj, kind=None):
    # save by file extension, atomically
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    k = _kind_of(path, kind)
    tmp = path + ".tmp%d" % os.getpid()
    if k == "npy":
        tmp += ".npy"
    elif k == "npz":
        tmp += ".npz"
    if k == "torch":
        import torch
        torch.save(obj, tmp)
    elif k == "csv":
        import pandas as pd
        pd.DataFrame(obj).to_csv(tmp, index=False) if not hasattr(obj, "to_csv") else obj.to_csv(tmp, index=False)
    elif k == "parquet":
        obj.to_parquet(tmp)
    elif k == "json":
        import json
        with open(tmp, "w") as f:
            json.dump(obj, f)
    elif k == "npy":
        import numpy as np
        np.save(tmp, obj)
    elif k == "npz":
        import numpy as np
        if isinstance(obj, dict):
            np.savez(tmp, **obj)
        else:
            np.savez(tmp, obj)
    else:
        import pickle
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
    os.replace(tmp, path)
    return path


def cached(path, compute_fn, kind=None, verbose=True):
    # load if present, else compute and save
    if os.path.exists(path):
        if verbose:
            print("[cache HIT] %s -> load (skip du calcul)" % path)
        return load_artifact(path, kind)
    if verbose:
        print("[cache MISS] %s -> calcul en cours" % path)
    obj = compute_fn()
    save_artifact(path, obj, kind)
    if verbose:
        print("[cache SAVE] %s" % path)
    return obj


def is_cached(path):
    return os.path.exists(path)
