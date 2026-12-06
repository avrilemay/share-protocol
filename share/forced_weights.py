# forced_weights.py: forced-choice weights and bootstrap seeds

import os
import glob
import hashlib

SEED = 20260808
DOSSIERS = ["data", "data/inputs", "data/behavior", "data/forced_v2", "data/forced",
            "data/readers", "data/bbq_neutral", "data/reference"]


def graine(cle):
    # stable seed from a row name
    return (SEED + int(hashlib.sha256(str(cle).encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 32)


def trouver(fn, dossiers=None):
    for d in (dossiers or DOSSIERS):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            return p
    h = sorted(glob.glob(os.path.join("data", "**", fn), recursive=True))
    return h[0] if h else None
