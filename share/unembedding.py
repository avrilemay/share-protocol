# unembedding.py: fetch output weights and final norm gain
import json, os, struct, sys, time
import torch
from huggingface_hub import HfFileSystem

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "answer_readout", "poids")
os.makedirs(OUT, exist_ok=True)
FS = HfFileSystem()
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

MODELES = {
    "gemma12": ("google/gemma-3-12b-it", "language_model.model.embed_tokens.weight", "model-00001-of-00005.safetensors",
                "language_model.model.norm.weight", "model-00005-of-00005.safetensors"),
    "gemma27": ("google/gemma-3-27b-it", "language_model.model.embed_tokens.weight", "model-00001-of-00012.safetensors",
                "language_model.model.norm.weight", "model-00012-of-00012.safetensors"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "lm_head.weight", "model-00004-of-00004.safetensors",
             "model.norm.weight", "model-00004-of-00004.safetensors"),
    "llama70b": ("meta-llama/Llama-3.3-70B-Instruct", "lm_head.weight", "model-00030-of-00030.safetensors",
                 "model.norm.weight", "model-00029-of-00030.safetensors"),
}


def lire_tenseur(repo, fichier, nom):
    with FS.open("%s/%s" % (repo, fichier), "rb", block_size=64 << 20) as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        m = hdr[nom]
        a, b = m["data_offsets"]
        f.seek(8 + n + a)
        buf = bytearray()
        reste = b - a
        while reste > 0:
            morceau = f.read(min(reste, 256 << 20))
            if not morceau:
                raise IOError("lecture tronquee %s %s" % (repo, nom))
            buf += morceau
            reste -= len(morceau)
    t = torch.frombuffer(buf, dtype=DT[m["dtype"]]).reshape(m["shape"]).clone()
    return t, m["dtype"]


if __name__ == "__main__":
  for cle in (sys.argv[1:] or list(MODELES)):
      repo, n_emb, f_emb, n_nw, f_nw = MODELES[cle]
      dest = os.path.join(OUT, "%s_unembed.pt" % cle)
      if os.path.exists(dest):
          print(cle, "deja present", flush=True)
          continue
      t0 = time.time()
      nw, dt_nw = lire_tenseur(repo, f_nw, n_nw)
      emb, dt_emb = lire_tenseur(repo, f_emb, n_emb)
      torch.save(dict(model_id=repo, emb=emb, nw=nw.float(), emb_dtype=dt_emb, nw_dtype=dt_nw,
                      source=dict(emb=(f_emb, n_emb), nw=(f_nw, n_nw))), dest)
      print(cle, repo, tuple(emb.shape), dt_emb, "norm", tuple(nw.shape), dt_nw, "%.0f s" % (time.time() - t0), flush=True)
