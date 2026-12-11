"""Kinase side information: ESM-2 (1280d) over the catalytic domain, 85-residue KLIFS pocket physchem (425d),
and similarity S_k = 0.7*SimKLIFS + 0.3*SimESM to TNK1 (Step 3.4.1)."""
from __future__ import annotations
import numpy as np

# Per-residue: Kyte-Doolittle hydropathy, side-chain volume (A^3/100), charge, polar flag, aromatic flag  -> 5 x 85 = 425
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHG = dict(R=1, K=1, H=0.1, D=-1, E=-1)
POLAR, AROM = set("STNQYCHKRDE"), set("FWYH")


def klifs_encode(pocket: str) -> np.ndarray:
    assert len(pocket) == 85, "KLIFS pocket string must have 85 positions ('-' for gaps)"
    out = np.zeros((85, 5), np.float32)
    for i, r in enumerate(pocket):
        if r in KD:
            out[i] = [KD[r] / 4.5, VOL[r] / 100, CHG.get(r, 0), r in POLAR, r in AROM]
    return out.reshape(-1)


def klifs_identity(p1: str, p2: str) -> float:
    pairs = [(a, b) for a, b in zip(p1, p2) if a != "-" and b != "-"]
    return float(np.mean([a == b for a, b in pairs])) if pairs else 0.0


def esm_embed(seqs: list[str], model_name="esm2_t33_650M_UR50D", device="cuda") -> np.ndarray:
    """Mean-pooled final-layer residue embeddings (1280d for the 650M model). Requires fair-esm."""
    import torch, esm
    model, alphabet = getattr(esm.pretrained, model_name)()
    model = model.eval().to(device); conv = alphabet.get_batch_converter()
    out = []
    with torch.no_grad():
        for i, s in enumerate(seqs):
            _, _, toks = conv([(str(i), s[:1022])])
            rep = model(toks.to(device), repr_layers=[33])["representations"][33][0, 1:len(s[:1022]) + 1]
            out.append(rep.mean(0).cpu().numpy())
    return np.stack(out)


def composite_similarity(klifs_sim: np.ndarray, esm_sim: np.ndarray, w_klifs=0.7, w_esm=0.3) -> np.ndarray:
    return w_klifs * np.clip(klifs_sim, 0, 1) + w_esm * np.clip(esm_sim, 0, 1)


def validate_kinase_table(kin_df, tnk1_uniprot):
    """kin_df columns: uniprot_id, gene_name, domain_sequence, klifs_pocket_85."""
    ids = kin_df.uniprot_id.tolist()
    if tnk1_uniprot not in ids or len(ids) != len(set(ids)) or kin_df.uniprot_id.isna().any():
        raise ValueError("Kinase table requires unique IDs and the configured target")
    pockets = kin_df.klifs_pocket_85.tolist()
    if any(not isinstance(s, str) or len(s) != 85 for s in pockets):
        raise ValueError("Each KLIFS pocket must contain 85 positions")
    return ids, pockets


def build_kinase_store(kin_df, tnk1_uniprot, device="cuda", w_klifs=0.7, w_esm=0.3) -> dict:
    ids, pockets = validate_kinase_table(kin_df, tnk1_uniprot)
    klifs = np.stack([klifs_encode(p) for p in pockets])
    t = ids.index(tnk1_uniprot)
    sim_k = np.array([klifs_identity(p, pockets[t]) for p in pockets])
    seqs = kin_df.get("domain_sequence", [])
    has_seqs = len(seqs) == len(ids) and all(
        isinstance(s, str) and len(s) > 50 and set(s) <= (set(KD) | set("XBZUO")) for s in seqs)
    if has_seqs:
        # Failure to embed supplied sequences must surface to the caller.
        esm = esm_embed(list(seqs), device=device)
        norms = np.linalg.norm(esm, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid ESM embeddings")
        en = esm / norms
        S = composite_similarity(sim_k, en @ en[t], w_klifs, w_esm)
        esm_z = (esm - esm.mean(0)) / (esm.std(0) + 1e-6)
        source = "esm2_and_klifs"
    else:
        # A projection of the pocket encodes no additional sequence information.
        if not klifs[t].any():
            raise ValueError("Target has neither usable domain sequences nor a KLIFS pocket")
        esm_z = np.empty((len(ids), 0), dtype=np.float32)
        S = sim_k
        source = "klifs_only"
        print("Complete domain sequences unavailable. Using KLIFS features and pocket similarity only.")
    return {"ids": ids, "esm": esm_z.astype(np.float32), "klifs": klifs,
            "S": S.astype(np.float32), "feature_source": source, "target": tnk1_uniprot}


def save_store(store, path):
    from pathlib import Path
    path = Path(path)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, ids=np.asarray(store["ids"], str), esm=store["esm"], klifs=store["klifs"],
             S=store["S"], feature_source=store["feature_source"], target=store["target"])
    temp.replace(path)


def load_store(path, target=None):
    with np.load(path, allow_pickle=False) as z:
        if "feature_source" not in z or "target" not in z:
            raise ValueError("Unverified legacy kinase features. Rebuild with run_stage3_transfer.py store.")
        store = {"ids": z["ids"].tolist(), "esm": z["esm"], "klifs": z["klifs"], "S": z["S"],
                 "feature_source": str(z["feature_source"].item()), "target": str(z["target"].item())}
    if target is not None and store["target"] != target:
        raise ValueError("Kinase store was built for a different target")
    n = len(store["ids"])
    if (not n or len(set(store["ids"])) != n or store["target"] not in store["ids"]
            or store["feature_source"] not in ("klifs_only", "esm2_and_klifs")
            or store["klifs"].shape != (n, 425) or store["S"].shape != (n,)
            or store["esm"].shape != (n, 0 if store["feature_source"] == "klifs_only" else 1280)
            or not all(np.isfinite(store[k]).all() for k in ("klifs", "esm", "S"))):
        raise ValueError("Malformed kinase feature store")
    return store
