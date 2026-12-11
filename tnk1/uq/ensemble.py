"""Heteroscedastic deep ensemble (M=10) wrapper: training, persistence and member-level inference."""
from __future__ import annotations
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np, torch
from ..models.model import KinomeModel
from ..models.data import LabelledSet, DescStore
from ..models.trainer import predict
from ..models.pipeline import kinome_stage, finetune_tnk1
from ..utils.common import seed_everything, sha256_file


def training_identity(ctx):
    """Bind training, OOF and calibration to the same data, features and recipe."""
    cfg = ctx.cfg
    ssl = ctx.ssl_checkpoint()
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for folder in ("models", "transfer", "uq", "baselines"):
        for path in sorted((root / folder).glob("*.py")):
            h.update(path.read_bytes())
    for path in (root / "context.py", root / "data/splits.py",
                 root.parent / "scripts/run_stage4_uq.py"):
        h.update(path.read_bytes())
    return {
        "schema": 1, "target": ctx.tnk1, "dataset": ctx.sha, "version": ctx.version,
        "splits": hashlib.sha256(json.dumps(ctx.splits, sort_keys=True).encode()).hexdigest(),
        "store": sha256_file(ctx.proc / "kinase_store.npz"),
        "ssl": sha256_file(ssl) if ssl else None, "source": h.hexdigest(),
        "recipe": hashlib.sha256(json.dumps(
            {k: cfg.get(k) for k in ("model", "kinome_train", "finetune", "uq", "data", "splits")},
            sort_keys=True, default=str).encode()).hexdigest(),
    }


def _write_atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def train_member(cfg, kin_df, tnk1_train, tnk1_val, store, desc_store, ssl_ckpt, seed, device, shared_ckpt=None, log=None):
    seed_everything(seed)
    if cfg["uq"]["independent_kinome_training"] or shared_ckpt is None:
        model = kinome_stage(cfg, kin_df, store, desc_store, ssl_ckpt, "B", seed=seed, device=device, log=log)
    else:
        model = KinomeModel(cfg, store, design="B").to(device)
        state = (torch.load(shared_ckpt, map_location=device, weights_only=True)
                 if isinstance(shared_ckpt, (str, Path)) else shared_ckpt)
        model.load_state_dict(state)
    seed_everything(seed)
    return finetune_tnk1(cfg, model, tnk1_train, tnk1_val, store, desc_store, device,
                         seed, log, use_l2sp=True, loss_mode="nll")


def iter_members(cfg, kin_df, train, val, store, desc, ssl, device, count, seed,
                 log=None, shared_ckpt=None):
    """Share only a pre-adaptation trunk, and only within this training split."""
    if count < 1:
        raise ValueError("At least one ensemble member is required")
    if not cfg["uq"]["independent_kinome_training"] and shared_ckpt is None:
        seed_everything(seed)
        trunk = kinome_stage(cfg, kin_df, store, desc, ssl, "B", seed=seed, device=device, log=log)
        shared_ckpt = {k: v.detach().cpu().clone() for k, v in trunk.state_dict().items()}
        del trunk
    for index in range(count):
        yield train_member(cfg, kin_df, train, val, store, desc, ssl, seed + index,
                           device, shared_ckpt, log)


def train_ensemble(cfg, kin_df, tnk1_train, tnk1_val, store, desc_store, ssl_ckpt,
                   out_dir, device="cuda", log=None, shared_ckpt=None, *, identity=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    members = iter_members(cfg, kin_df, tnk1_train, tnk1_val, store, desc_store,
                           ssl_ckpt, device, cfg["uq"]["n_members"], 1000, log, shared_ckpt)
    files = {}
    for index, member in enumerate(members):
        path = out / f"member_{index:02d}.pt"
        temp = path.with_suffix(".tmp")
        torch.save(member.state_dict(), temp)
        temp.replace(path)
        files[path.name] = sha256_file(path)
    scaler = out / "descriptor_scaler.pkl"
    _write_atomic(scaler, pickle.dumps(desc_store.scaler))
    manifest = {"identity": identity, "members": files, "scaler": sha256_file(scaler),
                "kinases": [str(k) for k in store["ids"]]}
    _write_atomic(out / "manifest.json", json.dumps(manifest, indent=2).encode())
    return out


class Ensemble:
    @classmethod
    def from_context(cls, ctx):
        return cls(ctx.cfg, ctx.store, None, ctx.proc / "ensemble", ctx.device,
                   identity=training_identity(ctx))

    def __init__(self, cfg, store, desc_store, ckpt_dir, device="cuda", *, identity=None):
        root = Path(ckpt_dir)
        path = root / "manifest.json"
        if not path.is_file():
            raise ValueError("Missing ensemble manifest. Rebuild Stage 4 train before inference.")
        manifest = json.loads(path.read_text())
        self.manifest_sha = sha256_file(path)
        if identity is not None and manifest["identity"] != identity:
            raise ValueError("Stale ensemble. Rebuild Stage 4 with the current data and configuration.")
        if manifest["kinases"] != [str(k) for k in store["ids"]]:
            raise ValueError("Kinase store order differs from the training checkpoint")
        count = int(cfg["uq"]["n_members"])
        names = [f"member_{i:02d}.pt" for i in range(count)]
        if not names or set(names) != set(manifest["members"]):
            raise ValueError("Ensemble member count does not match configuration")
        scaler = root / "descriptor_scaler.pkl"
        if sha256_file(scaler) != manifest["scaler"]:
            raise ValueError("Descriptor scaler differs from the training checkpoint")
        self.cfg, self.store, self.device = cfg, store, device
        self.desc = DescStore(pickle.loads(scaler.read_bytes()))
        self.kmap = {u: i for i, u in enumerate(store["ids"])}
        self.members = []
        for name in names:
            f = root / name
            if sha256_file(f) != manifest["members"][name]:
                raise ValueError(f"Stale or incomplete ensemble member: {name}")
            m = KinomeModel(cfg, store, design="B").to(device)
            m.load_state_dict(torch.load(f, map_location=device, weights_only=True))
            self.members.append(m.eval())

    def predict_members(self, smiles, uniprots, assay_idx=0):
        """-> mu (M, n, K), logvar (M, n, K) for every compound x kinase."""
        n, K = len(smiles), len(uniprots)
        S = [s for s in smiles for _ in uniprots]; U = [u for _ in smiles for u in uniprots]
        assays = np.asarray(assay_idx)
        if assays.ndim == 0:
            assays = np.full(n, assays.item())
        if assays.shape != (n,) or assays.dtype.kind not in "iu" or ((assays < -1) | (assays >= 3)).any():
            raise ValueError("Supply one valid assay index per molecule or one scalar")
        ds = LabelledSet(S, [self.kmap[u] for u in U], np.repeat(assays, K), np.zeros(len(S)),
                         np.zeros(len(S)), np.ones(len(S)), self.desc)
        mus, lvs = [], []
        for m in self.members:
            mu, lv = predict(m, ds, self.device); mus.append(mu.reshape(n, K)); lvs.append(lv.reshape(n, K))
        return np.stack(mus), np.stack(lvs)

    @torch.no_grad()
    def latent(self, smiles):
        """Member-0 z_mol(300)+desc(200) for AD computation."""
        from ..models.data import make_collate
        ds = LabelledSet(smiles, np.zeros(len(smiles), int), np.zeros(len(smiles), int), np.zeros(len(smiles)),
                         np.zeros(len(smiles)), np.ones(len(smiles)), self.desc)
        fn, out = make_collate(ds, self.device), []
        for i in range(0, len(smiles), 512):
            b, desc, *_ = fn(np.arange(i, min(i + 512, len(smiles))))
            out.append(torch.cat([self.members[0].enc(b), desc], 1).cpu())
        return torch.cat(out).numpy()
