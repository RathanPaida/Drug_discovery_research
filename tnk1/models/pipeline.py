"""Stage 3 orchestration: kinome multi-task training (Design A/B), LOKO lambda tuning, 3-phase TNK1 fine-tuning."""
from __future__ import annotations
import numpy as np, pandas as pd, torch
from .model import KinomeModel
from .data import LabelledSet, assay_index
from .trainer import run_epochs, predict
from .weighting import sample_weights
from ..uq.metrics import full_report


def _mk(df, kin_idx_map, desc_store, weights=None, tau=5.0):
    if df.empty or not df.uniprot_id.isin(kin_idx_map).all():
        raise ValueError("No labelled rows or kinase missing from the feature store")
    y = np.where((df.censored.values == 1) & df.pact.isna().values, tau, df.pact.values)
    if not np.isfinite(y).all() or not df.censored.isin([0, 1]).all():
        raise ValueError("Invalid activity values or censor flags")
    w = df.weight.values if weights is None else weights * df.weight.values
    if not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise ValueError("Invalid training row weights")
    return LabelledSet(df.smiles.values, df.uniprot_id.map(kin_idx_map).values, assay_index(df.standard_type.values),
                       y, df.censored.values, w, desc_store)


def kinome_stage(cfg, df, store, desc_store, ssl_ckpt=None, design=None, lam=None, seed=42, device="cuda",
                 val_frac_groups=0.05, log=None, head_type="gauss"):
    """Sub-stage 2 + 3: multi-task kinome training with similarity weights, majority cap, censored loss."""
    from ..data.splits import balanced_group_folds
    k = cfg["kinome_train"]; lam = k["lambda_sim"] if lam is None else lam
    kmap = {u: i for i, u in enumerate(store["ids"])}
    df = df[df.uniprot_id.isin(kmap)].reset_index(drop=True)
    fold = balanced_group_folds(df.scaffold.values, int(1 / val_frac_groups), seed) == 0
    if not fold.any() or fold.all():
        raise ValueError("Kinome training requires at least two scaffold groups")
    S = dict(zip(store["ids"], store["S"]))
    N = df.loc[~fold, "uniprot_id"].value_counts().to_dict()
    w = sample_weights(df.uniprot_id.values, S, N, lam, k["cap_n"])
    tr, va = _mk(df[~fold], kmap, desc_store, w[~fold]), _mk(df[fold], kmap, desc_store, w[fold])
    torch.manual_seed(seed)
    model = KinomeModel(cfg, store, design=design, head_type=head_type).to(device)
    if ssl_ckpt:
        # The SSL encoder is a config-DEPENDENT artifact: its weight shapes are fixed by
        # model.hidden / model.depth / model.n_desc at the time it was pretrained. Loading
        # it with a bare load_state_dict meant that changing any of those in the config
        # produced a 10-line torch size-mismatch dump from inside nn.Module, naming tensor
        # shapes but never the actual problem -- that the checkpoint and the config describe
        # different architectures. Say so, and say what to do about it.
        _sd = torch.load(ssl_ckpt, map_location=device)
        try:
            model.enc.load_state_dict(_sd)
        except RuntimeError as e:
            ck_hidden = tuple(_sd["W_m.weight"].shape)[0] if "W_m.weight" in _sd else "?"
            raise RuntimeError(
                f"the pretrained SSL encoder at {ssl_ckpt} does not match this config.\n"
                f"  checkpoint trunk width : {ck_hidden}\n"
                f"  config model.hidden    : {cfg['model']['hidden']}\n"
                f"  config model.n_desc    : {cfg['model']['n_desc']}\n"
                f"Either re-run `make pretrain` with the current config, or delete\n"
                f"{ssl_ckpt} to train the trunk from scratch (the kinome stage does not\n"
                f"require SSL initialisation). Original error:\n{e}"
            ) from e
    opt = torch.optim.AdamW(model.parameters(), lr=k["lr"], weight_decay=k["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, k["epochs"])
    run_epochs(model, tr, va, device, k["epochs"], opt, sched, "huber", k["huber_delta"], k["cens_weight"],
               patience=8, batch_size=k["batch_size"], seed=seed, log=log)
    return model


def finetune_tnk1(cfg, model, tnk1_train: pd.DataFrame, tnk1_val: pd.DataFrame | None, store, desc_store,
                  device="cuda", seed=42, log=None, use_l2sp=True, three_phase=True, loss_mode=None):
    """Sec 3.5. Phase 1: linear probe (head only, lr 3e-4, 15 ep). Phase 2: unfreeze last MP layer (W_m) +
    readout (W_a, attention, norm) with discriminative LRs (1e-5 enc / 1e-4 head), cosine, early stopping.
    Phase 3 (L2-SP anchor to theta0) is applied as a regulariser throughout phases 1-2."""
    ft = cfg["finetune"]; mode = loss_mode or ft["loss"]
    kmap = {u: i for i, u in enumerate(store["ids"])}
    tr, va = _mk(tnk1_train, kmap, desc_store), (_mk(tnk1_val, kmap, desc_store) if tnk1_val is not None and len(tnk1_val) else None)
    ref = {n: p.detach().clone() for n, p in model.named_parameters()} if use_l2sp else None
    alphas = {"enc": ft["alpha_enc"], "head": ft["alpha_head"]}
    set_grad = lambda ps, flag: [p.requires_grad_(flag) for p in ps]

    if three_phase:
        set_grad(model.parameters(), False); set_grad(model.head_params(), True)
        opt = torch.optim.AdamW(model.head_params(), lr=ft["phase1"]["lr_head"])
        run_epochs(model, tr, va, device, ft["phase1"]["epochs"], opt, None, mode, ref_state=ref, alphas=alphas,
                   batch_size=32, seed=seed, log=log)
    set_grad(model.parameters(), False)
    mp_tail = list(model.enc.W_m.parameters()) + list(model.enc.W_a.parameters()) + list(model.enc.attn.parameters()) + list(model.enc.norm.parameters())
    if not three_phase:
        # Plain fine-tuning and scratch controls must also train the input projection.
        mp_tail = model.encoder_params() + model.kproj_params()
    set_grad(mp_tail + model.head_params(), True)
    p2 = ft["phase2"]
    opt = torch.optim.AdamW([{"params": mp_tail, "lr": p2["lr_enc"]}, {"params": model.head_params(), "lr": p2["lr_head"]}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, p2["epochs"])
    run_epochs(model, tr, va, device, p2["epochs"], opt, sched, mode, ref_state=ref, alphas=alphas,
               patience=p2["patience"], batch_size=32, seed=seed, log=log)
    set_grad(model.parameters(), True)
    return model


def loko_tune_lambda(cfg, df, store, desc_store, ssl_ckpt, related: list[str], device="cuda", *, desc_factory=None):
    """Pick lambda in {0,1,3,10} maximising mean zero-shot Spearman on held-out *related* kinases (excluding TNK1)."""
    target = cfg["targets"]["tnk1"]
    df = df[df.uniprot_id != target]
    related = [u for u in dict.fromkeys(related) if u != target and u in store["ids"]
               and df.loc[(df.uniprot_id == u) & (df.censored == 0), "pact"].nunique() > 1
               and ((df.uniprot_id == u) & (df.censored == 0)).sum() >= 3]
    if not related:
        raise ValueError("No eligible non-TNK1 donor for leave-one-kinase-out tuning")
    scores = {lam: [] for lam in cfg["kinome_train"]["lambda_grid"]}
    kmap = {u: i for i, u in enumerate(store["ids"])}
    for held in related:
        train = df[df.uniprot_id != held]
        te = df[(df.uniprot_id == held) & (df.censored == 0)]
        ds = desc_factory(train) if desc_factory is not None else desc_store
        for lam in scores:
            m = kinome_stage(cfg, train, store, ds, ssl_ckpt, "B", lam, device=device)
            mu, _ = predict(m, _mk(te, kmap, ds), device)
            rho = full_report(te.pact.values, mu)["spearman"]
            scores[lam].append(float(rho) if np.isfinite(rho) else 0.0)
    res = {lam: float(np.mean(values)) for lam, values in scores.items()}
    return max(res, key=res.get), res
