"""Stage 3: python scripts/run_stage3_transfer.py {store|pretrain|lambda|ablate} [--device cuda]"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.context import Ctx
from tnk1.utils.common import seed_everything
from tnk1.models import kinase_features as KF
from tnk1.models.ablations import ABLATIONS
from tnk1.models.pipeline import kinome_stage, finetune_tnk1, loko_tune_lambda, _mk
from tnk1.models.trainer import predict
from tnk1.uq.metrics import full_report


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["store", "pretrain", "lambda", "ablate"]); ap.add_argument("--config", default=None)   # None -> tnk1.utils.paths.default_config()
    ap.add_argument("--version", default="v3"); ap.add_argument("--device", default="cuda"); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    C = Ctx(a.config, a.version, a.device); cfg = C.cfg; proc = C.proc
    ssl = proc / "ssl_encoder.pt"

    if a.cmd == "store":
        kin = pd.read_csv(cfg["data"]["kinase_table"])
        KF.save_store(KF.build_kinase_store(kin, C.tnk1, a.device, cfg["kinome_train"]["sim_klifs"], cfg["kinome_train"]["sim_esm"]), proc / "kinase_store.npz")
        store = C.store
        S = dict(zip(store["ids"], store["S"]))
        print(store["feature_source"], sorted(S.items(), key=lambda x: -x[1])[:10])

    elif a.cmd == "pretrain":
        from tnk1.models.pretrain import pretrain
        p = Path(cfg["data"]["chembl_unlabelled_smiles"])
        if not p.exists():
            from tnk1.utils.paths import feature_file
            feat_p = feature_file("unique_molecules_788k.parquet")
            if feat_p.exists():
                print(f"Exporting unlabelled SMILES from {feat_p} to {p}...")
                p.parent.mkdir(parents=True, exist_ok=True)
                df_feat = pd.read_parquet(feat_p, columns=["canonical_smiles"])
                df_feat["canonical_smiles"].dropna().to_csv(p, index=False, header=False)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                C.df["smiles"].drop_duplicates().to_csv(p, index=False, header=False)
        smi = [l.split()[0] for l in open(p)]
        pretrain(cfg, smi, C.desc_scaler(), ssl, a.device)

    elif a.cmd == "lambda":
        store = C.store
        related = [u for u in cfg["targets"]["focus_kinases"].values() if u in store["ids"]]
        best, res = loko_tune_lambda(cfg, C.kinome_train_df(), store, None, C.ssl_checkpoint(),
                                     related, a.device, desc_factory=C.desc_store)
        pd.Series(res).to_csv(C.runs / "loko_lambda.csv"); print("best lambda", best)

    elif a.cmd == "ablate":
        store, ssl, rows = C.store, C.ssl_checkpoint(), []
        ids = list(ABLATIONS) if not a.only else list(dict.fromkeys(a.only))
        if set(ids) - ABLATIONS.keys():
            ap.error("Unknown ablation id")
        if ssl is None and "A1" in ids:
            if a.only:
                ap.error("A1 requires explicit transductive SSL and a matching checkpoint")
            ids.remove("A1")
            print("Skipping SSL-only A1. Other arms use no global SSL checkpoint.")
        for fold in C.splits["cv"]:
            inner = fold["inner"][0]
            kin_df = C.kinome_train_df(held_out=set(fold["test"]) | set(inner["val"]))
            ds = C.desc_store(kin_df)
            tr_all = C.tnk1_rows(fold["train"])
            te = C.tnk1_rows(fold["test"], censored=False)
            for aid in ids:
                spec = ABLATIONS[aid]
                for seed in cfg["seeds"]:
                    seed_everything(seed)
                    tr = tr_all if spec["l2sp"] else tr_all[tr_all.censored == 0]          # censored loss only in A7
                    trn = tr[tr.inchikey_block1.isin(inner["train"])]
                    va = tr[tr.inchikey_block1.isin(inner["val"])]
                    if spec["kinome"] is None:
                        mini = {"ids": [C.tnk1], "esm": np.zeros((1, 1), np.float32), "klifs": np.zeros((1, 1), np.float32)}
                        tmp = dict(cfg); tmp["model"] = {**cfg["model"], "design": "A"}
                        from tnk1.models.model import KinomeModel
                        model = KinomeModel(tmp, mini, design="A", n_kinases=1).to(a.device)
                        if spec["ssl"]:
                            model.enc.load_state_dict(torch.load(ssl, map_location=a.device, weights_only=True))
                        # Start scratch and SSL-only heads at the exact training mean.
                        with torch.no_grad():
                            model.head[-1].bias.fill_(float(trn.pact.mean()))
                        st = mini
                    else:
                        lam = cfg["kinome_train"]["lambda_sim"] if spec["weighting"] else 0.0
                        kcfg = cfg if spec["weighting"] else {**cfg, "kinome_train": {**cfg["kinome_train"], "cap_n": 10**9}}
                        model = kinome_stage(kcfg, kin_df, store, ds, ssl if spec["ssl"] else None, spec["kinome"], lam, seed, a.device)
                        st = store
                    if spec["finetune"]:
                        model = finetune_tnk1(cfg, model, trn, va, st, ds, a.device, seed, use_l2sp=spec["l2sp"], three_phase=spec["three_phase"],
                                              loss_mode="nll" if spec["l2sp"] else "huber")
                    kmap = {u: i for i, u in enumerate(st["ids"])}
                    mu, _ = predict(model, _mk(te, kmap, ds), a.device)
                    rep = full_report(te.pact.values, mu)
                    resid = np.asarray(mu, float) - np.asarray(te.pact.values, float)
                    rep["bias"] = float(resid.mean())
                    rep["resid_sd"] = float(resid.std())
                    rep["offset_suspect"] = bool(abs(rep["bias"]) > 1.0
                                                 and abs(rep["bias"]) > 2.0 * rep["resid_sd"])
                    rows.append({"ablation": aid, "seed": seed, "fold": fold["outer"],
                                 "ssl_used": bool(spec["ssl"] and ssl), **rep})
                    print(rows[-1])
        res = pd.DataFrame(rows); res.to_csv(C.runs / "stage3_ablation_raw.csv", index=False)
        agg = res.groupby("ablation")[["rmse", "mae", "spearman", "pearson", "bias", "resid_sd"]].agg(["mean", "std"])
        agg[("offset_suspect", "any")] = res.groupby("ablation")["offset_suspect"].any()
        agg.to_csv(C.runs / "stage3_ablation.csv"); print(agg)
        if res.offset_suspect.any():
            print("Large training offsets detected. Inspect stage3_ablation_raw.csv.")


if __name__ == "__main__":
    main()
