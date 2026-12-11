"""Train, cross-fit, calibrate or explicitly evaluate the TNK1 ensemble."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.baselines.features import morgan_count
from tnk1.context import Ctx
from tnk1.models.data import assay_index
from tnk1.models.pipeline import _mk
from tnk1.models.trainer import predict
from tnk1.uq.applicability import ApplicabilityDomain
from tnk1.uq.calibration import Calibrator
from tnk1.uq.decomposition import decompose
from tnk1.uq.ensemble import Ensemble, iter_members, train_ensemble, training_identity, _write_atomic
from tnk1.uq.metrics import full_report
from tnk1.utils.common import sha256_file


def training_data(ctx, keys, validation, test=()):
    validation = set(validation)
    kin = ctx.kinome_train_df(held_out=validation | set(test))
    train = ctx.tnk1_rows(set(keys) - validation)
    val = ctx.tnk1_rows(validation)
    if train.empty or val.empty or not (val.censored == 0).any():
        raise ValueError("A nonempty training split and exact validation labels are required")
    return kin, train, val, ctx.desc_store(kin)


def fold_rows(ctx, fold):
    dev = ctx.tnk1_rows(ctx.dev_keys, censored=False)
    indices = np.flatnonzero(dev.inchikey_block1.isin(fold["test"]))
    te = dev.iloc[indices]
    return pd.DataFrame({"fold": fold["outer"], "row": indices, "key": te.inchikey_block1.values,
                         "smiles": te.smiles.values, "assay": te.standard_type.values,
                         "scaffold": te.scaffold.values, "y": te.pact.to_numpy(dtype=float)})


def predict_fold(ctx, store, fold, count):
    kin, tr, va, ds = training_data(ctx, fold["train"], fold["inner"][0]["val"], fold["test"])
    rows = fold_rows(ctx, fold)
    te = ctx.tnk1_rows(fold["test"], censored=False)
    lab = _mk(te, {u: i for i, u in enumerate(store["ids"])}, ds)
    members = iter_members(ctx.cfg, kin, tr, va, store, ds, ctx.ssl_checkpoint(),
                           ctx.device, count, 5000 + 1000 * fold["outer"])
    # Score each trained member immediately. No temporary checkpoint directory
    # can contribute stale members from an interrupted or concurrent run.
    mu, lv = zip(*(predict(member, lab, ctx.device) for member in members))
    stats = decompose(np.stack(mu), np.stack(lv))
    for key in ("mu", "sigma_tot", "sigma_epi", "sigma_ale"):
        rows[key] = stats[key]
    return rows


def read_oof(ctx, path):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["identity"] != training_identity(ctx) or meta["sha256"] != sha256_file(path):
        raise ValueError("Stale OOF predictions. Rerun Stage 4 oof.")
    expected = pd.concat([fold_rows(ctx, f) for f in ctx.splits["cv"]], ignore_index=True)
    rows = pd.read_csv(path, keep_default_na=False, dtype={"key": str, "scaffold": str})
    pd.testing.assert_frame_equal(rows[expected.columns], expected, check_dtype=False,
                                  check_exact=False, check_categorical=False, atol=1e-7, rtol=1e-7)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["train", "oof", "calibrate", "compare"])
    ap.add_argument("--config")
    ap.add_argument("--version", default="v3")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    ctx = Ctx(a.config, a.version, a.device)
    cfg = ctx.cfg
    uq = cfg["uq"]
    path = ctx.runs / "stage4_oof_predictions.csv"
    if a.cmd == "train":
        kin, tr, va, ds = training_data(ctx, ctx.dev_keys, ctx.splits["cv"][0]["inner"][0]["val"])
        train_ensemble(cfg, kin, tr, va, ctx.store, ds, ctx.ssl_checkpoint(),
                       ctx.proc / "ensemble", a.device, identity=training_identity(ctx))
    elif a.cmd == "oof":
        count = int(uq.get("oof_members", uq["n_members"]))
        store = ctx.store
        frames = [predict_fold(ctx, store, f, count) for f in ctx.splits["cv"]]
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        path.with_suffix(".json").write_text(json.dumps({
            "identity": training_identity(ctx), "sha256": sha256_file(path),
            "members_per_fold": count, "evaluation": "development_scaffold_cv"
        }, indent=2))
    elif a.cmd == "calibrate":
        oof = read_oof(ctx, path)
        ens = Ensemble.from_context(ctx)
        cal = Calibrator(uq["alpha"]).fit(oof.y.values, oof.mu.values, oof.sigma_tot.values,
                                          groups=oof.scaffold.values)
        val = set(ctx.splits["cv"][0]["inner"][0]["val"])
        tr = ctx.tnk1_rows(ctx.dev_keys - val, censored=False)
        ad = ApplicabilityDomain(uq["ad_k"], uq["ad_percentile"]).fit(
            ens.latent(list(tr.smiles)), morgan_count(tr.smiles))
        cal.ensemble_sha = ad.ensemble_sha = ens.manifest_sha
        _write_atomic(ctx.proc / "calibrator.pkl", pickle.dumps(cal))
        _write_atomic(ctx.proc / "ad.pkl", pickle.dumps(ad))
        print(f"Empirical OOF calibration: tau={cal.tau:.3f} q_hat={cal.q:.3f}")
    else:
        ens = Ensemble.from_context(ctx)
        cal = pickle.loads((ctx.proc / "calibrator.pkl").read_bytes())
        if getattr(cal, "ensemble_sha", None) != ens.manifest_sha:
            raise ValueError("Stale calibrator. Rerun Stage 4 calibrate.")
        te = ctx.tnk1_rows(ctx.test_keys, censored=False)
        mu, lv = ens.predict_members(list(te.smiles), [ctx.tnk1], assay_index(te.standard_type))
        d = decompose(mu[..., 0], lv[..., 0])
        y = te.pact.values
        rep = {"ensemble_raw": full_report(y, d["mu"], d["sigma_tot"]),
               "ensemble_cal": full_report(y, d["mu"], cal.sigma(d["sigma_tot"]))}
        lo, hi = cal.interval(d["mu"], d["sigma_tot"])
        rep["ensemble_conformal"] = {"n": len(y), "interval_coverage": float(np.mean((y >= lo) & (y <= hi))),
                                      "mean_interval_width": float(np.mean(hi - lo)),
                                      "nominal_coverage": 1 - cal.alpha}
        lab = _mk(te, ens.kmap, ens.desc)
        draws = [predict(ens.members[0], lab, a.device, mc_dropout=True) for _ in range(uq["mc_dropout_T"])]
        mc = decompose(*[np.stack(v) for v in zip(*draws)])
        rep["mc_dropout"] = full_report(y, mc["mu"], mc["sigma_tot"])
        pd.DataFrame(rep).T.to_csv(ctx.runs / "stage4_uq_comparison.csv")
        print(pd.DataFrame(rep).T.round(3))


if __name__ == "__main__":
    main()
