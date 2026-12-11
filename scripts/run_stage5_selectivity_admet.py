"""Stage 5: train the 7 ADMET ensembles; selectivity sanity check on pan-kinase inhibitors."""
import argparse, sys, json
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.context import Ctx
from tnk1.uq.ensemble import Ensemble
from tnk1.selectivity.selectivity import selectivity_stats, sanity_check_pan_kinase


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("admet", "selectivity")); ap.add_argument("--config", default=None)   # None -> tnk1.utils.paths.default_config()
    ap.add_argument("--reference-backend", choices=("ensemble", "selected"), default="ensemble")
    ap.add_argument("--version", default="v3"); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    C = Ctx(a.config, a.version, a.device); cfg = C.cfg
    if a.cmd == "admet":
        from tnk1.admet.admet import train_endpoint
        # epochs comes from the config (admet.epochs); it was pinned at train_endpoint's
        # default of 12 with no way to change it short of editing the function.
        ep = int(cfg["admet"].get("epochs", 12))
        sc = None  # Each endpoint fits and exports its own training-only scaler.
        bundles = {}
        for e in cfg["admet"]["endpoints"]:
            print(f"[admet] training {e} ({cfg['admet']['n_members']} members, {ep} epochs)")
            bundles[e] = train_endpoint(cfg, e, sc, a.device, epochs=ep)
        torch.save(bundles, C.proc / "admet_bundles.pt")
        (C.runs / 'stage5_admet_metrics.json').write_text(json.dumps(
            {e: {'split_method': b['split_method'], 'heldout_metrics': b['heldout_metrics'],
                 'split_sizes': {k: len(v) for k, v in b['split_smiles'].items()}}
             for e, b in bundles.items()}, indent=2), encoding='utf-8')
        print(f"[admet] wrote {C.proc / 'admet_bundles.pt'} with endpoints {sorted(bundles)}")
    elif a.cmd == "selectivity":
        if a.reference_backend == "selected":
            from tnk1.zoo.production import load_bundle
            ens = load_bundle(C, "selected")["predictor"]
        else:
            ens = Ensemble.from_context(C)
        from tnk1.docking.references import reference_panel
        ref = reference_panel(Path(cfg["paths"]["raw"]) / "reference_panel.csv")
        ref["backend"] = a.reference_backend
        names = ref.name
        panel = [C.tnk1] + cfg["offtarget_panel"]
        if len(panel) < 2 or len(set(panel)) != len(panel):
            raise ValueError("Empty or duplicated off-target panel")
        mu_m, _ = ens.predict_members(list(ref.smiles), panel)
        s = selectivity_stats(mu_m[..., 0], mu_m[..., 1:],
                              joint_members=getattr(ens, "joint_member_covariance", True))
        ref["pred_mu_tnk1"] = mu_m[..., 0].mean(axis=0)
        for key in ("mu_sel", "sigma_sel", "fold"):
            ref[key] = s[key]
        checks = sanity_check_pan_kinase(dict(zip(names, ref.mu_sel)))
        ref["pan_kinase_check"] = names.map(checks)
        print(ref)
        if not all(checks.values()):
            print(f"Warning: reference selectivity did not meet the expected sign: {checks}")
        suffix = "_selected" if a.reference_backend == "selected" else ""
        ref.to_csv(C.runs / f"stage5_selectivity_reference{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
