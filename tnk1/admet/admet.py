"""Sec 5.2: seven TDC endpoints, 5-member scaffold-split D-MPNN ensembles (one per endpoint)."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn
from ..models.dmpnn import DMPNNEncoder, to_torch
from ..models.graph import mol_to_graph, collate_graphs

TPP = {"solubility": ("ge", -5.0), "caco2": ("gt", -5.15), "microsome": ("lt", 30.0),
       "cyp3a4": ("lt", 0.35), "cyp2d6": ("lt", 0.35), "herg": ("lt", 0.20), "ames": ("lt", 0.15)}


class ADMETNet(nn.Module):
    def __init__(self, cfg, task):
        super().__init__(); m = cfg["model"]; self.task = task
        self.enc = DMPNNEncoder(m["hidden"], m["depth"], m["dropout"])
        self.ffn = nn.Sequential(nn.Linear(m["hidden"] + m["n_desc"], 300), nn.ReLU(), nn.Dropout(m["dropout"]), nn.Linear(300, 1))
    def forward(self, b, desc): return self.ffn(torch.cat([self.enc(b), desc], 1))[:, 0]


def load_tdc(group, name, seed=42):
    import pandas as pd
    from ..utils.paths import feature_file
    local_p = feature_file("admet_7endpoints.parquet")
    if local_p.exists():
        tdc_col_map = {
            "Solubility_AqSolDB": "aqsol_logS",
            "Caco2_Wang": "caco2_logPapp",
            "Clearance_Microsome_AZ": "clearance_microsome_logCLint",
            "CYP3A4_Veith": "cyp3a4_inhibition",
            "CYP2D6_Veith": "cyp2d6_inhibition",
            "hERG_Karim": "herg_blocker",
            "AMES": "ames_mutagenic"
        }
        col = tdc_col_map.get(name)
        if col:
            from rdkit import Chem
            df = pd.read_parquet(local_p)
            sub = df[["canonical_smiles", col]].dropna().rename(columns={"canonical_smiles": "Drug", col: "Y"})
            sub = sub[sub["Drug"].map(lambda s: Chem.MolFromSmiles(s) is not None)].reset_index(drop=True)
            return scaffold_split(sub, seed)
    from tdc.single_pred import ADME, Tox
    d = (ADME if group == "ADME" else Tox)(name=name)
    s = d.get_split(method="scaffold", seed=seed)
    return s["train"], s["valid"], s["test"]


def scaffold_split(df, seed=42):
    """Keep every scaffold (including acyclic structures) in exactly one partition."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from ..data.splits import balanced_group_folds
    groups = np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
                       for s in df.Drug])
    if len(np.unique(groups)) < 3:
        raise ValueError('ADMET scaffold splitting needs at least three distinct scaffolds')
    fold = balanced_group_folds(groups, min(10, len(np.unique(groups))), seed)
    return tuple(df.loc[mask].reset_index(drop=True) for mask in
                 (fold >= 2, fold == 1, fold == 0))


def train_endpoint(cfg, endpoint, desc_scaler, device="cuda", seeds=(0, 1, 2, 3, 4), epochs=12):
    from ..baselines.features import rdkit_descriptors, DescriptorScaler
    spec = cfg["admet"]["endpoints"][endpoint]; group, name = spec["tdc"]; task = spec["task"]
    tr, va, te = load_tdc(group, name)
    # Endpoint-specific preprocessing must not use its held-out structures.
    n_desc = cfg['model']['n_desc']
    desc_scaler = DescriptorScaler().fit(rdkit_descriptors(list(tr.Drug), n_desc))
    prep = lambda df: ([mol_to_graph(s) for s in df.Drug], desc_scaler.transform(rdkit_descriptors(list(df.Drug), n_desc)), df.Y.values.astype(np.float32))
    (gtr, dtr, ytr), (gva, dva, yva) = prep(tr), prep(va)
    mu_, sd_ = (ytr.mean(), ytr.std() + 1e-6) if task == "reg" else (0.0, 1.0)
    members = []
    for s in seeds[:cfg["admet"]["n_members"]]:
        torch.manual_seed(s); net = ADMETNet(cfg, task).to(device); opt = torch.optim.AdamW(net.parameters(), 1e-3)
        lossf = nn.MSELoss() if task == "reg" else nn.BCEWithLogitsLoss(); best, bs = 1e9, None
        for ep in range(epochs):
            net.train(); perm = np.random.RandomState(s * 1000 + ep).permutation(len(gtr))
            for i in range(0, len(perm), 128):
                ix = perm[i:i + 128]; b = to_torch(collate_graphs([gtr[j] for j in ix]), device)
                y = torch.tensor((ytr[ix] - mu_) / sd_, device=device)
                loss = lossf(net(b, torch.tensor(dtr[ix], device=device)), y); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                b = to_torch(collate_graphs(gva), device); p = net(b, torch.tensor(dva, device=device))
                v = float(lossf(p, torch.tensor((yva - mu_) / sd_, device=device)))
            if v < best: best, bs = v, {k: x.clone() for k, x in net.state_dict().items()}
        net.load_state_dict(bs); members.append(net.eval())
    bundle = {"members": members, "task": task, "mu": mu_, "sd": sd_,
            "desc_scaler": desc_scaler, 'n_desc': n_desc, 'split_method': 'scaffold',
            'split_smiles': {'train': list(tr.Drug), 'valid': list(va.Drug), 'test': list(te.Drug)}}
    # Evaluate once after model selection; test labels never affect fitting.
    pred, _ = predict_endpoint(bundle, list(te.Drug), desc_scaler, device)
    y_test = te.Y.values.astype(float)
    if task == 'reg':
        from ..uq.metrics import full_report
        bundle['heldout_metrics'] = full_report(y_test, pred)
    else:
        from sklearn.metrics import roc_auc_score, brier_score_loss
        bundle['heldout_metrics'] = {'n': len(te), 'brier': float(brier_score_loss(y_test, pred)),
            'roc_auc': float(roc_auc_score(y_test, pred)) if len(np.unique(y_test)) == 2 else None}
    return bundle


@torch.no_grad()
def predict_endpoint(bundle, smiles, desc_scaler, device="cuda", chunk_size=512):
    from ..baselines.features import rdkit_descriptors
    desc_scaler = bundle.get('desc_scaler', desc_scaler)
    if desc_scaler is None:
        raise ValueError('ADMET model has no fitted descriptor scaler')
    n_desc = bundle.get('n_desc', len(desc_scaler.med))
    members = [m.to(device).eval() for m in bundle["members"]]
    if len(smiles) <= chunk_size:
        b = to_torch(collate_graphs([mol_to_graph(s) for s in smiles]), device)
        d = torch.tensor(desc_scaler.transform(rdkit_descriptors(smiles, n_desc)), dtype=torch.float32, device=device)
        outs = np.stack([m(b, d).cpu().numpy() for m in members])
        if bundle["task"] == "cls": outs = 1 / (1 + np.exp(-outs))
        else: outs = outs * bundle["sd"] + bundle["mu"]
        return outs.mean(0), outs.std(0)
    
    means, stds = [], []
    for i in range(0, len(smiles), chunk_size):
        chunk = smiles[i:i + chunk_size]
        b = to_torch(collate_graphs([mol_to_graph(s) for s in chunk]), device)
        d = torch.tensor(desc_scaler.transform(rdkit_descriptors(chunk, n_desc)), dtype=torch.float32, device=device)
        outs = np.stack([m(b, d).cpu().numpy() for m in members])
        if bundle["task"] == "cls": outs = 1 / (1 + np.exp(-outs))
        else: outs = outs * bundle["sd"] + bundle["mu"]
        means.append(outs.mean(0))
        stds.append(outs.std(0))
    return np.concatenate(means), np.concatenate(stds)


def tpp_pass(endpoint, value) -> bool:
    op, thr = TPP[endpoint]
    return {"ge": value >= thr, "gt": value > thr, "lt": value < thr}[op]
