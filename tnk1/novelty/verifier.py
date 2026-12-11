"""Screen exact registry matches, local connectivity and fingerprint similarity."""
from __future__ import annotations
import json
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey


class NoveltyVerifier:
    def __init__(self, feature_store_dir: Optional[Path] = None):
        """
        Initializes the NoveltyVerifier with local feature stores if available.
        """
        if feature_store_dir is None:
            from ..utils.paths import features_dir
            self.feat_dir = features_dir()
        else:
            self.feat_dir = Path(feature_store_dir)

        self.known_inchikeys: Set[str] = set()
        self.known_inchikeys14: Set[str] = set()
        self.packed_fps: Optional[np.ndarray] = None
        # Per-store load outcome: "ok" | "absent" | "error: ..." . A novelty verdict is only
        # trustworthy if the stores it rests on actually loaded, so this is recorded rather
        # than swallowed (the previous bare `except: pass` left an EMPTY known-key set,
        # which makes every molecule look novel).
        self.store_status: Dict[str, str] = {}
        self._store_rows = None
        self._load_local_store()

    @property
    def local_store_loaded(self) -> bool:
        """True only if the 788k key store loaded and is non-empty."""
        return (self.store_status.get("inchikeys") == "ok"
                and self.store_status.get("tnk1_curated") == "ok"
                and bool(self.known_inchikeys) and bool(self.known_inchikeys14))

    @property
    def fingerprints_loaded(self) -> bool:
        return self.store_status.get("fingerprints") == "ok" and self.packed_fps is not None

    def _load_local_store(self):
        """Loads known InChIKeys from local feature store, recording the outcome of each load."""
        p_parq = self.feat_dir / "unique_molecules_788k.parquet"
        if not p_parq.exists():
            self.store_status["inchikeys"] = "absent"
        else:
            try:
                df = pd.read_parquet(p_parq, columns=["inchikey", "inchikey14"])
                if (df.empty or df.isna().any().any() or not df.inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]").all()
                        or not df.inchikey.str[:14].eq(df.inchikey14).all()):
                    raise ValueError("Empty or inconsistent InChIKey store")
                self._store_rows = len(df)
                self.known_inchikeys = set(df["inchikey"].dropna())
                self.known_inchikeys14 = set(df["inchikey14"].dropna())
                self.store_status["inchikeys"] = "ok" if self.known_inchikeys else "error: store empty"
            except Exception as e:
                self.store_status["inchikeys"] = f"error: {type(e).__name__}: {e}"

        p_tnk1 = self.feat_dir / "tnk1_curated.parquet"
        if not p_tnk1.exists():
            self.store_status["tnk1_curated"] = "absent"
        else:
            try:
                df_tnk1 = pd.read_parquet(p_tnk1)
                if df_tnk1.empty or df_tnk1.canonical_smiles.isna().any():
                    raise ValueError("Missing curated reference structures")
                for s in df_tnk1["canonical_smiles"]:
                    m = Chem.MolFromSmiles(s)
                    ik = Chem.MolToInchiKey(m) if m is not None else None
                    if not ik:
                        raise ValueError("Invalid curated reference structure")
                    self.known_inchikeys.add(ik)
                    self.known_inchikeys14.add(ik[:14])
                self.store_status["tnk1_curated"] = "ok"
            except Exception as e:
                self.store_status["tnk1_curated"] = f"error: {type(e).__name__}: {e}"

        p_fps = self.feat_dir / "unique_molecules_fingerprints_2048bit.npz"
        if not p_fps.exists():
            self.store_status["fingerprints"] = "absent"
        else:
            try:
                with np.load(p_fps, allow_pickle=False) as data:
                    packed = data["packed_fps_256bytes"]
                if (packed.dtype != np.uint8 or packed.shape != (self._store_rows, 256)
                        or not len(packed) or not packed.any()):
                    raise ValueError("Fingerprint matrix does not match the key store")
                self.packed_fps = packed
                self.store_status["fingerprints"] = "ok"
            except Exception as e:
                self.store_status["fingerprints"] = f"error: {type(e).__name__}: {e}"

    def require_stores(self) -> None:
        """Raise unless every local store needed for a defensible novelty claim is loaded."""
        bad = {k: v for k, v in self.store_status.items() if v != "ok"}
        if bad:
            raise RuntimeError(
                f"local novelty stores not usable: {bad} (feature dir: {self.feat_dir}). "
                "Refusing to report novelty from an incomplete reference set."
            )

    @staticmethod
    def smiles_to_inchikey(smiles: str) -> Tuple[Optional[str], Optional[str]]:
        """Converts canonical SMILES to (InChIKey, InChIKey14)."""
        if not isinstance(smiles, str) or not smiles.strip() or "." in smiles or "*" in smiles:
            return None, None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumHeavyAtoms():
            return None, None
        inchi = MolToInchi(mol)
        if not inchi:
            return None, None
        key = InchiToInchiKey(inchi)
        return key, key[:14] if key else None

    def check_local(self, inchikey: str) -> Dict[str, bool]:
        """Checks if InChIKey or its skeletal 14-char hash is in the local database."""
        ik14 = inchikey[:14] if inchikey else ""
        return {
            "in_local_exact": inchikey in self.known_inchikeys,
            "in_local_skeleton": ik14 in self.known_inchikeys14,
        }

    @staticmethod
    def check_pubchem_batch(inchikeys: List[str], timeout: int = 15) -> Dict[str, Optional[bool]]:
        """
        Batch-queries PubChem PUG REST API for a list of InChIKeys.

        Returns inchikey -> TRI-STATE:
            True  = present in PubChem
            False = verified absent (PubChem answered, no CID)
            None  = the query did not complete (network/HTTP/parse failure)

        The tri-state matters: the previous version mapped every failure to False, so a
        dropped connection or a PubChem rate-limit was indistinguishable from "this
        molecule is not in PubChem" and silently strengthened the novelty claim. A `None`
        must never be read as evidence of novelty.
        """
        result: Dict[str, Optional[bool]] = {ik: None for ik in inchikeys}
        if not inchikeys:
            return result

        # An unlabelled batch response cannot establish absence for each key.
        for i, ik in enumerate(dict.fromkeys(inchikeys)):
            if not ik:
                continue
            if i:
                time.sleep(0.25)
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ik}/cids/JSON"
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    ids = json.loads(response.read())["IdentifierList"]["CID"]
                if isinstance(ids, list) and ids and all(type(c) is int and c > 0 for c in ids):
                    result[ik] = True
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    try:
                        fault = json.loads(exc.read())["Fault"]
                        detail = str(fault.get("Message", "")).strip().lower()
                        if fault.get("Code") == "PUGREST.NotFound" and "no cid" in detail:
                            result[ik] = False
                    except (OSError, HTTPException, KeyError, TypeError, ValueError, AttributeError):
                        pass
            except (OSError, HTTPException, KeyError, TypeError, ValueError):
                continue

        return result

    @staticmethod
    def check_unichem_single(inchikey: str, timeout: int = 5) -> Tuple[Optional[bool], List[str]]:
        """
        Queries UniChem 2.0 API (covering ChEMBL, DrugBank, SureChEMBL patents, PDB, ZINC, etc.).

        Returns (exists, source_names) where `exists` is TRI-STATE: True present,
        False verified absent, None query failed. As with PubChem, a failed query used to
        masquerade as "absent" and inflate the novelty verdict.
        """
        if not inchikey:
            return None, []
        url = "https://www.ebi.ac.uk/unichem/api/v1/compounds"
        body = json.dumps({"type": "inchikey", "compound": inchikey}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
                compounds = data.get("compounds")
                if (not isinstance(compounds, list) or data.get("error")
                        or (not compounds and data.get("totalItems") not in (None, 0))):
                    return None, []
                if compounds:
                    sources = [
                        str(s.get("longName") or s.get("shortName") or "Unknown")
                        for c in compounds for s in c.get("sources", [])
                    ]
                    return True, sources
                return False, []
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                try:
                    payload = json.loads(exc.read())
                    message = str(payload.get("message", "")).lower()
                    if "compound" in message and ("not found" in message or "no compound" in message):
                        return False, []
                except (OSError, HTTPException, ValueError, TypeError, AttributeError):
                    pass
            return None, []
        except Exception:
            return None, []

    @staticmethod
    def check_unichem_batch(inchikeys: List[str], max_workers: int = 8, timeout: int = 5) -> Dict[str, Tuple[Optional[bool], List[str]]]:
        """
        Queries UniChem 2.0 API concurrently for a list of InChIKeys. Values are the
        tri-state of `check_unichem_single`; unqueryable keys stay None, not False.
        """
        valid_keys = list(dict.fromkeys(k for k in inchikeys if k))
        results: Dict[str, Tuple[Optional[bool], List[str]]] = {k: (None, []) for k in inchikeys}
        if not valid_keys:
            return results

        def _fetch(k):
            return k, NoveltyVerifier.check_unichem_single(k, timeout=timeout)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for k, (found, sources) in executor.map(_fetch, valid_keys):
                results[k] = (found, sources)
        return results

    def compute_max_tanimoto(self, smiles_list: List[str], chunk_size: int = 50000) -> np.ndarray:
        """
        Computes the maximum Morgan 2048-bit Tanimoto similarity to any compound
        in the 788,000 kinome feature store using bit-packed bitwise operations.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        n_cpds = len(smiles_list)
        # NaN, not 0.0: 0.0 is the *most novel* possible value, so an unparseable molecule
        # or a missing fingerprint store must not silently read as maximal novelty.
        max_sims = np.full(n_cpds, np.nan)
        if n_cpds == 0:
            return max_sims

        if not self.fingerprints_loaded:
            return max_sims

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        rows, keep = [], []
        for i, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            if mol is None:
                continue                      # stays NaN; previously raised inside RDKit
            fp = gen.GetFingerprint(mol)
            rows.append([int(b) for b in fp.ToBitString()])
            keep.append(i)
        if not keep:
            return max_sims

        cand_packed = np.packbits(np.array(rows, dtype=np.uint8), axis=1)
        sims = np.zeros(len(keep))
        n_db = len(self.packed_fps)
        for start in range(0, n_db, chunk_size):
            end = min(start + chunk_size, n_db)
            chunk = self.packed_fps[start:end]
            for j in range(len(keep)):
                c = cand_packed[j:j+1]
                inter = np.bitwise_count(c & chunk).sum(axis=1)
                union = np.bitwise_count(c | chunk).sum(axis=1)
                sim = inter / np.maximum(union, 1)
                m = float(np.max(sim))
                if m > sims[j]:
                    sims[j] = m

        max_sims[keep] = sims
        return max_sims

    def verify_candidates(
        self,
        smiles_list: List[str],
        check_pubchem: bool = True,
        check_unichem: bool = True
    ) -> pd.DataFrame:
        """
        Full end-to-end novelty verification pipeline.
        Returns a DataFrame with complete novelty breakdown and verdicts.
        """
        records = []
        inchikeys = []

        for smi in smiles_list:
            ik, ik14 = self.smiles_to_inchikey(smi)
            inchikeys.append(ik or "")
            loc = self.check_local(ik or "")
            records.append({
                "canonical_smiles": smi,
                "inchikey": ik,
                "inchikey14": ik14,
                "in_local_store_exact": loc["in_local_exact"],
                "in_local_store_skeleton": loc["in_local_skeleton"],
            })

        df = pd.DataFrame(records, columns=["canonical_smiles", "inchikey", "inchikey14",
                                            "in_local_store_exact", "in_local_store_skeleton"])
        df["local_store_loaded"] = self.local_store_loaded

        # Level 2a: PubChem verification (tri-state: True / False / None=not checked)
        if check_pubchem:
            valid_keys = [k for k in inchikeys if k]
            pubchem_res = self.check_pubchem_batch(valid_keys)
            df["in_pubchem"] = [pubchem_res.get(k) if k else None for k in inchikeys]
        else:
            df["in_pubchem"] = None

        # Level 2b: UniChem 2.0 verification (ChEMBL, DrugBank, SureChEMBL, PDB, ZINC)
        if check_unichem:
            valid_keys = [k for k in inchikeys if k]
            unichem_res = self.check_unichem_batch(valid_keys)
            df["in_unichem"] = [unichem_res.get(k, (None, []))[0] if k else None for k in inchikeys]
            df["unichem_sources"] = [", ".join(unichem_res.get(k, (None, []))[1][:5]) if k else "" for k in inchikeys]
        else:
            df["in_unichem"] = None
            df["unichem_sources"] = ""

        # Level 3: Max kinome Tanimoto similarity (NaN if unavailable/unparseable)
        df["max_tanimoto_kinome788k"] = self.compute_max_tanimoto(smiles_list)

        # ---- Verdict -------------------------------------------------------------------
        # Novelty must be POSITIVELY established. Every check has to have returned a real
        # answer; an unchecked level (None) or an unavailable similarity scan (NaN) makes the
        # verdict `False` with the reason recorded, instead of passing by default.
        tan = df["max_tanimoto_kinome788k"]
        checked = (
            df["inchikey"].notna()
            & self.fingerprints_loaded
            & df["local_store_loaded"]
            & df["in_pubchem"].notna()
            & df["in_unichem"].notna()
            & tan.between(0.0, 1.0)
        )
        clean = (
            (~df["in_local_store_exact"].astype(bool))
            & (~df["in_local_store_skeleton"].astype(bool))
            & (df["in_pubchem"] != True)      # noqa: E712 - tri-state, `not x` would eat None
            & (df["in_unichem"] != True)      # noqa: E712
            & (tan.fillna(1.0) < 0.85)
        )
        df["novelty_fully_checked"] = checked
        df["is_globally_novel"] = checked & clean

        def _why(r):
            # A positive registry/store hit is CONCLUSIVE evidence of non-novelty, so it
            # outranks any incompleteness elsewhere: a molecule we already know about is
            # "KNOWN", not "INCONCLUSIVE", even if PubChem happened to be unreachable.
            hits = []
            if r["in_local_store_exact"]:
                hits.append("local_exact")
            if r["in_local_store_skeleton"]:
                hits.append("local_skeleton")
            if pd.notna(r["in_pubchem"]) and r["in_pubchem"]:
                hits.append("pubchem")
            if pd.notna(r["in_unichem"]) and r["in_unichem"]:
                hits.append("unichem")
            tan_v = r["max_tanimoto_kinome788k"]
            if np.isfinite(tan_v) and tan_v >= 0.85:
                hits.append("analog_T>=0.85")
            if hits:
                return "KNOWN: " + ",".join(hits)

            if not r["novelty_fully_checked"]:
                missing = []
                if not r["inchikey"]:
                    missing.append("smiles_unparseable")
                if not r["local_store_loaded"]:
                    missing.append("local_store_unavailable")
                if pd.isna(r["in_pubchem"]):
                    missing.append("pubchem_not_verified")
                if pd.isna(r["in_unichem"]):
                    missing.append("unichem_not_verified")
                if not np.isfinite(tan_v):
                    missing.append("similarity_scan_unavailable")
                return "INCONCLUSIVE: " + ",".join(missing)
            return "ABSENT_FROM_CHECKED_SOURCES"

        df["novelty_reason"] = df.apply(_why, axis=1) if len(df) else pd.Series(dtype=str)
        return df


def check_molecules_novelty(smiles_list: List[str]) -> pd.DataFrame:
    """Convenience function to quickly verify novelty of a list of SMILES."""
    verifier = NoveltyVerifier()
    return verifier.verify_candidates(smiles_list)
