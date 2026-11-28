"""The shipped `desc_scaler.pkl` was pickled by scikit-learn 1.7.2; the env runs 1.9.1.

Every Stage-8 cycle log carries, twice:

    InconsistentVersionWarning: Trying to unpickle estimator RobustScaler from version
    1.7.2 when using version 1.9.1. This might lead to breaking code or invalid results.

That warning is generic -- sklearn emits it for ANY estimator across any version gap,
without checking whether anything actually changed. Re-fitting the scaler to silence it
would move every ADMET descriptor, and therefore the `adme` and `safety` reward
components, and therefore invalidate comparison with the six RL runs already finished.
So the question is not "is there a warning" but "does this scaler still compute the same
numbers", and that is checkable: `RobustScaler.transform` is one line,
`(X - center_) / scale_`, over state that is already fitted and frozen in the pickle.

Measured on the cluster env (sklearn 1.9.1, 200 features): max|diff| == 0 exactly. These
tests pin that, so a FUTURE sklearn that really does change the transform fails here
loudly instead of silently shifting the reward.
"""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCALER = ROOT / "data" / "processed" / "desc_scaler.pkl"


def _inner(obj):
    return getattr(obj, "sc", None) or getattr(obj, "scaler", None) or obj


@pytest.fixture(scope="module")
def scaler():
    pytest.importorskip("sklearn")
    if not SCALER.is_file():
        pytest.skip(f"{SCALER.name} not present in this checkout")
    import pickle
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # the skew is what we are testing
        return _inner(pickle.loads(SCALER.read_bytes()))


def test_the_unpickled_scaler_has_complete_finite_state(scaler):
    """A partially-restored estimator is the failure the warning is really about."""
    assert hasattr(scaler, "center_") and hasattr(scaler, "scale_")
    assert np.isfinite(scaler.center_).all(), "center_ holds a non-finite value"
    assert np.isfinite(scaler.scale_).all(), "scale_ holds a non-finite value"
    assert (scaler.scale_ != 0).all(), "a zero scale_ would divide by zero"
    assert len(scaler.center_) == len(scaler.scale_)


def test_transform_is_still_exactly_the_documented_arithmetic(scaler):
    """The whole claim that the version skew is harmless rests on this identity."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3, (16, len(scaler.center_)))
    got = scaler.transform(X)
    want = (X - scaler.center_) / scaler.scale_
    assert np.allclose(got, want, rtol=0, atol=0), (
        "RobustScaler.transform no longer equals (X - center_)/scale_ under this "
        "scikit-learn. The shipped scaler can no longer be trusted: re-fit it and "
        "re-run every stage that consumes desc_scaler.pkl.")


def test_transform_is_affine_so_a_constant_shift_passes_through(scaler):
    """Catches a version that quietly added clipping or a non-linearity."""
    rng = np.random.default_rng(1)
    X = rng.normal(0, 3, (8, len(scaler.center_)))
    a = scaler.transform(X + 1.0) - scaler.transform(X)
    assert np.allclose(a, 1.0 / scaler.scale_, rtol=1e-9, atol=1e-12)
