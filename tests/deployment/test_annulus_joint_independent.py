import io

import numpy as np
import pytest

from scripts.verify_annulus_joint_basis import load_artifact, predict


def artifact():
    return dict(rank=np.asarray(8), basis=np.eye(512, 8), mean=np.zeros(512),
                original_weights=np.ones((15, 8)), harmonic_weights=np.zeros((15, 8)))


def test_frozen_archive_and_explicit_regime_are_required():
    model = artifact()
    raw = io.BytesIO()
    np.savez_compressed(raw, **model)
    loaded = load_artifact(raw.getvalue())
    x = np.zeros((2, 4))
    assert predict(loaded, x, "original")[0, 0] == 1.
    assert not predict(loaded, x, "harmonic").any()
    with pytest.raises(ValueError, match="known reference"):
        predict(loaded, x, "auto")
    model["basis"][0, 0] = np.nan
    raw = io.BytesIO()
    np.savez_compressed(raw, **model)
    with pytest.raises(ValueError, match="invalid joint"):
        load_artifact(raw.getvalue())
