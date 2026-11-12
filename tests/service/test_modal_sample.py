from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.dataset_validation import validate_dataset_artifact
from scripts.generate_minimal_modal import generate


@pytest.mark.parametrize("host_system", [0, 3])
def test_static_modal_sample_is_reproducible_and_loadable(tmp_path, monkeypatch, host_system):
    import zipfile

    original = zipfile.ZipInfo

    class HostZipInfo(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.create_system = host_system

    monkeypatch.setattr(zipfile, "ZipInfo", HostZipInfo)
    source = Path(__file__).resolve().parents[2] / "sample_data/minimal_modal_compensation/data.npz"
    target = generate(tmp_path / "data.npz")
    assert target.read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        generate(target)
    assert target.read_bytes() == source.read_bytes()
    ref = ArtifactRef.from_local_file("synthetic-modal", source, kind="dataset", format="npz", metadata={
        "contract_id": "modal-supervision-npz-v1", "basis_version": "synthetic-basis-v1",
        "coordinate_frame": "synthetic-mesh-v1", "fields": [{"name": f"f{i}", "unit": "1"} for i in range(3)],
    })
    report = validate_dataset_artifact("modal-supervision-npz-v1", ref.to_dict(), {"n_low": 1})
    assert report.valid, report.to_dict()
    assert report.observed["partition_sizes"] == {"train_rows": 2, "validation_rows": 2, "holdout_rows": 2}
