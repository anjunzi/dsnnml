import pytest
import torch

from dsnnml.models.reduction.pod import PODReducer, PODReducerConfig
from dsnnml.training.modal_data import prepare_modal_partitions, prepare_modal_supervision


def fixture():
    pod = PODReducer(PODReducerConfig(3, 3)).double()
    pod.basis.copy_(torch.eye(3))
    pod.field_mean.copy_(torch.tensor([10., 20., 30.]))
    return pod, torch.tensor([[11., 22., 33.], [14., 25., 36.]], dtype=torch.float64)


def test_exact_same_basis_pair_and_owned_outputs():
    pod, fields = fixture()
    low, high, evidence = prepare_modal_supervision(pod, fields, n_low=1)
    assert low.tolist() == [[1.], [4.]] and high.tolist() == [[2., 3.], [5., 6.]]
    assert evidence["target_mode_range"] == [1, 3] and evidence["n_high"] == 2
    assert not evidence["provenance_verified"]
    again = prepare_modal_supervision(pod, fields, n_low=1)[2]
    assert evidence == again
    low.fill_(999)
    assert fields[0, 0] == 11 and high[0, 0] == 2
    pod.basis[:, [0, 1]] = pod.basis[:, [1, 0]]
    assert prepare_modal_supervision(pod, fields, n_low=1)[2]["identity_sha256"] != evidence["identity_sha256"]


@pytest.mark.parametrize("n_low", [True, 0, -1, 3, 1.5])
def test_invalid_partition(n_low):
    pod, fields = fixture()
    with pytest.raises(ValueError):
        prepare_modal_supervision(pod, fields, n_low=n_low)


@pytest.mark.parametrize("bad", ["basis", "nan", "width", "overflow"])
def test_invalid_numeric_contract(bad):
    pod, fields = fixture()
    if bad == "basis":
        pod.basis.zero_()
    elif bad == "nan":
        fields[0, 0] = float("nan")
    elif bad == "width":
        fields = fields[:, :2]
    else:
        fields[0, 0] = 1e100
    with pytest.raises(ValueError):
        prepare_modal_supervision(pod, fields, n_low=1)


def test_partition_order_and_identity():
    pod, fields = fixture()
    fields = fields.repeat(3, 1)
    rows = dict(train_rows=[3, 0], validation_rows=[1, 4], holdout_rows=[5, 2])
    data, evidence = prepare_modal_partitions(pod, fields, n_low=1, **rows)
    assert data["train"][0].tolist() == [[4.], [1.]]
    assert evidence["row_disjointness_verified"] and not evidence["pod_fit_partition_verified"]
    rows["train_rows"].reverse()
    assert evidence["rows"]["train"] == [3, 0]
    assert prepare_modal_partitions(pod, fields, n_low=1, **rows)[1]["identity_sha256"] != evidence["identity_sha256"]
    data["train"][0].fill_(999)
    assert data["validation"][0][0, 0] == 4 and fields[0, 0] == 11


@pytest.mark.parametrize("train", [[0, 0], [0, 2], [True, 1], [], [0], [0, 9]])
def test_invalid_partitions(train):
    pod, fields = fixture()
    with pytest.raises(ValueError, match="partition"):
        prepare_modal_partitions(pod, fields.repeat(3, 1), n_low=1,
                                 train_rows=train, validation_rows=[2, 3], holdout_rows=[4, 5])
