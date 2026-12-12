"""Owned synthetic checkpoint producer for explicitly enabled runtime migration tests."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import onnx  # noqa: F401 -- native import ordering on Windows
import torch
from torch.utils.data import DataLoader, TensorDataset

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import Trainer, TrainerConfig


def setup(root):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    values = torch.arange(128, dtype=torch.float32).reshape(16, 4, 2) / 128
    labels = values.sum(dim=-1, keepdim=True) * .3
    train = DataLoader(TensorDataset(values, labels), batch_size=8, shuffle=True,
                       generator=torch.Generator().manual_seed(71))
    val = DataLoader(TensorDataset(values[:8], labels[:8]), batch_size=8,
                     generator=torch.Generator().manual_seed(83))
    model = LSTMBlackbox(LSTMBlackboxConfig(input_dim=2, output_dim=1, hidden_dims=[4],
                                          seq_len=4, dropout=0., output_variables=['signal']))
    trainer = Trainer(TrainerConfig(epochs=3, lr=.001, early_stopping_patience=10,
                                   checkpoint_dir=str(root / 'best'), output_variables=['signal']))
    store = RunCheckpointStore(root / 'progress', component='LSTMBlackbox', node_id='network',
                               execution_fingerprint='owned-runtime-migration-v1', run_id=root.name)
    return model, trainer, store, train, val


class Capture:
    def __init__(self, token=None):
        self.token = token
        self.starts = []
        self.epochs = []

    def run_start(self, **payload):
        self.starts.append(payload)

    def epoch(self, record):
        self.epochs.append(dict(record))
        if self.token is not None:
            self.token.request('owned migration fixture stops after epoch one')

    def run_end(self, **payload):
        pass


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def data_identity(loaders):
    digest = hashlib.sha256()
    for loader in loaders:
        for tensor in loader.dataset.tensors:
            digest.update(tensor.numpy().tobytes())
    return {'kind': 'owned-fixed-tensors-v1', 'sha256': digest.hexdigest()}


def produce(root):
    root.mkdir(parents=True, exist_ok=False)
    model, trainer, store, train, val = setup(root)
    token = CancellationToken()
    capture = Capture(token)
    try:
        trainer.fit(model, train, val, resume_store=store, event_logger=capture,
                    cancellation_token=token, exact_cpu_resume=True,
                    data_fingerprint=data_identity((train, val)))
    except CancellationRequested:
        pass
    else:
        raise AssertionError('source did not stop at requested boundary')
    payload, reason = store.load(store.root)
    assert payload is not None, reason
    assert payload['completed_epoch'] == 1
    assert [r['epoch'] for r in capture.epochs] == [1]
    report = {'python': platform.python_version(), 'torch': str(torch.__version__),
              'epoch': 1, 'history': payload['history'],
              'optimizer_group': payload['optimizer_state_dict']['param_groups'][0],
              'source_hashes': hashes(root)}
    (root / 'producer.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    produce(parser.parse_args().root.resolve())
