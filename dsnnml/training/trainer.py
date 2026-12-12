# dsnnml/training/trainer.py
"""
训练循环（Phase 2 骨架）。

特性：
  - AdamW + 余弦退火调度
  - early stopping（监控 val_loss）
  - best checkpoint 保存
  - loss 在**归一化空间**计算：模型输出是物理量纲（F~5e4、SFC~2e-5、T4~1e3），
    直接 MSE 会被 F 主导；用模型自带的 output_mean/std 把 pred/target 都归一化后再 MSE，
    使三个输出权重均衡。R² 尺度无关，评估仍在物理量纲上做。

loss_fn 可插拔：默认归一化 MSE；Phase 2.3 可传入 PINN.compute_loss 包装的函数。
"""

from __future__ import annotations

import logging
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.inference.storage_scope import ManagedStorageError
from dsnnml.training.metrics import MetricResult, compute_metrics
from dsnnml.training.resume_checkpoint import RunCheckpointStore

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    epochs: int = 80
    lr: float = 3.0e-4
    optimizer: str = "adamw"
    lr_scheduler: str = "cosine"          # "cosine" | "none"
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 1.0e-5
    grad_clip: _typing.Union[float, None] = 1.0
    checkpoint_dir: str = "checkpoints"
    device: str = "cpu"
    log_every: int = 10
    output_variables: _typing.List[str] = field(default_factory=list)


@dataclass
class TrainingResult:
    history: _typing.List[dict]
    best_epoch: int
    best_val_loss: float
    best_metrics: _typing.Union[MetricResult, None]
    best_checkpoint_path: _typing.Union[str, None]
    resumed_from_epoch: int = 0
    resume_status: str = "not_requested"
    resume_source_job_id: str = ""
    resumed_from_batch: int = 0


def _output_stats(model: nn.Module) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    """取模型的 output_mean / output_std buffer（兼容 PINN 包装器）"""
    src = model
    if not hasattr(src, "output_mean") and hasattr(src, "base_model"):
        src = src.base_model
    return src.output_mean, src.output_std  # type: ignore[attr-defined]


class Trainer:
    def __init__(self, config: _typing.Union[TrainerConfig, None] = None):
        self.config = config or TrainerConfig()
        self._device = torch.device(self.config.device)

    def fit(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        loss_fn=None,
        event_logger=None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
        resume_store: _typing.Union[RunCheckpointStore, None] = None,
        resume_source_root: _typing.Union[_typing.Union[str, Path], None] = None,
        resume_source_job_id: str = "",
        data_fingerprint: _typing.Union[dict, None] = None,
        require_resume: bool = False,
        exact_cpu_resume: bool = False,
        checkpoint_interval_batches: int = 0,
        defer_checkpoint_cleanup: bool = False,
        retain_checkpoint_on_return: bool = False,
    ) -> TrainingResult:
        if type(retain_checkpoint_on_return) is not bool:
            raise ValueError("retain_checkpoint_on_return must be boolean")
        if require_resume and (resume_store is None or resume_source_root is None or not resume_source_job_id):
            raise ValueError("required resume needs an explicit source and checkpoint store")
        cfg = self.config
        interval = checkpoint_interval_batches
        if type(interval) is not int or interval < 0:
            raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
        if interval and (not exact_cpu_resume or resume_store is None or resume_store.checkpoint_index is not None):
            raise ValueError("batch recovery requires exact CPU state and an owned store without global lookup")
        if exact_cpu_resume or require_resume:
            from dsnnml.training import blackbox_resume

        epoch_completion = bool(exact_cpu_resume and defer_checkpoint_cleanup and not interval)
        if exact_cpu_resume:
            blackbox_resume.contract(cfg, (train_loader, val_loader))
            if interval:
                blackbox_resume.batch_loader_contract(train_loader)
        model = model.to(self._device)
        out_mean, out_std = _output_stats(model)

        if loss_fn is None:
            mse = nn.MSELoss()

            def loss_fn(m, x, y):  # 归一化空间 MSE
                y_pred = m(x)
                yp = (y_pred - out_mean) / out_std
                yt = (y - out_mean) / out_std
                return mse(yp, yt)

        def build_optimizer():
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
            scheduler = None
            if cfg.lr_scheduler == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=cfg.epochs
                )
            return optimizer, scheduler

        optimizer, scheduler = build_optimizer()

        ckpt_dir = Path(cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"

        history: _typing.List[dict] = []
        best_val = float("inf")
        best_epoch = -1
        best_metrics: _typing.Union[MetricResult, None] = None
        best_state: _typing.Union[_typing.Dict[str, torch.Tensor], None] = None
        patience_left = cfg.early_stopping_patience
        stopped_early = False
        resumed_from_epoch = 0
        resumed_from_batch = 0
        batch_progress = None
        resume_status = "not_requested"

        resume_payload = None
        if resume_store is not None:
            if interval and (resume_store.manifest_path.exists() or resume_store.manifest_path.is_symlink()):
                resume_source_root = resume_store.root
                resume_source_job_id = resume_store.run_id
            requested_source = resume_source_job_id
            restore = resume_store.restore(
                resume_source_root,
                source_job_id=resume_source_job_id,
            )
            resume_payload = restore.payload
            resume_status = restore.status
            resume_source_job_id = restore.source_job_id
            if require_resume and restore.source_job_id != requested_source:
                raise ValueError("required resume rejected: " + restore.status)
        if resume_payload is not None and data_fingerprint is not None and resume_payload.get("data_fingerprint") != data_fingerprint:
            resume_payload = None
            resume_status = "checkpoint_data_fingerprint_mismatch"
            resume_source_job_id = ""
        if (require_resume or (interval and resume_source_root is not None)) and resume_payload is None:
            raise ValueError("required resume rejected: " + resume_status)
        if resume_payload is not None:
            initial_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            try:
                if exact_cpu_resume:
                    blackbox_resume.validate(resume_payload, model, optimizer, cfg, (train_loader, val_loader),
                                             batch_interval=interval, epoch_completion=epoch_completion)
                elif require_resume:
                    blackbox_resume.validate_epoch_state(resume_payload, model, optimizer, cfg, (train_loader, val_loader))
                completed_epoch = int(resume_payload["completed_epoch"])
                restored_history = resume_payload["history"]
                if (
                    completed_epoch < (0 if interval and resume_payload.get("completed_batches", 0) else 1)
                    or completed_epoch > cfg.epochs
                    or not isinstance(restored_history, list)
                    or len(restored_history) != completed_epoch
                ):
                    raise ValueError("invalid epoch/history")
                model.load_state_dict(resume_payload["model_state_dict"])
                optimizer.load_state_dict(
                    resume_payload["optimizer_state_dict"]
                )
                if scheduler is not None:
                    scheduler_state = resume_payload.get(
                        "scheduler_state_dict"
                    )
                    if not isinstance(scheduler_state, dict):
                        raise ValueError("scheduler state missing")
                    scheduler.load_state_dict(scheduler_state)
                history = [dict(item) for item in restored_history]
                best_val = float(resume_payload["best_val_loss"])
                best_epoch = int(resume_payload["best_epoch"])
                patience_left = int(resume_payload["patience_left"])
                raw_metrics = resume_payload.get("best_metrics")
                best_metrics = (
                    MetricResult(**raw_metrics)
                    if isinstance(raw_metrics, dict)
                    else None
                )
                raw_best_state = resume_payload.get("best_state_dict")
                if not isinstance(raw_best_state, dict) and not (interval and completed_epoch == 0 and raw_best_state is None):
                    raise ValueError("best state missing")
                best_state = raw_best_state
                resumed_from_epoch = completed_epoch
                if best_state is not None:
                    torch.save(best_state, best_path)
                if epoch_completion and "epoch_completion_contract" in resume_payload:
                    stopped_early = resume_payload["stopped_early"]
                if interval:
                    batch_progress = resume_payload.get("batch_progress")
                    resumed_from_batch = resume_payload.get("completed_batches", 0)
                    stopped_early = resume_payload.get("stopped_early", False)
                    if scheduler is not None and getattr(optimizer.step, "_wrapped_by_lr_sched", False):
                        # PyTorch does not serialize this ordering flag. Exact
                        # validation above proves positive optimizer updates;
                        # a restored last batch may go directly to validation
                        # and scheduler.step without another optimizer.step.
                        optimizer._opt_called = True
            except (KeyError, TypeError, ValueError, RuntimeError):
                model.load_state_dict(initial_state)
                if require_resume or exact_cpu_resume:
                    raise ValueError("required resume rejected: checkpoint_state_invalid")
                optimizer, scheduler = build_optimizer()
                history = []
                best_val = float("inf")
                best_epoch = -1
                best_metrics = None
                best_state = None
                patience_left = cfg.early_stopping_patience
                resume_status = "checkpoint_state_invalid"

        if event_logger is not None:
            event_logger.run_start(
                epochs=cfg.epochs,
                lr=cfg.lr,
                device=cfg.device,
                num_params=sum(p.numel() for p in model.parameters()),
                output_variables=list(cfg.output_variables),
                resumed_from_epoch=resumed_from_epoch,
                resume_status=resume_status,
                resume_source_job_id=(
                    resume_source_job_id if resumed_from_epoch or resumed_from_batch else ""
                ),
                **({"resumed_from_batch": resumed_from_batch} if interval else {}),
            )

        if exact_cpu_resume and (resumed_from_epoch or resumed_from_batch):
            blackbox_resume.restore_random_state(resume_payload, (train_loader, val_loader))

        def save_progress(epoch, progress=None, batches=0):
            payload = {
                "total_epochs": cfg.epochs, "data_fingerprint": data_fingerprint,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "history": history, "best_val_loss": best_val, "best_epoch": best_epoch,
                "best_metrics": best_metrics.checkpoint_values() if best_metrics is not None else None,
                "best_state_dict": best_state, "patience_left": patience_left,
                **({"exact_cpu_state": blackbox_resume.capture(cfg, (train_loader, val_loader))}
                   if exact_cpu_resume else {}),
            }
            if interval:
                payload.update(batch_progress=progress, checkpoint_interval_batches=interval, stopped_early=stopped_early)
                resume_store.save(payload, completed_epoch=epoch, completed_batches=batches)
            else:
                if epoch_completion:
                    payload.update(epoch_completion_contract=blackbox_resume.EPOCH_COMPLETION_CONTRACT,
                                   stopped_early=stopped_early)
                resume_store.save(payload, completed_epoch=epoch)

        if interval and resume_payload is not None and (stopped_early or resumed_from_epoch == cfg.epochs):
            save_progress(resumed_from_epoch)
        elif (not interval and require_resume and exact_cpu_resume and defer_checkpoint_cleanup
              and resume_payload is not None and (stopped_early or resumed_from_epoch == cfg.epochs)):
            # A delivery-only retry must own a validated recovery point before
            # export. Otherwise another delivery failure strands the new Run.
            # Saving here is fail-closed; never borrow a grandparent or refit.
            save_progress(resumed_from_epoch)
        for epoch in range(resumed_from_epoch + 1, cfg.epochs + 1):
            if (interval or epoch_completion) and stopped_early:
                break
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("trainer_epoch_start")
            model.train()
            train_loss_sum, n_batches = 0.0, 0
            batches = train_loader
            if interval:
                from dsnnml.training.cnn_batch_progress import start_epoch

                if batch_progress is None:
                    batch_progress = start_epoch(train_loader.generator, len(train_loader.dataset))
                cursor = batch_progress["cursor"]
                train_loss_sum = batch_progress["train_total"]
                n_batches = (cursor + train_loader.batch_size - 1) // train_loader.batch_size
                order = batch_progress["permutation"]
                batches = (tuple(value[order[start:start + train_loader.batch_size]]
                                 for value in train_loader.dataset.tensors)
                           for start in range(cursor, len(order), train_loader.batch_size))
            for x, y in batches:
                if cancellation_token is not None:
                    cancellation_token.raise_if_requested(
                        "trainer_train_batch"
                    )
                x, y = x.to(self._device), y.to(self._device)
                optimizer.zero_grad()
                loss = loss_fn(model, x, y)
                loss.backward()
                if cfg.grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                train_loss_sum += loss.item()
                n_batches += 1
                if interval:
                    batch_progress["cursor"] += len(x)
                    batch_progress["train_total"] = train_loss_sum
                    if n_batches % interval == 0 or batch_progress["cursor"] == len(train_loader.dataset):
                        save_progress(epoch - 1, batch_progress, n_batches)
                        if cancellation_token is not None:
                            cancellation_token.raise_if_requested("trainer_batch_complete")
            train_loss = train_loss_sum / max(n_batches, 1)

            val_loss, val_metrics = self.evaluate(
                model,
                val_loader,
                loss_fn,
                cancellation_token=cancellation_token,
            )
            cur_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step()

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": cur_lr,
                "val_r2": val_metrics.r2,
                "val_rmse": val_metrics.rmse,
            }
            history.append(record)
            if event_logger is not None:
                event_logger.epoch(record)

            if epoch % cfg.log_every == 0 or epoch == 1:
                logger.info(
                    f"epoch {epoch:3d}/{cfg.epochs}  "
                    f"train={train_loss:.4e}  val={val_loss:.4e}  "
                    f"val_R²={val_metrics.r2:.4f}  lr={cur_lr:.2e}"
                )

            # early stopping + best checkpoint
            if val_loss < best_val - cfg.early_stopping_min_delta:
                best_val = val_loss
                best_epoch = epoch
                best_metrics = val_metrics
                patience_left = cfg.early_stopping_patience
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                torch.save(best_state, best_path)
            else:
                patience_left -= 1
                if patience_left <= 0:
                    logger.info(
                        f"early stopping @ epoch {epoch} "
                        f"(best epoch {best_epoch}, val_loss {best_val:.4e})"
                    )
                    stopped_early = True
                    if interval or (epoch_completion and resume_store is not None):
                        save_progress(epoch)
                    break

            if resume_store is not None:
                try:
                    save_progress(epoch)
                except ManagedStorageError:
                    raise
                except (OSError, RuntimeError, ValueError) as exc:
                    if interval:
                        raise
                    logger.warning(
                        "in-progress checkpoint write failed at epoch %s: %s",
                        epoch,
                        exc,
                    )
            batch_progress = None

        # 恢复 best 权重
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("trainer_complete")
        if best_path.exists():
            model.load_state_dict(
                torch.load(
                    best_path,
                    map_location=self._device,
                    weights_only=True,
                )
            )

        if event_logger is not None:
            event_logger.run_end(
                best_epoch=best_epoch,
                best_val_loss=best_val,
                stopped_early=stopped_early,
                resumed_from_epoch=resumed_from_epoch,
            )
        # Retention alone must not opt into epoch_completion or alter saved
        # progress semantics. The service may still fail after fit returns.
        if resume_store is not None and not defer_checkpoint_cleanup and not retain_checkpoint_on_return:
            resume_store.clear()

        return TrainingResult(
            history=history,
            best_epoch=best_epoch,
            best_val_loss=best_val,
            best_metrics=best_metrics,
            best_checkpoint_path=str(best_path) if best_path.exists() else None,
            resumed_from_epoch=resumed_from_epoch,
            resume_status=resume_status,
            resume_source_job_id=(
                resume_source_job_id if resumed_from_epoch or resumed_from_batch else ""
            ),
            resumed_from_batch=resumed_from_batch,
        )

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader,
        loss_fn,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
    ) -> _typing.Tuple[float, MetricResult]:
        model.eval()
        loss_sum, n_batches = 0.0, 0
        preds, targets = [], []
        for x, y in loader:
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(
                    "trainer_validation_batch"
                )
            x, y = x.to(self._device), y.to(self._device)
            loss_sum += loss_fn(model, x, y).item()
            n_batches += 1
            preds.append(model(x).cpu())
            targets.append(y.cpu())
        avg_loss = loss_sum / max(n_batches, 1)
        var_names = self.config.output_variables or None
        metrics = compute_metrics(
            torch.cat(preds), torch.cat(targets), var_names
        )
        return avg_loss, metrics
