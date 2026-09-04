# tests/training/test_incremental.py
"""增量学习三级触发器单测（方案 6.5.4 表6-24）。"""

from dsnnml.training.online import IncrementalConfig, IncrementalTrigger, TriggerDecision


class TestTrigger:
    def _t(self):
        return IncrementalTrigger()

    def test_none_when_healthy(self):
        d = self._t().decide(point_error=0.01, mean_error=0.005)
        assert isinstance(d, TriggerDecision)
        assert d.action == "none"

    def test_online_finetune_on_point_error(self):
        d = self._t().decide(point_error=0.08, n_new_samples=1)
        assert d.action == "online_finetune"

    def test_batch_update_on_mean_error(self):
        d = self._t().decide(mean_error=0.03, runtime_hours=120, n_new_samples=150)
        assert d.action == "batch_update"

    def test_full_retrain_on_rising_trend(self):
        d = self._t().decide(error_rising=True, runtime_hours=600, n_new_samples=1200)
        assert d.action == "full_retrain"

    def test_expand_on_new_regime(self):
        d = self._t().decide(n_expansion_samples=600)
        assert d.action == "expand"

    def test_priority_retrain_over_batch(self):
        # 同时满足全量重训与批量条件 → 取更重的 full_retrain
        d = self._t().decide(mean_error=0.03, error_rising=True,
                             runtime_hours=600, n_new_samples=1500)
        assert d.action == "full_retrain"

    def test_batch_needs_both_time_and_samples(self):
        # 平均误差超阈但运行时长不够 → 不触发批量（可能降级到 online 若单点也超）
        d = self._t().decide(mean_error=0.03, runtime_hours=50, n_new_samples=150)
        assert d.action == "none"

    def test_online_needs_a_sample(self):
        # 单点误差超阈但无新样本 → 不触发
        d = self._t().decide(point_error=0.08, n_new_samples=0)
        assert d.action == "none"

    def test_custom_thresholds(self):
        trig = IncrementalTrigger(IncrementalConfig(point_err_thresh=0.10))
        assert trig.decide(point_error=0.08, n_new_samples=1).action == "none"
        assert trig.decide(point_error=0.12, n_new_samples=1).action == "online_finetune"

    def test_reason_populated(self):
        d = self._t().decide(point_error=0.08, n_new_samples=1)
        assert "单点误差" in d.reason
