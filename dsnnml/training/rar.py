# dsnnml/training/rar.py
"""RAR —— 残差自适应配点采样（Residual-based Adaptive Refinement）。

方案 5.3.5：PINN 训练中在高残差区域（激波、边界层、火焰前锋等高梯度区）自适应加密配点，
让物理约束的算力集中到最难满足的地方。四步法（Lu et al., DeepXDE）：

  步骤1：均匀采样 N₀ 个初始配点，预热训练 K 步（warmup_steps）；
  步骤2：在候选池上计算 PDE 残差 ‖R(x)‖；
  步骤3：取残差最大的 top_k 个候选并入训练配点集；
  步骤4：每隔 refine_every 步重复 2–3，直至残差全局均匀或达到 N_max。

本实现是**与具体方程解耦的通用基元**：调用方提供 `residual_fn(points)->‖R‖`（逐点残差幅值）
与定义域 `bounds`，采样器负责"初始点→预热→按残差加密→封顶"的全流程。可复用于：
  · 1D 热传导标准算例（4.1 下一项，连续坐标 PINN，直接消费本采样器）；
  · 三维流场代理（4.3）的空间配点；
  · 畸变代理的工况（条件）空间自适应加密（bounds=cond 取值范围）。

配置契约对齐 `training.config.RARConfig`：warmup_steps / refine_every / top_k。
纯训练期工具，不进 ONNX/FMU 推理路径。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RARState:
    """采样器运行状态：当前配点集与已走步数。"""
    points: torch.Tensor      # (N, d) 当前配点集
    step: int = 0             # 已累计训练步（决定是否触发加密）


class RARSampler:
    """残差自适应配点采样器（通用、与方程解耦）。

    bounds：定义域，`(lower, upper)`，各为长度 d 的一维张量/序列（逐维下/上界）。
    n_initial：初始均匀配点数 N₀。
    top_k：每次加密并入的高残差点数 M（对齐 RARConfig.top_k）。
    n_max：配点集上限（达到后停止增长）。
    pool_size：每次加密时的候选池大小（在域内均匀采样后按残差排序取 top_k）。
    warmup_steps / refine_every：预热步数 K 与加密周期（对齐 RARConfig）。
    """

    def __init__(
        self,
        bounds: tuple,
        *,
        n_initial: int = 100,
        top_k: int = 100,
        n_max: int = 1000,
        pool_size: int = 1000,
        warmup_steps: int = 1000,
        refine_every: int = 500,
        seed: int = 0,
    ):
        lower, upper = bounds
        self.lower = torch.as_tensor(lower, dtype=torch.float32, device="cpu").flatten().detach().clone()
        self.upper = torch.as_tensor(upper, dtype=torch.float32, device="cpu").flatten().detach().clone()
        if self.lower.shape != self.upper.shape:
            raise ValueError("bounds 上下界维度不一致")
        if (not self.lower.numel() or not torch.isfinite(self.lower).all() or not torch.isfinite(self.upper).all()
                or torch.any(self.upper <= self.lower) or not torch.isfinite(self.upper - self.lower).all()):
            raise ValueError("bounds 必须有限且每维 upper > lower，量程有限")
        self.d = self.lower.numel()
        if any(type(value) is not int or value <= 0 for value in (n_initial, top_k, pool_size, n_max, refine_every)):
            raise ValueError("采样数量与周期必须为正整数")
        if type(warmup_steps) is not int or warmup_steps < 0 or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("预热步数和种子必须为非负整数，种子小于2**63")
        if n_max < n_initial:
            raise ValueError("n_max 不能小于 n_initial")
        self.n_initial = n_initial
        self.top_k = top_k
        self.n_max = n_max
        self.pool_size = pool_size
        self.warmup_steps = warmup_steps
        self.refine_every = refine_every
        self.seed = seed
        self._gen = torch.Generator().manual_seed(seed)

    # ── 域内均匀采样 ────────────────────────────────────────────
    def _uniform(self, n: int) -> torch.Tensor:
        u = torch.rand(n, self.d, generator=self._gen)
        return self.lower + u * (self.upper - self.lower)

    def initial_points(self) -> torch.Tensor:
        """步骤1：均匀采样 N₀ 个初始配点。"""
        return self._uniform(self.n_initial)

    def candidate_pool(self) -> torch.Tensor:
        """步骤2 的候选池：域内均匀采样 pool_size 个点。"""
        return self._uniform(self.pool_size)

    def should_refine(self, step: int) -> bool:
        """是否在该步触发加密：过了预热且落在加密周期上。"""
        if type(step) is not int or step < 0:
            raise ValueError("step 必须为非负整数")
        if step < self.warmup_steps:
            return False
        return (step - self.warmup_steps) % self.refine_every == 0

    # ── 步骤2–3：按残差加密 ─────────────────────────────────────
    def refine(
        self, points: torch.Tensor, residual_fn
    ) -> torch.Tensor:
        """在候选池上算残差，取 top_k 高残差点并入 points，封顶 n_max。

        residual_fn: 可调用 `(P, d) -> (P,)`，返回逐点非负残差幅值。
        已达 n_max 时原样返回（不再增长）。
        """
        self._validate_points(points)
        n_room = self.n_max - points.shape[0]
        if n_room <= 0:
            return points
        rng_before = self._gen.get_state().clone()
        try:
            pool = self.candidate_pool()
            # Coordinate derivatives require autograd even during point selection.
            # Do not retain the residual graph or let callbacks mutate selected coordinates.
            with torch.enable_grad():
                residual = residual_fn(pool.clone())
            if (not isinstance(residual, torch.Tensor) or residual.device.type != "cpu"
                    or not residual.is_floating_point() or tuple(residual.shape) not in ((len(pool),), (len(pool), 1))
                    or not torch.isfinite(residual).all()):
                raise ValueError("残差必须是逐候选点有限CPU浮点向量")
            res = residual.detach().reshape(-1).abs()
            k = min(self.top_k, n_room, pool.shape[0])
            top_idx = torch.topk(res, k).indices
            return torch.cat([points.detach(), pool[top_idx]], dim=0)
        except BaseException:
            self._gen.set_state(rng_before)
            raise

    def _validate_points(self, points):
        if (not isinstance(points, torch.Tensor) or points.device.type != "cpu" or points.dtype != torch.float32
                or points.ndim != 2 or points.shape[1] != self.d or not 1 <= points.shape[0] <= self.n_max
                or not torch.isfinite(points).all() or torch.any(points < self.lower) or torch.any(points > self.upper)):
            raise ValueError("points 必须为定义域内有限CPU float32配点矩阵且不超过上限")

    def _configuration(self):
        return dict(lower=self.lower.tolist(), upper=self.upper.tolist(), n_initial=self.n_initial,
                    top_k=self.top_k, n_max=self.n_max, pool_size=self.pool_size,
                    warmup_steps=self.warmup_steps, refine_every=self.refine_every, seed=self.seed)

    def state_dict(self, state: RARState) -> dict:
        """Snapshot sampling only; caller owns model/optimizer and atomic storage."""
        if not isinstance(state, RARState) or type(state.step) is not int or state.step < 0:
            raise ValueError("RAR状态和步数无效")
        self._validate_points(state.points)
        return {"schema_version": "1.0", "kind": "rar-sampling-state", "configuration": self._configuration(),
                "points": state.points.detach().clone(), "step": state.step, "rng_state": self._gen.get_state().clone()}

    def load_state_dict(self, payload: dict) -> RARState:
        """Validate completely before changing RNG; return detached owned points."""
        import json

        if (not isinstance(payload, dict) or set(payload) != {"schema_version", "kind", "configuration", "points", "step", "rng_state"}
                or payload["schema_version"] != "1.0" or payload["kind"] != "rar-sampling-state"):
            raise ValueError("RAR快照字段或版本无效")
        try:
            configuration = json.dumps(payload["configuration"], sort_keys=True, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("RAR快照配置无效") from exc
        if configuration != json.dumps(self._configuration(), sort_keys=True, allow_nan=False):
            raise ValueError("RAR快照配置不匹配")
        self._validate_points(payload["points"])
        if type(payload["step"]) is not int or payload["step"] < 0:
            raise ValueError("RAR快照步数无效")
        rng = payload["rng_state"]
        if (not isinstance(rng, torch.Tensor) or rng.device.type != "cpu" or rng.dtype != torch.uint8
                or rng.shape != self._gen.get_state().shape):
            raise ValueError("RAR随机状态格式无效")
        trial = torch.Generator()
        try:
            trial.set_state(rng.clone())
        except RuntimeError as exc:
            raise ValueError("RAR随机状态内容无效") from exc
        state = RARState(payload["points"].detach().clone(), payload["step"])
        self._gen.set_state(trial.get_state())
        return state

    # ── 便捷：跑满整条自适应轨迹（供离线验证/无在线训练时）──────
    @classmethod
    def from_config(cls, rar_cfg, bounds, **kw) -> RARSampler:
        """从 `training.config.RARConfig` 构造（warmup_steps/refine_every/top_k）。"""
        return cls(
            bounds,
            top_k=rar_cfg.top_k,
            warmup_steps=rar_cfg.warmup_steps,
            refine_every=rar_cfg.refine_every,
            **kw,
        )
