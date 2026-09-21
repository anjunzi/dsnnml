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
        self.lower = torch.as_tensor(lower, dtype=torch.float32).flatten()
        self.upper = torch.as_tensor(upper, dtype=torch.float32).flatten()
        if self.lower.shape != self.upper.shape:
            raise ValueError("bounds 上下界维度不一致")
        if torch.any(self.upper < self.lower):
            raise ValueError("bounds 存在 upper < lower")
        self.d = self.lower.numel()
        if n_initial <= 0 or top_k <= 0 or pool_size <= 0:
            raise ValueError("n_initial/top_k/pool_size 必须为正")
        if n_max < n_initial:
            raise ValueError("n_max 不能小于 n_initial")
        self.n_initial = n_initial
        self.top_k = top_k
        self.n_max = n_max
        self.pool_size = pool_size
        self.warmup_steps = warmup_steps
        self.refine_every = refine_every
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
        n_room = self.n_max - points.shape[0]
        if n_room <= 0:
            return points
        pool = self.candidate_pool()
        with torch.no_grad():
            res = residual_fn(pool).flatten().abs()
        k = min(self.top_k, n_room, pool.shape[0])
        top_idx = torch.topk(res, k).indices
        return torch.cat([points, pool[top_idx]], dim=0)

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
