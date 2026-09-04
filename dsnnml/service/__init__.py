# dsnnml/service/__init__.py
"""
算法控制面 FastAPI 服务层（平台后端通过 HTTP API 提交和查询训练任务）。

设计原则：HTTP 处理器只做「受理 + 查询」，训练由后台调度器在线程或可选隔离进程执行；进度通过
既有的 events.jsonl（TrainingLogger）与 card.json（ModelReportGenerator）直接配信。
训练引擎（builder / parquet_data / Trainer / logger / report）整体复用，不重写。

本服务提供单实例算法执行基线，不承担平台用户、权限、资产发布和部署编排。当前实际交付为
ONNX 或离线 bundle；FMU 相关代码只做生命周期/时延兼容性检查，不生成 ``.fmu`` 文件。
"""

__all__ = [
    "create_app",
    "JobManager",
    "JobStatus",
    "JobContext",
    "JobRunner",
    "DefaultJobRunner",
]


def __getattr__(name):
    """Load HTTP and execution exports only when callers request them."""
    if name == "create_app":
        from dsnnml.service.app import create_app

        return create_app
    if name in {"JobManager", "JobStatus"}:
        from dsnnml.service.job_manager import JobManager, JobStatus

        return {"JobManager": JobManager, "JobStatus": JobStatus}[name]
    if name in {"DefaultJobRunner", "JobContext", "JobRunner"}:
        from dsnnml.service.runner import DefaultJobRunner, JobContext, JobRunner

        return {
            "DefaultJobRunner": DefaultJobRunner,
            "JobContext": JobContext,
            "JobRunner": JobRunner,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
