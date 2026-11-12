"""Explicit standalone-entry policy; importing this module has no side effects.

Linux children must start fresh (spawn or fork immediately followed by exec).
Reusing inherited gRPC state after fork is outside this entrypoint's contract.
This does not intercept OS process creation or configure embedded SDK hosts.
"""
import os
import sys


def configure_standalone_linux_grpc():
    if sys.platform != "linux":
        return
    value = os.environ.get("GRPC_ENABLE_FORK_SUPPORT")
    if value is not None and value != "0":
        raise ValueError(
            "Linux独立gRPC入口要求 GRPC_ENABLE_FORK_SUPPORT=0；"
            "已有配置冲突，未覆盖。仅支持spawn或fork后立即exec，"
            "禁止fork后复用已有gRPC状态。请在新进程启动前明确设置0。")
    if any(name == "grpc" or name.startswith("grpc.") for name in sys.modules):
        raise ValueError(
            "gRPC已导入，无法证明策略在初始化前生效；请通过全新独立进程启动。"
            "SDK宿主必须自行管理初始化前的 GRPC_ENABLE_FORK_SUPPORT 配置。")
    os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"
