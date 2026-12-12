"""Shared online source identities; no route imports."""
import typing as _typing
from typing import Literal

from pydantic import BaseModel, Field


class OnlineStrictModel(BaseModel):
    model_config = {"extra": "forbid"}


class OnlineIdentity(OnlineStrictModel):
    artifact_id: str = Field(..., min_length=1, max_length=128, description="不可变来源制品标识")
    version: str = Field(..., min_length=1, max_length=128, description="来源版本，必须明确提供")
    checksum: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$", description="完整文件小写SHA256，含sha256:前缀")


class OnlineCoordinate(OnlineStrictModel):
    name: str = Field(..., min_length=1, max_length=128, description="输出物理量名称，顺序与数值列相同")
    unit: str = Field(..., min_length=1, max_length=128, description="物理单位；无量纲明确填写1")


class OnlineLocalReference(OnlineIdentity):
    uri: str = Field(..., min_length=1, max_length=4096, description="外部已授权且已物化的绝对本地路径或file URI；拒绝远程/共享/重定向")


class OnlineCNNInputMetadata(OnlineStrictModel):
    contract_id: Literal["online-cnn-input-window-v1"] = Field(..., description="CNN物理输入窗口合同，grids保留N,C及空间轴")
    namespace: str = Field(..., min_length=1, max_length=128, description="与候选清单及observation_namespace一致")
    window_id: str = Field(..., min_length=1, max_length=128, description="与观测相同窗口")
    sample_ids: _typing.List[str] = Field(..., min_length=1, max_length=10000, description="与观测完全同序的样本ID")
    input_variables: _typing.List[str] = Field(..., min_length=1, max_length=512, description="与父CNN输入通道相同的变量顺序")


class OnlineCNNInputReference(OnlineLocalReference):
    kind: Literal["dataset"] = Field(..., description="数据集来源")
    format: Literal["npz"] = Field(..., description="未压缩NPZ，仅含grids；最多16MiB，与观测和标签合计100万元素")
    metadata: OnlineCNNInputMetadata = Field(..., description="明确窗口、样本顺序、namespace和输入通道")
