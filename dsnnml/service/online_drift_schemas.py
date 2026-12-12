"""Typed drift requests shared by assessment and candidate review."""
import typing as _typing
from typing import Literal

from pydantic import Field, field_validator

from dsnnml.service.online_source_schemas import (
    OnlineCNNInputReference,
    OnlineCoordinate,
    OnlineLocalReference,
    OnlineStrictModel,
)


class DriftWindowMetadata(OnlineStrictModel):
    contract_id: Literal["online-input-drift-window-v1"] = Field(..., description="固定输入漂移窗口合同")
    window_id: str = Field(..., min_length=1, max_length=128, description="窗口标识，两窗口必须不同")
    sample_ids: _typing.List[str] = Field(..., min_length=1, max_length=10000, description="逐行唯一有序样本ID，各1..128字符；两窗口声明不交叉")
    sample_namespace: str = Field(..., min_length=1, max_length=128, description="样本标识命名空间，两窗口相同；不认证真实来源")
    features: _typing.List[OnlineCoordinate] = Field(..., min_length=1, max_length=512, description="输入特征名称和单位，与inputs列同序；两窗口完全一致")
    coordinate_frame: str = Field(..., min_length=1, max_length=128, description="两窗口相同的坐标系或测量位置声明")
    time_origin: str = Field(..., min_length=1, max_length=128, description="两窗口相同的显式UTC原点，如2026-10-01T00:00:00Z")
    time_unit: Literal["s"] = Field(..., description="偏移单位固定秒；当前首时刻严格晚于参考末时刻")


class DriftReference(OnlineLocalReference):
    kind: Literal["dataset"] = Field(..., description="来源类型固定dataset")
    format: Literal["npz"] = Field(..., description="未压缩NPZ，inputs[N,K]及times_seconds[N]；每文件至多16MiB")
    metadata: DriftWindowMetadata = Field(..., description="窗口、物理列与样本时间声明，不是模型输入合同认证")


class DriftRequest(OnlineStrictModel):
    reference: DriftReference = Field(..., description="固定参考窗口，不在当前窗口上拟合基线")
    current: DriftReference = Field(..., description="参考之后的当前窗口，不执行模型推理")
    thresholds: _typing.List[float] = Field(..., min_length=1, max_length=512, description="每特征显式距离阈值[0,1]，严格大于才超限；无通用默认值，不是p值")
    minimum_samples: int = Field(..., strict=True, ge=1, le=10000, description="两个窗口各自所需最小样本数；不足不判正常，无通用默认值")

    @field_validator("thresholds", mode="before")
    @classmethod
    def thresholds_numeric(cls, values):
        if not isinstance(values, list) or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
            raise ValueError("阈值必须是[0,1]有限数值列表，拒绝布尔和字符串")
        return values


class CNNDriftFeatureMapping(OnlineStrictModel):
    feature_name: str = Field(..., min_length=1, max_length=128, description="与漂移features同序的特征名称")
    channel: str = Field(..., min_length=1, max_length=128, description="父CNN输入通道名，按保存的input_variables核对")
    spatial_index: _typing.List[int] = Field(..., min_length=1, max_length=3, description="零起始空间位置，1D为[L]、2D为[H,W]、3D为[D,H,W]；不池化")

    @field_validator("spatial_index", mode="before")
    @classmethod
    def exact_indices(cls, values):
        if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values):
            raise ValueError("网格位置须非负整数，拒绝布尔或字符串")
        return values


class ParentCNNDriftRequest(OnlineStrictModel):
    drift: DriftRequest = Field(..., description="固定参考/当前窗口；参考样本ID须来自父原训练train切分")
    inputs: OnlineCNNInputReference = Field(..., description="与当前漂移窗口相同ID/顺序的CNN网格输入，不执行预测")
    feature_mapping: _typing.List[CNNDriftFeatureMapping] = Field(..., min_length=1, max_length=512,
        description="每个漂移特征显式映射一个通道/空间位置；拒绝重复位置，不认证物理单位")
