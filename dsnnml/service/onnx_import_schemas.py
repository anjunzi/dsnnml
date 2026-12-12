"""Chinese-described HTTP contracts for controlled CNN initialization import."""
import hashlib
import json
import math
import typing as _typing
from typing import Any, Literal

from pydantic import BaseModel, Field, StrictInt, field_validator, model_validator

_FLAT_CONTRACT = "onnx-cnn-flat-normalized-initialization-v1"

_CONTRACT_BY_MODE = {
    "identity_preserve_source_semantics": "onnx-cnn-initialization-v1",
    "fixed_source_constants": "onnx-cnn-normalized-initialization-v1",
}
_LOSS_BY_MODE = {
    "identity_preserve_source_semantics": "raw_output_mse",
    "fixed_source_constants": "source_normalized_output_mse",
}


class OnnxInitializationSource(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["onnx-cnn-initialization-v1", "onnx-cnn-normalized-initialization-v1",
                      "onnx-cnn-flat-normalized-initialization-v1"] = Field(...,
        description="服务初始化制品合同版本，须与登记artifact及normalization严格配对")
    node_id: str = Field(..., min_length=1, max_length=256, description="配方中独立CNNFieldEncoder节点ID，须与目标组件一致")
    normalization: Literal["identity_preserve_source_semantics", "fixed_source_constants"] = Field(...,
        description="identity保留无包装源单位(mean=0/scale=1)；fixed仅使用源Sub/Div→CNN→Mul/Add的固定统计，不重新拟合；对应专用制品合同")
    artifact: _typing.Dict[str, Any] = Field(..., description="POST /onnx-initializations返回的完整artifact对象；服务核对ID、URI、版本、SHA256与合同")

    @model_validator(mode="after")
    def paired_source(self):
        expected = _CONTRACT_BY_MODE[self.normalization]
        if self.contract == _FLAT_CONTRACT and self.normalization == "fixed_source_constants":
            expected = _FLAT_CONTRACT
        if self.contract != expected:
            raise ValueError("初始化合同与归一化模式必须严格配对，不能替换源统计语义")
        return self


class OnnxInitializationCreate(BaseModel):
    model_config = {"extra": "forbid"}
    source_path: str = Field(..., min_length=1, max_length=4096,
        description="外部后端已物化的绝对本地ONNX文件路径；不接受URL、网络共享或外部权重文件，最大32MiB")
    source_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", description="原始ONNX完整字节的64位小写SHA256，不含sha256:前缀")
    target: _typing.Dict[str, Any] = Field(..., description="批准CNN目标：固定component_definition、input_variables/output_variables及对应空间轴；不含训练超参")
    training_probe: _typing.Dict[str, Any] = Field(..., description="显式探针数据：training_data为带版本/摘要/变量合同的本地NPZ ArtifactRef，split固定train；仅前2行、Adam一步")
    run_training_probe: Literal[True] = Field(..., description="必须显式true：授权本请求执行两行一步CPU探针，更新立即丢弃；不是正式训练Run")
    normalization: Literal["identity_preserve_source_semantics", "fixed_source_constants"] = Field(
        "identity_preserve_source_semantics",
        description="初始化归一化模式：默认仅无包装网格CNN；fixed_source_constants保留源Sub/Div→CNN→Mul/Add固定统计，使用归一化输出MSE；展平输入必须同时显式选择source_input_layout，不接受客户端统计")
    source_input_layout: Literal["grid", "flat_channel_first_c_order"] = Field("grid",
        description="源ONNX输入布局：默认grid为NCL/NCHW/NCDHW；flat_channel_first_c_order为[N,C×空间元素数]，仅允许单个受控Reshape且须配fixed_source_constants。训练NPZ始终保持六数组网格，不自动猜测布局")

    @model_validator(mode="after")
    def paired_layout(self):
        if self.source_input_layout != "grid" and self.normalization != "fixed_source_constants":
            raise ValueError("展平源布局必须显式配对fixed_source_constants，不能改变源统计语义")
        return self

    @field_validator("run_training_probe", mode="before")
    @classmethod
    def explicit_probe(cls, value):
        if value is not True:
            raise ValueError("必须显式传入布尔true以运行最小CPU探针")
        return value


class OnnxFlatInputLayout(BaseModel):
    model_config = {"extra": "forbid"}
    policy: Literal["flat_channel_first_c_order"] = Field(..., description="服务核验的通道优先C顺序展平策略，只读")
    flat_width: StrictInt = Field(..., ge=1, description="每条展平输入的元素总数，等于通道数乘各空间轴长度")
    grid_shape: _typing.List[StrictInt] = Field(..., min_length=2, max_length=4,
        description="不含批维度的目标网格形状：[C,L]、[C,H,W]或[C,D,H,W]，顺序不可改")
    reshape_shape: _typing.List[StrictInt] = Field(..., min_length=3, max_length=5,
        description="源单个Reshape实际形状，必须为[-1,C,空间轴]；-1仅用于批维度")
    shape_source: str = Field(..., min_length=1, description="ONNX图中经解析的形状张量来源名称，只读且参与摘要")
    shape_source_type: Literal["constant", "initializer"] = Field(..., description="形状来自固定Constant节点或initializer，不允许动态形状计算")
    allowzero: StrictInt = Field(..., ge=0, le=0, description="源Reshape的allowzero固定为0，不允许零尺寸替换语义")

    @model_validator(mode="after")
    def consistent_shape(self):
        if (any(value <= 0 for value in self.grid_shape)
                or self.reshape_shape != [-1, *self.grid_shape]
                or self.flat_width != math.prod(self.grid_shape)):
            raise ValueError("展平输入宽度、目标网格和Reshape必须一致")
        return self


class OnnxInitializationRecord(BaseModel):
    artifact: _typing.Dict[str, Any] = Field(..., description="算法服务登记的初始化ArtifactRef；提交订单时必须完整保留，不替换URI/版本/摘要")
    target: _typing.Dict[str, Any] = Field(..., description="该初始化制品绑定的批准CNN结构、变量顺序和空间轴")
    initial_state_sha256: str = Field(..., description="原始映射权重摘要，不是探针更新权重")
    training_ready: Literal[False] = Field(False, description="制品本身不授予训练许可；订单还需通过数据/图/设备/来源准入")
    normalization: Literal["identity_preserve_source_semantics", "fixed_source_constants"] = Field(
        "identity_preserve_source_semantics", description="经源图核验的初始化统计策略；订单必须使用同一模式")
    normalization_sha256: _typing.Union[str, None] = Field(None, pattern=r"^[0-9a-f]{64}$",
        description="固定源统计及其绑定的SHA256，仅fixed模式必有；无包装模式为null，不是客户端可修改参数")
    loss: Literal["raw_output_mse", "source_normalized_output_mse"] = Field("raw_output_mse",
        description="训练损失尺度：无包装为原单位MSE，固定统计包装为源统计归一化后的输出MSE；不声称继承原ONNX训练目标")
    input_layout: _typing.Union[OnnxFlatInputLayout, None] = Field(None,
        description="服务从源图核验的完整展平布局，仅展平合同必有；网格合同为null，不能作为请求参数回传")
    input_layout_sha256: _typing.Union[str, None] = Field(None, pattern=r"^[0-9a-f]{64}$",
        description="完整input_layout规范JSON的SHA256，仅展平合同必有；绑定原始输入顺序，不是训练许可证")

    @model_validator(mode="after")
    def paired_record(self):
        flattened = self.input_layout is not None
        expected = _FLAT_CONTRACT if flattened else _CONTRACT_BY_MODE[self.normalization]
        if (self.artifact.get("metadata", {}).get("contract_id") != expected
                or self.loss != _LOSS_BY_MODE[self.normalization]
                or (self.normalization_sha256 is not None) != (self.normalization == "fixed_source_constants")
                or flattened and self.normalization != "fixed_source_constants"
                or (self.input_layout_sha256 is not None) != flattened):
            raise ValueError("初始化登记响应的合同、统计摘要与损失策略不一致")
        if flattened:
            raw = json.dumps(self.input_layout.model_dump(), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
            if hashlib.sha256(raw).hexdigest() != self.input_layout_sha256:
                raise ValueError("展平布局与响应摘要不一致")
        return self
