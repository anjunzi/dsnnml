"""Prepared public request mapping; no routing, registration or execution."""

from typing import Any, ClassVar, Dict, Literal, Type

from pydantic import Field, model_validator

from dsnnml.service.schemas import JobRetryRequest, ProductionOrderSubmit
from dsnnml.service.tpe_schemas import CNNTPEParameters


class TPERetryRequest(JobRetryRequest):
    model_config = {"extra": "forbid"}
    idempotency_key: str = Field(..., strict=True, min_length=1, max_length=128,
        description="必填来源Run内幂等键；只创建一个恢复子Run，重放不再次派发")

    @model_validator(mode="after")
    def nonblank_key(self):
        if not self.idempotency_key.strip():
            raise ValueError("TPE恢复幂等键不得为空白")
        return self


def _tpe_schema(schema):
    # These inherited options are not available for any TPE submission.
    for key in ("training_control", "initialization_source"):
        schema["properties"].pop(key, None)


class TPEOrderSubmit(ProductionOrderSubmit):
    """Reuse order fields, with explicit supported TPE differences."""

    model_config = {"json_schema_extra": _tpe_schema}
    _hpo_model: ClassVar[Type[CNNTPEParameters]] = CNNTPEParameters

    order_id: str = Field(..., strict=True, min_length=1, max_length=128,
                          pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
                          description="必填稳定生产单ID；TPE不会为重复请求重新随机生成订单身份")
    idempotency_key: str = Field(..., strict=True, min_length=1, max_length=128,
                                 description="必填非空白提交幂等键；重放只返回原始Run，不重复派发")
    device: Literal["cpu"] = Field("cpu", description="首版TPE公共合同仅CPU，不自动降级GPU请求")
    data_bindings: Dict[str, Any] = Field(
        ..., min_length=1, max_length=1,
        description="按 <节点ID>.training_data 绑定本地 grid-supervised-v1 NPZ 的 ArtifactRef，"
                    "提供 file URI 和文件 SHA-256 校验和。TPE 不接受 S3 输入或回存。")
    publication_required: bool = Field(False, strict=True, json_schema_extra={"const": False},
        description="TPE 仅支持本地交付；请省略此字段或传 false，不支持要求回存到 S3。")
    requested_delivery_format: Literal["onnx"] = Field(..., description="必须显式要求ONNX交付；不支持FMU或bundle")
    initialization_policy: Literal["runtime_policy", "fresh"] = Field("runtime_policy", description="仅普通新单初始化，不接受外部ONNX继承或增量候选搜索")
    delivery_options: Dict[str, Any] = Field(default_factory=dict, max_length=0,
        description="仅允许空对象；TPE不接受通用ONNX简化/FMU就绪选项，不静默丢弃这些字段")

    @model_validator(mode="after")
    def supported_request(self):
        if self.publication_required:
            raise ValueError("TPE 不支持要求回存到 S3")
        if not self.idempotency_key.strip() or not self.name.strip():
            raise ValueError("TPE名称与幂等键不得为空白")
        if self.delivery_options or self.training_control is not None or self.initialization_source is not None:
            raise ValueError("TPE不接受额外交付选项、训练控制或初始化来源")
        try:
            node = self.recipe_snapshot["nodes"][0]
            hpo = node["parameters"]["hpo"]
            if set(self.data_bindings) != {node["node_id"] + ".training_data"}:
                raise ValueError("TPE 必须绑定唯一 CNN 节点的 training_data")
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("TPE请求必须包含独立CNN及完整hpo配置") from exc
        self._hpo_model.model_validate(hpo)
        return self

    def frozen_order(self):
        """Stable copy: no generated identity/time and no dropped audit owner."""
        return self.model_dump(exclude={"idempotency_key", "training_control", "initialization_source",
                                        "publication_required"})
