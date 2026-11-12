"""Strict public control fields; service qualification remains a separate gate."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from dsnnml.service.cnn_control_plan import validate_policy_reference


class CNNControlPolicyReference(BaseModel):
    model_config = {"extra": "forbid"}
    policy_id: str = Field(..., strict=True, min_length=1, max_length=128, description="已登记控制策略ID；不是任意文件路径")
    policy_version: str = Field(..., strict=True, min_length=1, max_length=128, description="不可变策略版本")
    policy_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", strict=True, description="原始ONNX策略字节的SHA-256摘要，小写十六进制")
    target_component: Literal["CNNFieldEncoder"] = Field(..., description="目标组件；首版仅支持独立CNN")
    architecture_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", strict=True, description="解析后CNN架构、输入输出变量及网格形状摘要")
    initial_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$", strict=True, description="完整初始控制计划摘要，必须与本次训练参数一致")
    qualification_version: str = Field(..., strict=True, min_length=1, max_length=128, description="服务端维护者资格记录版本；引用版本不代表已获资格")

    @model_validator(mode="after")
    def validate_reference(self):
        validate_policy_reference(self.model_dump())
        return self


class CNNLearningRateControl(BaseModel):
    model_config = {"extra": "forbid"}
    warmup: int = Field(..., strict=True, ge=1, description="预热完整epoch数；预热期间不由策略调整学习率")
    interval: int = Field(..., strict=True, ge=1, description="策略决策间隔epoch数；首个决策边界为warmup+interval且须早于最后epoch")
    minimum: float = Field(..., strict=True, gt=0, allow_inf_nan=False, description="允许的学习率下界；须覆盖初始学习率")
    maximum: float = Field(..., strict=True, gt=0, allow_inf_nan=False, description="允许的学习率上界；必须严格大于下界")
    fallback: Literal["stop", "hold_last"] = Field("stop", description="异常策略动作处理：stop停止并保留检查点；hold_last沿用上一学习率，不自动裁剪")

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.minimum >= self.maximum:
            raise ValueError("学习率下界必须严格小于上界")
        return self


class CNNTrainingControl(BaseModel):
    model_config = {"extra": "forbid"}
    node_id: str = Field(..., strict=True, min_length=1, max_length=128, description="受控CNN节点ID，必须精确匹配独立CNN配方")
    control: CNNLearningRateControl = Field(..., description="冻结的学习率控制配置；epochs和初始lr继续取配方参数，不能在此重复指定")
    policy_reference: CNNControlPolicyReference = Field(..., description="已登记策略的完整固定引用；服务端仍须复验登记字节和当前资格")
    budget_seconds: int = Field(..., strict=True, ge=1, le=3600, description="本单根Run累计训练预算，整数秒1～3600；失败重试不得重置，不包含策略兼容预检许可")
