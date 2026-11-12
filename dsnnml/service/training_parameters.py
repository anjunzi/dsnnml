"""Aggregate authoritative form contracts without inventing training constraints."""

from dsnnml.domain.component_registry import COMPONENT_CATALOG_SCHEMA_VERSION, component_catalog
from dsnnml.domain.training_capabilities import training_capabilities
from dsnnml.service.schemas import (
    ComponentCatalog,
    IncrementalCandidateSubmit,
    JobRetryRequest,
    ProductionOrderSubmit,
    RetrainRequest,
    TrainingParameterCatalog,
)


def training_parameter_catalog() -> TrainingParameterCatalog:
    models = {"new_training": ProductionOrderSubmit, "retry": JobRetryRequest,
              "fine_tune": IncrementalCandidateSubmit, "retrain": RetrainRequest}
    capabilities = training_capabilities()
    return TrainingParameterCatalog(
        schema_version="1.0",
        validation_scope="declarative_only",
        training_capabilities=capabilities,
        request_schemas={
            mode["operation"]: models[mode["operation"]].model_json_schema()
            if mode["operation"] in models and mode["endpoint"] is not None else None
            for mode in capabilities["modes"]
        },
        component_catalog=ComponentCatalog(
            schema_version=COMPONENT_CATALOG_SCHEMA_VERSION,
            components=[item.to_dict() for item in component_catalog()],
        ),
        validation_notes_zh=[
            "目录只读，不创建任务；服务级 conditional 不是具体图或父模型的执行资格。",
            "每份 request_schemas[operation] 是独立文档；$ref 相对该文档的 $defs 解析，不相对聚合响应或 OpenAPI。",
            "request_schemas.fine_tune对应通用POST /jobs/{job_id}/candidates；SAC图的fine_tune另走sac-candidates，"
            "必须读取OpenAPI中该专用接口的SACCandidateSubmit及预检SACCandidateValidationRequest，不能套用通用候选Schema。",
            "new_training 与 retrain 可按节点组件及 node_contracts 配置 recipe_snapshot.nodes[].parameters；retrain 省略配置时复制原单。",
            "retry 只能修改其请求字段；fine_tune 只能修改候选请求字段，不能从组件目录放开被冻结的结构。",
            "default 是现有默认值，不是针对所选数据集的推荐值；没有范围、默认值或推荐值时不得自行补造。",
            "JSON Schema 不涵盖全部运行规则：严格类型、跨字段约束、ArtifactRef、模型图、设备和数据仍以提交及预检校验为准。",
            "planned、unsupported、未知入口或未知目录版本不开放提交；组件 trainable 不代表任意组合可生产。",
        ],
    )
