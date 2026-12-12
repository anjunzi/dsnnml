"""Read-only fixed graph explanations. No manager, data source or device dependency."""
import typing as _typing
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field, StrictInt

# The Python 3.8 stdlib Literal cache can conflate 0 and False.
from typing_extensions import Literal

from dsnnml.domain.graph_shapes import infer_graph_shapes
from dsnnml.service.errors import error_payload
from dsnnml.service.model_shapes_api import Dimension, ModelShapeResult, ShapeLayer
from dsnnml.service.schemas import ApiError

router = APIRouter(tags=["固定组合Shape推导"])


class GraphShapeDimensions(BaseModel):
    model_config = {"extra": "forbid"}
    batch: _typing.Union[StrictInt, Literal['B']] = Field("B", description="逻辑调用批量1～1000000或B；不是数据总行数N，不改变训练batch_size")
    pod_modes: _typing.Union[_typing.Union[StrictInt, Literal['R']], None] = Field(None, description="共享实际POD阶数声明；自动选阶未知时R，已配置n_modes则沿用且不允许冲突；还受GNN/拟合样本/场维限制")


class GraphShapeSourceDeclaration(BaseModel):
    model_config = {"extra": "forbid"}
    source_job_id: str = Field(..., description="来源CNN任务ID，须与原图source_job_id一致；此处不读取任务")
    source_identity: str = Field(..., description="须与原图expected_source_identity一致的64位摘要声明；一致不等于来源已核验")
    structure: _typing.Dict[str, Any] = Field(..., description="来源预检report.source.structure的完整结构子集：有序输入/旧输出变量、网格轴、预置channels/kernel_size或保存CNN定义。不含权重/统计/路径；不猜来源默认值")


class GraphShapeRequest(BaseModel):
    model_config = {"extra": "forbid"}
    schema_version: Literal["1.0"] = Field("1.0", description="图Shape请求版本")
    graph: _typing.Dict[str, Any] = Field(..., description="完整ModelGraph；支持独立LSTM及实际训练约束、POD→GNN→Decoder、FieldSurrogate、同网格POD→LSTM→Decoder及JointTemporalField、冻结CNN→LSTM固定图，不是任意DAG")
    mode: Literal["inference", "forward", "reconstruct", "reconstruct_channels", "step"] = Field("inference", description="默认解释组合推理；FieldSurrogate默认等于reconstruct，可另选系数forward、分通道重建或batch=1有状态step。显式GNN固定图仅inference；同网格/Joint/冻结CNN/独立LSTM图的inference等于forward，不支持step；独立LSTM有状态step用单模型接口")
    task_dimensions: GraphShapeDimensions = Field(default_factory=GraphShapeDimensions, description="逻辑调用批量与共享POD秩声明")
    input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="GNN为pod.snapshots/network.conditions；FieldSurrogate为节点.training_data下五数组；同网格为pod.snapshots.times/snapshots，Joint为joint.training_data.times/snapshots；冻结CNN为节点.training_data下grids/targets/times/trajectory_ids/split。独立LSTM为节点.training_data.input_variables/output_variables两项[N,变量数]有序列投影，不声称Parquet持有同名数组；可省略，N未知不猜窗口数。节点ID沿用原图，不读取文件")
    source_models: _typing.Dict[str, GraphShapeSourceDeclaration] = Field(default_factory=dict, description="仅冻结CNN→LSTM必填对应CNN节点ID的来源声明；不得将来源结构塞进原图parameters，不读取来源权重")


class GraphPortShape(BaseModel):
    model_config = {"extra": "forbid"}
    transport: Literal["dataset_artifact", "pod_checkpoint", "gnn_checkpoint", "temporal_checkpoint", "cnn_feature_artifact", "model_artifact"] = Field(..., description="端口实际传递的数据/阶段/交付制品，不表示直接传递张量；cnn_feature_artifact为冻结特征阶段")
    tensor_shape: _typing.List[Dimension] = Field(..., description="端口关联的逻辑数值尺寸；训练目标与推理中间量按role区别；NPZ多数组容器可为空列表，具体尺寸见data_shapes，并非标量")
    role: Literal["training_data", "training_target", "inference_intermediate", "inference_output"] = Field(..., description="逻辑角色；训练目标不是GNN.forward的输入")
    description_zh: str = Field(..., description="端口运输与数值语义中文解释")


class GraphShapeNode(BaseModel):
    model_config = {"extra": "forbid"}
    node_id: str = Field(..., description="原配方节点ID，不按列表位置推断身份")
    component: str = Field(..., description="既有执行器名称")
    call: _typing.Union[ModelShapeResult, None] = Field(..., description="单模型节点局部报告；固定组合模板为null，内部调用在internal_calls，不伪装成独立模型")
    internal_calls: _typing.Dict[str, ModelShapeResult] = Field(default_factory=dict, description="固定模板内部真实模块/函数报告，层引用在各报告内局部有效；pod.encode_training_target为单独训练监督来源，不串接到条件输入")
    input_ports: _typing.Dict[str, GraphPortShape] = Field(..., description="原节点输入端口的制品及逻辑尺寸")
    output_ports: _typing.Dict[str, GraphPortShape] = Field(..., description="原节点输出端口的制品及逻辑尺寸")
    shape_ignored_parameters: _typing.List[str] = Field(..., description="不影响本次尺寸的现有参数名；不代表其值已经过训练/候选准入校验")


class GraphShapeEdge(BaseModel):
    model_config = {"extra": "forbid"}
    source_node: str = Field(..., description="来源节点")
    source_port: str = Field(..., description="来源端口")
    target_node: str = Field(..., description="目标节点")
    target_port: str = Field(..., description="目标端口")
    source_shape: _typing.List[Dimension] = Field(..., description="源逻辑张量尺寸")
    target_shape: _typing.List[Dimension] = Field(..., description="目标所需逻辑张量尺寸")
    role: Literal["training_supervision", "inference_dataflow"] = Field(..., description="训练监督来源或推理计算关系，不混为一条前向链")
    transport: Literal["pod_checkpoint", "gnn_checkpoint", "temporal_checkpoint", "cnn_feature_artifact"] = Field(..., description="既有阶段边真正传递的制品")
    adapter: _typing.Union[Literal['none', 'RestoreFeatureSequence'], None] = Field(None, description="无适配为null；CNN逐帧特征恢复序列为RestoreFeatureSequence，模型实际操作另列顶层adapters，不是新建配方节点")
    description_zh: str = Field(..., description="边及计算时机的中文解释")


class GraphBasisLink(BaseModel):
    model_config = {"extra": "forbid"}
    source_node: str = Field(..., description="产生POD基底/均值的节点")
    target_node: str = Field(..., description="使用同一基底的节点")
    basis_shape: _typing.List[Dimension] = Field(..., description="同一基底[D,R]，不是额外可学习参数")
    mean_shape: _typing.List[Dimension] = Field(..., description="同一均值[D]")
    description_zh: str = Field(..., description="共享/复制及身份校验边界")


class GraphConstraintCalculation(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["fixed-field-residual-shapes-v1"] = Field(..., description="固定标量场残差尺寸合同，不是任意PDE执行许可")
    mode: Literal["training_loss"] = Field(..., description="训练损失关系，不是模型forward或公开推理模式")
    input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="同次预测重建场field[B,D]，不包含真实数据内容")
    buffer_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="固定面积权重[D]、邻接[D,D]和固定lambda标量；解释常量尺寸，不声称是nn.Module注册buffer")
    layers: _typing.List[ShapeLayer] = Field(..., description="实际残差计算、空间规约、批均值、各标量求和与固定权重；主/侧引用相对此calculation")
    output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="各规范残差名及unweighted/weighted均为标量空轴[]")
    output_sources: _typing.Dict[str, str] = Field(..., description="每个标量输出对应的局部layers[i].output_shape引用")
    residual_names: _typing.List[str] = Field(..., description="原规则归一名称，momentum_smoothness对应momentum_conservation，不重复求和")
    parameter_count: Literal[0] = Field(..., description="固定规则/算子无可学习参数")
    operators_verified: Literal[False] = Field(..., description="静态解释不构造数值算子或核验实际摘要，始终false")
    formulations: _typing.Dict[str, str] = Field(..., description="真实离散残差的中文含义，不能解读成完整物理方程")
    limitations: _typing.List[str] = Field(..., description="固定范围、训练/候选批量限制及非生产准入边界")


class BlackboxVariableBinding(BaseModel):
    model_config = {"extra": "forbid"}
    index: int = Field(..., description="有序输入或输出末轴的零基实际列号")
    variable_name: str = Field(..., description="该列的实际变量名；普通能量规则位置回退时可能不叫Wf，不能据此确认物理适用")


class BlackboxConstraintCalculation(BaseModel):
    model_config = {"extra": "forbid"}
    contract: Literal["blackbox-residual-shapes-v1"] = Field(..., description="黑匣代数约束静态解释，不是新训练接口")
    mode: Literal["training_and_diagnostics"] = Field(..., description="分别描述训练惩罚和测试诊断，不是单次推理调用")
    strict_rules: bool = Field(..., description="由原配方的incremental/component_definition决定严格规则；不能由请求单独切换")
    input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="物理单位inputs[B,T,F]及同次模型反归一化predictions[B,T,K]")
    buffer_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="固定Python标量常数的空轴尺寸，不是nn.Module注册buffer")
    constants: _typing.Dict[str, float] = Field(..., description="原构造默认热物性/裕度/eps及固定权重值；只读解释，不是可配置参数接口")
    layers: _typing.List[ShapeLayer] = Field(..., description="真实变量选择、残差、排序、规约及聚合；索引为int64，其他数值按现有float32路径解释")
    layer_conditions: _typing.Dict[str, str] = Field(..., description="符号B的局部输出引用到B<2或B>=2条件；未激活分支不执行，B-1仅在B>=2分支有效")
    variable_bindings: _typing.Dict[str, _typing.Dict[str, BlackboxVariableBinding]] = Field(..., description="按规则列出每次变量选择的实际列名/索引，避免位置默认值误读")
    diagnostic_sources: _typing.Dict[str, str] = Field(..., description="已解析规则到局部层输出引用；诊断在测试窗口集合上调用")
    training_sources: _typing.Dict[str, str] = Field(..., description="启用时unweighted及weighted的局部引用；无有效训练规则或零权时为空，不伪造训练调用")
    output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="每项已解析诊断残差均为标量[]")
    training_output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="启用时两项训练聚合输出为标量[]，否则为空")
    requested_equations: _typing.List[str] = Field(..., description="图执行器合并、裁剪空白并去重后的请求规则")
    resolved_equations: _typing.List[str] = Field(..., description="真正完成变量绑定的规则，不含跳过项")
    training_equations: _typing.List[str] = Field(..., description="原工厂的训练规则列表；严格模式mass_conservation只诊断，普通模式仍列入")
    penalty_enabled: bool = Field(..., description="有有效训练规则且权重大于零；只说明损失分支，不授予训练许可")
    parameter_count: Literal[0] = Field(..., description="固定规则不增加可学习参数")
    warnings: _typing.List[str] = Field(..., description="原普通工厂的缺变量/未知规则跳过说明，保留原文本；严格模式不允许跳过")
    formulations: _typing.Dict[str, str] = Field(..., description="中文真实公式说明及物理边界，SFC实际为相对误差而非log_space")
    limitations: _typing.List[str] = Field(..., description="训练/诊断、单位、默认常数、符号分支和非生产许可边界")


class GraphShapeConstraint(BaseModel):
    model_config = {"extra": "forbid"}
    node_id: str = Field(..., description="原训练约束节点ID")
    source_node_ids: _typing.List[str] = Field(default_factory=list, description="LSTM多个普通约束节点合并后的全部原节点ID；只计算一个bundle，不重复乘权。其他路径未分组时为空")
    target_node: str = Field(..., description="约束的可训练GNN或LSTM节点")
    component: Literal["PINNConstraint"] = Field(..., description="训练规则，不是独立推理模型")
    input_shape: _typing.List[Dimension] = Field(..., description="固定场为重建场[B,D]；LSTM为物理单位预测[B,T,K]且另依赖inputs，见calculation")
    output_shape: _typing.List[Dimension] = Field(..., description="损失如启用则为标量空轴列表；普通LSTM可禁用，须看calculation.penalty_enabled而非据此认定执行")
    parameter_count: Literal[0] = Field(..., description="固定规则不持有可学习参数")
    equations: _typing.List[str] = Field(..., description="原固定规则名称，不转换成任意PDE执行支持")
    weight: float = Field(..., description="原固定lambda_pde；场图/严格候选须正数，普通LSTM允许0并禁用训练惩罚")
    calculation: _typing.Union[_typing.Union[GraphConstraintCalculation, BlackboxConstraintCalculation], None] = Field(None, description="按contract区分固定场与黑匣残差；真实逐运算、训练/诊断与权重，不影响原图推理输出")
    description_zh: str = Field(..., description="训练依赖及不属于推理链的说明")


class GraphShapeAdapter(BaseModel):
    model_config = {"extra": "forbid"}
    call_path: str = Field(..., description="真实适配操作所属方法，如_lift/reconstruct_channels；不是新增配方节点")
    operation: str = Field(..., description="实际reshape/轴展开/最后时刻选择的说明名称，不可作为执行表达式")
    input_shape: _typing.List[Dimension] = Field(..., description="适配前尺寸")
    output_shape: _typing.List[Dimension] = Field(..., description="适配后尺寸，保持批量/序列/空间/变量轴语义")
    parameter_count: Literal[0] = Field(..., description="reshape/选择/detach适配不增加可学习参数")
    description_zh: str = Field(..., description="源码行为与连接位置的中文说明")


class GraphParameterCounts(BaseModel):
    model_config = {"extra": "forbid"}
    trainable: int = Field(..., description="本组合优化器更新的参数数量")
    frozen: int = Field(..., description="组合实际持有但不更新的参数数量，不含BN统计等buffer")
    total: int = Field(..., description="trainable+frozen；不包含未复制的来源CNN回归头")


class GraphShapeSourceBinding(BaseModel):
    model_config = {"extra": "forbid"}
    source_job_id: str = Field(..., description="与图声明一致的来源任务ID")
    source_identity: str = Field(..., description="与图声明一致的固定摘要，不是本次实读凭据")
    weights_verified: Literal[False] = Field(..., description="静态Shape不读取权重或核验来源，始终false")


class GraphShapeResult(BaseModel):
    model_config = {"extra": "forbid"}
    schema_version: Literal["1.0"] = Field(..., description="报告版本")
    contract: Literal["graph-shapes-v1"] = Field(..., description="固定组合静态解释合同")
    mode: str = Field(..., description="实际解释模式，FieldSurrogate默认inference解析为reconstruct；同网格/Joint/冻结CNN解析为forward")
    graph_id: _typing.Union[str, None] = Field(..., description="原图标识；解析失败为空")
    execution_shape: _typing.Union[str, None] = Field(..., description="复用原执行分类：blackbox为独立LSTM，field_surrogate为场代理图/模板，same_grid_temporal_v1为同网格，joint_temporal_v1为Joint，cnn_temporal_v1为冻结CNN→LSTM；具体计算结构看nodes/internal_calls")
    valid: bool = Field(..., description="当前支持范围内图关系和尺寸可解释；不是可训练或生产就绪")
    shape_status: Literal["exact", "symbolic", "data_dependent", "unresolved"] = Field(..., description="精确、符号、拟合依赖或未能推导；最终场维已知不抹去中间R依赖")
    side_effects: Literal[False] = Field(..., description="不读数据/模型文件、不探测设备、不写任务")
    dispatch_authorized: Literal[False] = Field(..., description="Shape从不授权执行")
    input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="选定调用的数值输入，非数据文件；独立LSTM为inputs[B,T,F]；FieldSurrogate序列为[B,T,C]，step为[1,C]并附状态；同网格/Joint为history[B,T*D]；冻结CNN为grid_history[B,T*C*空间体积]")
    output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="选定调用的真实返回；GNN图为全场，FieldSurrogate.forward为系数，其余模式为稠密场/分通道场/状态；同网格/Joint最终next_field[B,D]，非内部[B,T,R]；冻结CNN最终next_targets[B,K]，非LSTM内部[B,T,K]")
    data_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="数据端口或容器内部数组的声明尺寸；N为对齐数据行数，非B或序列窗口长度")
    nodes: _typing.List[GraphShapeNode] = Field(..., description="按固定计算角色列节点与局部逐层说明，约束另列")
    adapters: _typing.List[GraphShapeAdapter] = Field(..., description="模板源码实际执行的reshape/选择/detach；无则为空，不自动发明reshape")
    edges: _typing.List[GraphShapeEdge] = Field(..., description="原配方阶段边；单节点模板为空，内部调用不能伪造为新增配方边")
    basis_links: _typing.List[GraphBasisLink] = Field(..., description="POD到GNN/LSTM及Decoder的基底依赖，非额外配方边；Joint内部共享基底不伪造节点连线")
    constraints: _typing.List[GraphShapeConstraint] = Field(..., description="训练约束关系；不算入推理输出或新神经网络")
    split_sizes: _typing.Dict[str, int] = Field(..., description="已知N时按原比例推导；GNN键train/validation/holdout，FieldSurrogate及同网格/Joint键train/validation/test，未知为空")
    window_counts: _typing.Dict[str, int] = Field(..., description="已知N时各分区窗口数，未知为空；FieldSurrogate同时间窗口为N_split-T+1，同网格/Joint下一步窗口为floor((N_split-T-1)/stride)+1")
    parameter_count: _typing.Union[int, None] = Field(..., description="组合可学习参数只计实际网络一次（GNN或LSTM）；Joint额外计入残差头，零初始化不豁免。未知R时null，基底/均值/RBF不重复计数；冻结CNN只计LSTM，另见parameter_counts")
    parameter_counts: _typing.Union[GraphParameterCounts, None] = Field(None, description="冻结CNN组合的参数归属；parameter_count等于trainable，不把冻结骨干或未用旧head算成训练参数。其他图未单列时null")
    source_bindings: _typing.Dict[str, GraphShapeSourceBinding] = Field(default_factory=dict, description="冻结CNN来源声明一致性；不是来源文件、权重或独立数据已核验")
    symbols: _typing.Dict[str, str] = Field(..., description="B/N/R含义，不能将声明当文件证据")
    data_dependencies: _typing.Dict[str, str] = Field(..., description="拟合依赖的共享POD秩及上界")
    request_sha256: _typing.Union[str, None] = Field(..., description="成功请求摘要；缓存还需服务版本，不是执行或来源凭据")
    error_items: _typing.List[ApiError] = Field(..., description="统一中文错误与location.field定位")
    limitations: _typing.List[str] = Field(..., description="范围、忽略项与生产复验边界")


@router.post("/model-graphs/infer-shapes", response_model=GraphShapeResult,
             summary="解释独立LSTM及训练约束、固定场图、FieldSurrogate、同网格/Joint及冻结CNN→LSTM的真实Shape，不读数据或训练")
def infer_shapes(body: GraphShapeRequest):
    result = infer_graph_shapes(body.graph, body.task_dimensions.model_dump(exclude_none=True, exclude_unset=True), body.input_shapes,
                                mode=body.mode, source_models={key: value.model_dump() for key, value in body.source_models.items()} or None)
    result["error_items"] = [error_payload(item["code"], item["description_zh"], field=item["field"],
        suggestion="请按已有固定图合同核对节点、端口、结构和尺寸；Shape不授予生产权限。") for item in result["error_items"]]
    return result
