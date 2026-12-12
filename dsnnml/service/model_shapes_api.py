"""Static model design explanation. No manager, dataset, device or model access."""
import typing as _typing
from typing import Any, Literal, Union

from fastapi import APIRouter
from pydantic import BaseModel, Field, StrictInt, StrictStr

from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.service.errors import error_payload
from dsnnml.service.schemas import ApiError

router = APIRouter(tags=["模型Shape推导"])
Dimension = Union[StrictInt, StrictStr]
ShapeMode = Literal["forward", "step", "policy", "networks", "encode", "decode", "predict", "reconstruct", "frequencies", "growth_rates", "lift", "lift_channels", "reduce", "transfer_function", "project", "derivative", "output", "rollout", "identify"]
TensorDtype = Literal["float32", "float64", "complex64", "complex128", "int64", "uint8"]


class ShapeDimensions(BaseModel):
    model_config = {"extra": "forbid"}
    batch: _typing.Union[StrictInt, Literal['B']] = Field("B", description="批量：1～1000000整数或符号B，不分配张量；PODProjection省略此字段为一维向量，显式传入才为二维批，project/rollout禁止")
    spatial_shape: _typing.Union[_typing.List[Dimension], None] = Field(None, min_length=1, max_length=3,
        description="按L/HW/DHW顺序的空间尺寸：2～1000000整数或对应轴符号；省略优先使用网格参数，否则保留符号。不得与网格参数冲突")
    sequence_length: _typing.Union[Dimension, None] = Field(None, description="LSTM forward为1～1000000整数或T；Transformer为2～max_len整数或T；两者省略用seq_len，否则T，step不可传。POD可选1～1000000或T，省略仅[B,D/R]，给出为[B,T,D/R]沿末轴投影")
    pod_modes: _typing.Union[_typing.Union[StrictInt, Literal['R']], None] = Field(None, description="GNN/POD/模态补偿的实际POD阶数声明；GNN为1～min(512,节点数×变量数)，POD受features/fit_samples及元素预算限制。缺省或R依赖拟合；POD配置固定n_modes时使用配置，不得冲突。模态补偿还须n_low＜R≤min(features,512)。PODProjection/PODIdentification必须显式整数1～min(states,256)，不接受R。不是已拟合证明")
    features: _typing.Union[StrictInt, None] = Field(None, description="POD/DMD必填全场末轴D，1～1000000；模态补偿可选全场维数1～4096，仅限制POD秩，不是网络输入。调用方负责展平/变量顺序，接口不做reshape")
    fit_samples: _typing.Union[StrictInt, None] = Field(None, description="实际拟合行数，可省略；POD/RBF为2～1000000，DMD为3～1000000。不是batch或切分前总行数；RBF多通道须填转成二维后的M×V行数")
    retained_modes: _typing.Union[_typing.Union[StrictInt, Literal['R']], None] = Field(None, description="仅DMD：实际保留模态数或R，不得冲突固定n_modes；N已知时≤min(D,N-1)，缺省自动阶数不猜值")
    prediction_steps: _typing.Union[_typing.Union[StrictInt, Literal['T']], None] = Field(None, description="DMD predict必填、reconstruct可选：1～1000000或T。reconstruct省略时源码取模态数R，不是拟合N；从拟合起始时刻预测，无batch轴")
    source_points: _typing.Union[StrictInt, None] = Field(None, description="RBF必填源点数S，2～1000000，受规划元素预算约束")
    target_points: _typing.Union[StrictInt, None] = Field(None, description="RBF必填目标点数G，1～1000000，受规划元素预算约束")
    coordinate_dim: _typing.Union[StrictInt, None] = Field(None, description="RBF必填坐标维数1、2或3，源点和目标点维数一致")
    channels: _typing.Union[StrictInt, None] = Field(None, description="仅RBF lift_channels必填：通道数V，1～1000000；空间轴升维而V保持不变，forward/lift不可传")
    state_dim: _typing.Union[StrictInt, None] = Field(None, description="仅SAC且必须显式提供：状态维度1～16，不读取环境矩阵猜测")
    states: _typing.Union[StrictInt, None] = Field(None, description="ROM必填全阶状态数n，2～1000000且order<n；PODProjection/PODIdentification必填1～2048，均受原尺寸/预算约束")
    inputs: _typing.Union[StrictInt, None] = Field(None, description="ROM必填输入数m，1～1000000；Krylov须1；PODProjection/PODIdentification必填1～128")
    outputs: _typing.Union[StrictInt, None] = Field(None, description="ROM必填输出数p，1～1000000；Krylov须1；PODProjection/PODIdentification必填1～512")
    reduced_order: _typing.Union[_typing.Union[StrictInt, Literal['R']], None] = Field(None, description="ROM实际降阶结果1～order或R；Krylov可能提前结束，未知保留R；BT成功时固定order。不是拟合证据")
    frequency_points: _typing.Union[_typing.Union[StrictInt, Literal['F']], None] = Field(None, description="ROM transfer_function复频点数，1～1000000或F，默认F；不是生产评估frequency_points参数，不指定网格数值；reduce不可传")
    action_dim: _typing.Union[StrictInt, None] = Field(None, description="仅SAC且必须显式提供：连续动作维度1～16，不是离散动作类别数")
    trajectory_steps: _typing.Union[StrictInt, None] = Field(None, description="PODProjection/PODIdentification rollout必填控制区间数T，1～10000整数；返回T+1状态及T起点输出，按现有元素/运算预算校验，不接受符号T")


    training_trajectory_steps: _typing.Union[_typing.List[StrictInt], None] = Field(None, min_length=1, max_length=128,
        description="仅PODIdentification identify必填：每条独立训练轨迹的控制区间数列表，每项1～10000，总转移≤10000且≥r+m+1；不跨轨迹配对，受既有元素/运算预算限制；无batch/sequence_length")


class ModelShapeRequest(BaseModel):
    model_config = {"extra": "forbid"}
    schema_version: Literal["1.0"] = Field("1.0", description="Shape请求合同版本")
    component: str = Field(..., min_length=1, max_length=128, description="执行器或逻辑组件名：CNNFieldEncoder、LSTMBlackbox、TransformerAnomalyDetector、GNNTopologyModel、SACAgent、PODReducer、PODDecoder、DMDReducer、RBFLifter、KrylovReducer、BalancedTruncationReducer、ModalTruncationCompensator、PODProjection、PODIdentification；不是custom身份")
    mode: ShapeMode = Field("forward", description="按组件选择真实方法：LSTM可step，SAC须policy/networks，PODReducer用forward/encode/decode，PODDecoder只decode；DMD无forward，选predict/reconstruct/frequencies/growth_rates；RBF选forward/lift/lift_channels；ROM只选reduce或降阶后transfer_function；PODProjection选project/encode/decode/derivative/output/step/rollout，无forward；PODIdentification仅identify/rollout，无独立step或encode")
    parameters: _typing.Dict[str, Any] = Field(..., description="结构子集：CNN/LSTM/Transformer/GNN/SAC按各自合同；模态补偿仅n_low/hidden，不支持派生定义；POD用n_modes/energy_threshold，DMD另有dt，RBF用c/ridge，ROM必填order及Krylov可选expansion_point，或传完整component_definition；PODDecoder空对象；PODProjection/PODIdentification仅必填有限正数sample_period_seconds，无派生定义。配置与定义互斥，不接收epochs/lr/文件。详见架构能力对照")
    task_dimensions: ShapeDimensions = Field(default_factory=ShapeDimensions, description="不读取数据时的显式维度声明")


class ShapeLayer(BaseModel):
    model_config = {"extra": "forbid"}
    index: int = Field(..., description="零基操作索引；单次调用按真实顺序，SAC networks在每个call_group内按真实顺序")
    module_path: _typing.Union[str, None] = Field(..., description="模型真实named_modules路径；函数式操作为null；共享Dropout可重复调用，不伪造模块名")
    operation: str = Field(..., description="真实操作名称，包括激活、归一化、池化及展平")
    operation_kind: Literal["module", "functional", "algorithm"] = Field(..., description="模块、函数操作或降阶/固定POD复合算法阶段；algorithm必须按说明解释，不冒充单个张量操作")
    description_zh: _typing.Union[str, None] = Field(None, description="复合算法阶段、循环汇集等的中文语义说明")
    loop_group: _typing.Union[str, None] = Field(None, description="循环体分组；frequency_points或trajectory_intervals内各行按单次迭代顺序重复，不把它当作批量solve")
    repeat_count: _typing.Union[Dimension, None] = Field(None, description="循环重复次数，如复频点数F或整数；不表示神经网络参数复制")
    additional_output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="同一次操作的其他输出；BT SVD主输出为sv，这里为U及Vh，可被后续侧输入引用")
    additional_output_dtypes: _typing.Dict[str, TensorDtype] = Field(default_factory=dict, description="其他输出类型，与additional_output_shapes对应")
    call_group: _typing.Union[str, None] = Field(None, description="SAC所属独立调用，如policy.forward、actor.forward、q1_t.forward或agent.alpha；networks中的不同组不能当成一条串行前向链")
    input_shape: _typing.List[Dimension] = Field(..., description="该操作输入维度")
    output_shape: _typing.List[Dimension] = Field(..., description="该操作输出维度")
    input_dtype: _typing.Union[TensorDtype, None] = Field(None, description="DMD/RBF/ROM操作主输入类型；未解释类型或DMD生成步号无张量输入时为空")
    output_dtype: _typing.Union[TensorDtype, None] = Field(None, description="DMD/RBF/ROM操作输出类型；DMD复数计算与取实部分开。未填写不推断成float32")
    side_input_dtypes: _typing.Dict[str, TensorDtype] = Field(default_factory=dict, description="已解释的侧输入类型，与side_input_sources对应；其他模型可为空")
    input_source: _typing.Union[str, None] = Field(None, description="有显式分支时的主输入来源，如layers[2].output_shape或buffer_shapes.node_pos；空表示沿顺序主链，不执行引用字符串")
    shape_status: Literal["exact", "symbolic", "data_dependent"] = Field(..., description="精确、含运行时符号或依赖拟合数据；当前CNN不生成数据依赖维度")
    parameter_count: _typing.Union[int, None] = Field(..., ge=0, description="本行拥有的可学习参数数量，不含缓冲区；Transformer未知窗口的位置编码、GNN未知秩的末层为null；GAT注意力向量计在函数式打分行，不重复计容器")
    source_field: str = Field(..., description="结构参数来源字段，供前端定位")
    state_input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="本层显式状态张量输入；LSTM step为h/c，forward使用隐式零状态故为空")
    state_output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="本层产生的状态张量；LSTM forward会丢弃这些h/c，step则传回，不等同于整体模型输出")
    side_input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="非主链侧输入；Transformer残差加法包含同形状的原始分支")
    side_input_sources: _typing.Dict[str, str] = Field(default_factory=dict, description="侧输入来源，如layers[1].output_shape；用于画连线，不能当成可执行表达式")
    parameter_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="需展开说明的真实参数路径及尺寸；注意力含QKV/out_proj，已计入该行，不重复计数；预置Transformer位置编码长度可为T；不是模块调用路径")
    logical_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="内部计算的逻辑尺寸；多头Q/K/V及分数不等于已物化张量、返回值或显存估计")


class ShapeTopology(BaseModel):
    model_config = {"extra": "forbid"}
    kind: Literal["annulus"] = Field(..., description="当前仅固定环面拓扑，不是任意用户图")
    aggregator: Literal["sage", "gat"] = Field(..., description="均值聚合或稀疏多头邻域注意力")
    node_count: int = Field(..., description="节点数量=n_rings×n_sectors，最多1024")
    directed_edge_count: int = Field(..., description="去重后有向邻居项总数；GAT含显式自环，SAGE仅按实际周期邻接；不是无向边数或补齐槽位数")
    max_neighbors: int = Field(..., description="真实最大度；GAT索引/掩码的第二轴K，不能固定假设为5")
    n_rings: int = Field(..., description="径向圈数")
    n_sectors: int = Field(..., description="周向扇区数，首尾环绕")
    field_dimension: int = Field(..., description="节点数×场变量数；仅尺寸声明，不证明POD基或重建有效")


class ShapeParameterSummary(BaseModel):
    model_config = {"extra": "forbid"}
    actor_parameter_count: int = Field(..., ge=0, description="Actor全部参数，含mean与log_std两个头")
    critic_parameter_count: int = Field(..., ge=0, description="单个Critic参数数；q1/q2/q1_t/q2_t各自独立拥有")
    temperature_parameter_count: int = Field(..., ge=0, description="自动温度log_alpha参数数，固定1")
    optimizer_parameter_count: int = Field(..., ge=0, description="优化器持有：Actor+两个Critic+温度；不含两个目标网络")
    target_parameter_count: int = Field(..., ge=0, description="两个目标网络参数总数，软更新而非优化器更新")
    total_network_parameter_count: int = Field(..., ge=0, description="完整智能体参数总数，含目标网络和温度；不是各分项再次相加")
    policy_module_parameter_count: int = Field(..., ge=0, description="交付策略模块持有参数，等于完整Actor含双头")
    deterministic_path_parameter_count: int = Field(..., ge=0, description="影响确定性输出的参数，Actor除log_std头；不是策略模块存储量，双头实际仍执行")


class ModelShapeResult(BaseModel):
    model_config = {"extra": "forbid"}
    schema_version: Literal["1.0"] = Field(..., description="报告版本")
    contract: Literal["model-shapes-v1"] = Field(..., description="统一静态Shape解释合同")
    component: str = Field(..., description="所请求的执行器")
    mode: ShapeMode = Field(..., description="本报告解释的调用或网络清单模式，不改变训练或执行许可")
    execution_scope: Literal["single_call", "network_inventory", "algorithm_stages"] = Field("single_call", description="单次调用、SAC独立网络清单或降阶/辨识/轨迹算法阶段；后两者不是神经网络forward/update")
    valid: bool = Field(..., description="结构与任务维度是否在当前推导支持范围内；不是生产就绪")
    shape_status: Literal["exact", "symbolic", "data_dependent", "unresolved"] = Field(..., description="整体维度状态；不支持或非法输入为unresolved，不假装数据依赖")
    side_effects: Literal[False] = Field(False, description="不读数据文件、不构造模型、不探测设备、不建订单或Run")
    dispatch_authorized: Literal[False] = Field(False, description="推导报告绝不授予执行权限")
    input_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="所选调用的张量输入；LSTM step另列state.h/c及空kv_cache，不是数据集容器或展平物理包装")
    output_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="CNN predictions=[B,K]；LSTM序列/状态；Transformer reconstruction=[B,T,F]；GNN coefficients=[B,R]；SAC action/网络分项；POD encode为coefficients=[B,(T),R]，forward/decode为reconstruction=[B,(T),D]。不是固定图最终输出")
    parameter_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="独立可训练叶张量尺寸；SAC networks的log_alpha=[1]不是缓冲区或请求输入")
    parameter_summary: _typing.Union[ShapeParameterSummary, None] = Field(None, description="SAC完整智能体参数分项；policy的逐层总数仅等于策略模块参数，不代表整个智能体")
    buffer_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(default_factory=dict, description="固定邻接/位置/POD基等缓冲区尺寸，不计入可学习参数，不证明POD已拟合或挂载")
    buffer_dtypes: _typing.Dict[str, TensorDtype] = Field(default_factory=dict, description="DMD/RBF/ROM及PODProjection/PODIdentification既有路径的缓冲区类型；DMD模态/谱/幅值为complex64、dt为float32；RBF为float32；ROM及PODProjection/PODIdentification为float64，后者持有只读NumPy数组而非nn.Module buffer。非任意dtype迁移推导")
    input_dtypes: _typing.Dict[str, TensorDtype] = Field(default_factory=dict, description="已解释的调用输入类型；DMD只有步数控制值无输入张量，所以为空")
    output_dtypes: _typing.Dict[str, TensorDtype] = Field(default_factory=dict, description="已解释的输出类型；DMD预测取实部及RBF为float32，ROM矩阵为float64、频域为complex128；未填类型不猜测")
    data_dependencies: _typing.Dict[str, str] = Field(default_factory=dict, description="数据依赖符号及原因；GNN/POD/DMD模态数R需拟合；模态补偿Q=R−n_low，Krylov可能提前结束为R；最终输出尺寸已知也可能仍有中间数据依赖")
    topology: _typing.Union[ShapeTopology, None] = Field(None, description="GNN固定环面拓扑及真实邻域规模；其他模型为空")
    intermediate_shapes: _typing.Dict[str, _typing.List[Dimension]] = Field(..., description="可解释的中间张量，pooled_features不是自动开放的组合图端口")
    layers: _typing.List[ShapeLayer] = Field(..., description="逐层操作清单；SAC networks按独立call_group分别列前向操作，不虚构单次Agent调用")
    parameter_count: _typing.Union[int, None] = Field(..., description="当前视图逐层拥有参数总数；SAC networks含目标网络/温度、policy含双头；POD仅拟合缓冲区故为0，即使秩未知也不是null。预置Transformer窗口未知、GNN或模态补偿秩未知、推导失败为null；不是显存估计")
    definition_sha256: _typing.Union[str, None] = Field(..., description="自定义组件原定义摘要；预置模型为null")
    request_sha256: _typing.Union[str, None] = Field(..., description="成功请求的结构/维度摘要；缓存还须绑定contract和服务版本，不是执行许可")
    symbols: _typing.Dict[str, str] = Field(..., description="运行时符号及解释，不执行表达式")
    error_items: _typing.List[ApiError] = Field(..., description="沿用统一错误合同，按code分流并使用location.field定位")
    limitations: _typing.List[str] = Field(..., description="解释范围及不可外推的能力")


@router.post("/model-architectures/infer-shapes", response_model=ModelShapeResult,
             summary="推导神经模型及POD/DMD/RBF/ROM结构Shape及参数量，不读取数据、不训练")
def infer_shapes(body: ModelShapeRequest):
    result = infer_model_shapes(body.component, body.parameters,
        body.task_dimensions.model_dump(exclude_none=True, exclude_unset=True), mode=body.mode)
    result["error_items"] = [error_payload(item["code"], item["description_zh"], field=item["field"],
        component=body.component, suggestion="请按现有组件定义合同修正结构或任务维度；该报告不授予训练权限。")
        for item in result["error_items"]]
    return result
