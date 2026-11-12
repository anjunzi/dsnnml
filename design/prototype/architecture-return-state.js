/* Offline component design examples. No weights, network, persistence or execution. */
(function (root) {
  'use strict';
  const copy = value => JSON.parse(JSON.stringify(value));
  const catalog = typeof module !== 'undefined' && module.exports ? require('./component-catalog.js') : root.DSNNMLReferenceCatalog;
  const definition = id => catalog.items.find(item => item.id === id && item.classification === 'component');
  const defaults = {channels: [16, 32], kernel_size: 3};
  function initial() {
    const state = {actual: {role: 'actual', source: 'source_default_example', parameters: copy(defaults)},
      versions: {demo_arch_1: {role: 'target', parameters: copy(defaults), executable: false, weightsCreated: false}},
      components: {builtin_cnn: {id: 'builtin_cnn', name: '预置CNN', origin: 'builtin',
        baseAlgorithm: 'CNNFieldEncoder', architecture: 'demo_arch_1', version: 1}},
      composition: {revision: 1, nextNode: 1, nodes: [], edges: [], outputNode: '', trainingMode: 'staged', executable: false, validation: '尚未连线/校验'},
      combinations: [], nextVersion: 2, draft: {id: 'demo_cnn_draft', revision: 1, nodeId: 'cnn', component: 'builtin_cnn', architecture: 'demo_arch_1',
        step: '查看模型图', training: {epochs: 20, lr: 0.001}, artifact: 'demo_grid_reference',
        preflight: '未调用算法预检', executable: false}, edit: null};
    catalog.items.filter(item => item.classification === 'component' && item.id !== 'CNNFieldEncoder').forEach(item => {
      const id = 'builtin_' + item.id, architecture = 'default_' + item.id;
      state.components[id] = {id, name: item.name, origin: 'builtin', baseAlgorithm: item.id, architecture, version: 1};
      state.versions[architecture] = {role: 'target', parameters: copy(item.design_defaults), executable: false, weightsCreated: false};
    });
    return state;
  }
  function begin(state, componentId, targetNodeId) {
    if (state.edit) throw new Error('已有编辑会话。');
    const selected = componentId || state.draft.component;
    if (!Object.prototype.hasOwnProperty.call(state.components, selected)) throw new Error('组件不存在。');
    const component = state.components[selected];
    if (!definition(component.baseAlgorithm)) throw new Error('不能编辑组合模板或未知组件。');
    if (definition(component.baseAlgorithm).design_supported === false) throw new Error('此组件仅展示受控用法，不支持架构派生。');
    if (targetNodeId && !state.composition.nodes.some(n => n.nodeId === targetNodeId && n.componentId === selected)) throw new Error('原组合节点不匹配。');
    const next = copy(state);
    next.edit = {draftId: state.draft.id, revision: state.draft.revision, nodeId: state.draft.nodeId,
      boundArchitecture: state.draft.architecture, boundComponent: state.draft.component,
      componentId: selected, componentText: JSON.stringify(component),
      source: component.architecture, sourceText: JSON.stringify(state.versions[component.architecture]),
      returnStep: state.draft.step, targetNodeId: targetNodeId || '', compositionRevision: state.composition.revision};
    return next;
  }
  function parse(channelsText, kernelText) {
    // Presentation budget only; NOT the production API's layer/width limits.
    if (typeof channelsText !== 'string' || channelsText.length > 500) throw new Error('演示输入最多500字符。');
    let channels;
    try { channels = JSON.parse(channelsText); } catch (_) { throw new Error('通道须为完整JSON整数列表，例如[16,32]。'); }
    if (!Array.isArray(channels) || !channels.length || channels.length > 16
        || !channels.every(x => Number.isSafeInteger(x) && x > 0 && x <= 4096)) {
      throw new Error('演示画布限1至16层、每层1至4096的整数；不是生产参数上限。');
    }
    if (typeof kernelText !== 'string' || !/^\d+$/.test(kernelText.trim())) throw new Error('卷积核须为正奇数整数。');
    const kernel = Number(kernelText);
    if (!Number.isSafeInteger(kernel) || kernel <= 0 || kernel % 2 !== 1 || kernel > 99) {
      throw new Error('卷积核须为正奇数；本演示显示上限99，不是生产参数上限。');
    }
    return {channels, kernel_size: kernel};
  }
  function diagram(parameters, algorithm = 'CNNFieldEncoder') {
    if (algorithm !== 'CNNFieldEncoder') return definition(algorithm).summary_zh + '\n结构/算法配置（维度未物化）:\n' + JSON.stringify(parameters, null, 2);
    const lines = ['演示接口：内部输入 (B,2,8,8)，目标数量K=1（非数据检测结果）'];
    let width = 2;
    parameters.channels.forEach((next, i) => {
      lines.push('conv.' + (3 * i) + ': Conv2d ' + width + '→' + next + ', k=' + parameters.kernel_size
        + ', padding=' + Math.floor(parameters.kernel_size / 2) + ' → BN → ReLU；(B,' + next + ',8,8)');
      width = next;
    });
    lines.push('pool: AdaptiveAvgPool2d(1) → flatten(1) → head: Linear(' + width + ',1) → (B,1)');
    return lines.join('\n');
  }
  function preview(channelsText, kernelText, algorithm = 'CNNFieldEncoder') {
    let parameters;
    if (algorithm === 'CNNFieldEncoder') parameters = parse(channelsText, kernelText);
    else {
      const spec = definition(algorithm);
      if (spec && spec.design_supported === false) throw new Error('此组件不支持架构派生。');
      if (!spec || typeof channelsText !== 'string' || channelsText.length > 8000) throw new Error('未知组件或演示配置过长。');
      try { parameters = JSON.parse(channelsText); } catch (_) { throw new Error('请填写完整JSON结构对象。'); }
      if (!parameters || Array.isArray(parameters) || typeof parameters !== 'object') throw new Error('结构配置必须为对象。');
      for (const [key, value] of Object.entries(parameters)) {
        if (!spec.design_fields.includes(key)) throw new Error('此组件不开放该结构字段：' + key);
        const type = spec.parameter_types[key];
        const valid = value === null ? type.endsWith('|null') : type.startsWith('list[int]') ? Array.isArray(value) && value.length > 0 && value.length <= 16 && value.every(x => Number.isSafeInteger(x) && x > 0 && x <= 4096)
          : type.startsWith('list[str]') ? Array.isArray(value) && value.every(x => typeof x === 'string' && x.trim())
          : type.startsWith('int') ? Number.isSafeInteger(value) && value > 0 && value <= 4096
          : type.startsWith('float') ? typeof value === 'number' && Number.isFinite(value)
          : type.startsWith('str') ? typeof value === 'string' && value.trim().length > 0 : false;
        if (!valid) throw new Error('结构字段类型/演示边界错误：' + key);
      }
      for (const key of Object.keys(spec.design_defaults)) if (!Object.prototype.hasOwnProperty.call(parameters, key)) throw new Error('请保留默认结构字段：' + key);
      if ('dropout' in parameters && !(parameters.dropout >= 0 && parameters.dropout < 1)) throw new Error('dropout须在[0,1)。');
      if ('energy_threshold' in parameters && !(parameters.energy_threshold > 0 && parameters.energy_threshold <= 1)) throw new Error('能量阈值须在(0,1]。');
      if ('dt' in parameters && !(parameters.dt > 0)) throw new Error('dt须为正数。');
      for (const key of ['ridge', 'lambda_pde']) if (key in parameters && parameters[key] < 0) throw new Error(key + '不可为负。');
      if (parameters.c !== undefined && parameters.c !== null && parameters.c <= 0) throw new Error('c须为正数或null。');
      if (algorithm === 'TransformerAnomalyDetector' && parameters.d_model % parameters.n_heads !== 0) throw new Error('d_model须被n_heads整除。');
      if (algorithm === 'GNNTopologyModel' && !['sage', 'gat'].includes(parameters.aggregator)) throw new Error('aggregator须为sage或gat。');
    }
    return {role: 'target', parameters, diagram: diagram(parameters, algorithm), executable: false, weightsCreated: false};
  }
  function cancel(state) {
    const next = copy(state); next.edit = null; return next;
  }
  function save(state, channelsText, kernelText, apply, name = '自定义CNN') {
    if (typeof apply !== 'boolean') throw new Error('必须明确是否应用到原节点。');
    if (typeof name !== 'string' || !name.trim() || name.trim().length > 80) throw new Error('新组件名称需为1至80字。');
    const edit = state.edit;
    if (!edit) throw new Error('没有编辑会话。');
    const algorithm = state.components[edit.componentId].baseAlgorithm;
    const target = preview(channelsText, kernelText, algorithm);
    if (state.draft.id !== edit.draftId || state.draft.revision !== edit.revision
        || state.draft.nodeId !== edit.nodeId || state.draft.architecture !== edit.boundArchitecture
        || state.draft.component !== edit.boundComponent
        || JSON.stringify(state.components[edit.componentId]) !== edit.componentText
        || JSON.stringify(state.versions[edit.source]) !== edit.sourceText
        || (edit.targetNodeId && state.composition.revision !== edit.compositionRevision)) {
      throw new Error('原草稿、节点或设计版本已变更；未保存，请取消后重新打开。');
    }
    const next = copy(state), id = 'demo_arch_' + next.nextVersion,
      componentId = (algorithm === 'CNNFieldEncoder' ? 'custom_cnn_' : 'custom_' + algorithm + '_') + next.nextVersion;
    if (Object.prototype.hasOwnProperty.call(next.versions, id) || Object.prototype.hasOwnProperty.call(next.components, componentId)) throw new Error('设计版本ID冲突。');
    next.nextVersion++;
    next.versions[id] = {role: 'target', sourceVersion: edit.source, parameters: target.parameters,
      executable: false, weightsCreated: false};
    next.components[componentId] = {id: componentId, name: name.trim(), origin: 'custom',
      baseAlgorithm: algorithm, sourceComponent: edit.componentId, architecture: id, version: 1,
      designStatus: 'saved', algorithmStatus: 'not_registered', executable: false, weightsCreated: false};
    if (apply && edit.targetNodeId) {
      const node = next.composition.nodes.find(n => n.nodeId === edit.targetNodeId);
      node.componentId = componentId; node.architecture = id; node.componentVersion = 1;
      next.composition.revision++; next.composition.validation = '节点结构变更，待重新校验';
    } else if (apply) {
      next.draft.component = componentId; next.draft.architecture = id; next.draft.revision++;
      next.draft.preflight = '结构变更，待实际算法预检';
      next.draft.step = edit.returnStep;
    }
    next.edit = null;
    return next;
  }
  function concurrentChange(state) {
    const next = copy(state); next.draft.revision++; next.draft.training.epochs++; return next;
  }
  function addToComposition(state, componentId, contractId) {
    if (state.edit) throw new Error('请先完成或取消架构编辑。');
    if (!Object.prototype.hasOwnProperty.call(state.components, componentId)) throw new Error('请选择已有独立组件，不允许嵌套组合模板。');
    const next = copy(state), component = next.components[componentId];
    const spec = definition(component.baseAlgorithm), contract = spec.contracts.find(c => c.id === (contractId || spec.contracts[0].id));
    if (!contract) throw new Error('节点合同不存在。');
    next.composition.nodes.push({nodeId: 'node_' + next.composition.nextNode++,
      componentId, componentVersion: component.version, architecture: component.architecture, contractId: contract.id});
    next.composition.revision++;
    return next;
  }
  function nodeContract(state, id) {
    const node = state.composition.nodes.find(n => n.nodeId === id);
    if (!node) throw new Error('节点不存在。');
    const spec = definition(state.components[node.componentId].baseAlgorithm);
    return {node, spec, contract: spec.contracts.find(c => c.id === node.contractId)};
  }
  function connect(state, from, output, to, input) {
    if (state.edit) throw new Error('请先结束架构编辑。');
    const source = nodeContract(state, from), target = nodeContract(state, to);
    const a = source.contract.output_ports.find(p => p.name === output), b = target.contract.input_ports.find(p => p.name === input);
    if (from === to || !a || !b) throw new Error('端口不存在或自连接。');
    if (a.kind !== b.kind || a.format !== b.format || !source.contract.execution_shapes.some(x => target.contract.execution_shapes.includes(x))) throw new Error('端口制品类型/执行形状不兼容；不能以同名或同shape替代语义。');
    if (state.composition.edges.some(e => e.to === to && e.input === input)) throw new Error('目标端口已有输入。');
    const reachable = new Set([to]);
    for (let i = 0; i < state.composition.nodes.length; i++) for (const edge of state.composition.edges) if (reachable.has(edge.from)) reachable.add(edge.to);
    if (reachable.has(from)) throw new Error('连接会形成环路。');
    const next = copy(state); next.composition.edges.push({from, output, to, input}); next.composition.revision++;
    next.composition.validation = '结构连线已更新，语义/维度/基底/梯度/设备/执行适配待算法预检'; return next;
  }
  function removeNode(state, id) {
    if (state.edit) throw new Error('请先结束架构编辑。');
    nodeContract(state, id);
    const next = copy(state); next.composition.nodes = next.composition.nodes.filter(n => n.nodeId !== id);
    next.composition.edges = next.composition.edges.filter(e => e.from !== id && e.to !== id);
    next.composition.nodes.forEach(n => { if (n.targetNode === id) delete n.targetNode; });
    if (next.composition.outputNode === id) next.composition.outputNode = '';
    next.composition.revision++; next.composition.validation = '节点移除，待重新校验'; return next;
  }
  function configureGraph(state, mode, output, constraint, target) {
    if (state.edit) throw new Error('请先结束架构编辑。');
    if (!['staged', 'joint'].includes(mode)) throw new Error('未知训练模式。');
    if (nodeContract(state, output).spec.kind === 'physics_constraint') throw new Error('约束不能作为最终输出。');
    const next = copy(state); next.composition.trainingMode = mode; next.composition.outputNode = output;
    if (constraint) {
      if (nodeContract(state, constraint).spec.kind !== 'physics_constraint' || nodeContract(state, target).spec.kind !== 'neural_network') throw new Error('物理约束只能附着网络节点。');
      next.composition.nodes.find(n => n.nodeId === constraint).targetNode = target;
    }
    next.composition.revision++; next.composition.validation = '设计已配置；joint/损失/梯度/维度/基底需算法预检'; return next;
  }
  function validateGraph(state) {
    const graph = state.composition, findings = [];
    if (!graph.nodes.length || !graph.outputNode) findings.push('请选择节点和唯一最终输出');
    const ancestors = new Set(graph.outputNode ? [graph.outputNode] : []);
    for (let i = 0; i < graph.nodes.length; i++) for (const edge of graph.edges) if (ancestors.has(edge.to)) ancestors.add(edge.from);
    for (const node of graph.nodes) {
      const {spec, contract} = nodeContract(state, node.nodeId);
      if (spec.kind === 'physics_constraint' && !node.targetNode) findings.push(node.nodeId + '：约束未附着');
      if (spec.kind !== 'physics_constraint' && !ancestors.has(node.nodeId)) findings.push(node.nodeId + '：未通向最终输出');
      if (spec.kind === 'physics_constraint' && node.targetNode && !ancestors.has(node.targetNode)) findings.push(node.nodeId + '：附着目标未通向最终输出');
      for (const port of contract.input_ports) if (!graph.edges.some(e => e.to === node.nodeId && e.input === port.name)) findings.push(node.nodeId + '.' + port.name + '：需要外部数据绑定或上游制品');
    }
    findings.push('类型匹配不能证明维度、物理语义、POD坐标、对齐、损失/梯度、设备或交付就绪');
    findings.push('自定义组件尚未注册执行适配；固定模板展开也须等价验证');
    return {scope: 'offline_design_only', executable: false, findings};
  }
  function saveComposition(state, name) {
    if (state.edit) throw new Error('请先完成或取消架构编辑。');
    if (typeof name !== 'string' || !name.trim() || name.trim().length > 80 || !state.composition.nodes.length) {
      throw new Error('组合需有名称和至少一个组件节点。');
    }
    const next = copy(state);
    next.combinations.push({id: 'demo_combination_' + (next.combinations.length + 1), name: name.trim(),
      kind: 'composition', ...copy(next.composition), report: validateGraph(state), designStatus: 'draft', weightsCreated: false});
    return next; // A saved composition draft never becomes a base component.
  }
  const api = Object.freeze({initial, begin, preview, diagram, cancel, save, concurrentChange, addToComposition, saveComposition,
    connect, removeNode, configureGraph, validateGraph, definition, catalog});
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSNNMLArchitectureReturn = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
