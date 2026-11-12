/* Pure offline decisions. These records are explanatory, not API requests/results. */
(function(root) {
  'use strict';
  const copy = value => JSON.parse(JSON.stringify(value));
  const source = {id: 'demo_search', parent: null, parameters: {channels: [16,32], kernel_size: 3, epochs: 2,
    lr: .001, batch_size: 16, seed: 42, hpo: {search_space: {lr: [.001,.003]}, max_trials: 2, timeout_seconds: 120, seed: 9}},
    selected: {trial: 'demo_trial_2', checkpoint: 'demo_checkpoint_2', parameters: {channels: [16,32], kernel_size: 3,
      epochs: 2, lr: .003, batch_size: 16, seed: 42}}};
  function training(action) {
    const plan = {role: 'offline_target', submitted: false, weightsCreated: false, executable: false, sourceId: source.id};
    if (action === 'copy_search') return {...plan, operation: 'new_training', initialization_policy: 'fresh', parameters: copy(source.parameters),
      note: '复制完整搜索空间/顺序种子/预算；不是复用选中权重。父候选+HPO目前互斥，不由复制绕过。'};
    if (action === 'selected_config') return {...plan, operation: 'retrain', initialization_policy: 'fresh', parameters: copy(source.selected.parameters),
      selectedTrial: source.selected.trial, selectedCheckpoint: source.selected.checkpoint,
      note: '仅采用选中候选有效配置，去掉hpo；不继承其权重，不覆盖来源搜索。实际请求须由retrain Schema/预检转换。'};
    if (action === 'parent') return {...plan, operation: 'fine_tune', parameters: {epochs: 2, batch_size: 16, lr: .0001, seed: 42},
      frozen: ['architecture','input/output semantics','parent normalization'], optimizer: 'new_Adam_for_CNN',
      note: '须原生非HPO父资格及摘要验证；CNN更新策略及显式完整模块继承已接cnn_update_policy/cnn_transfer，本离线示例不执行。不支持张量切片或自动形状匹配，不伪造父身份。'};
    if (action === 'new') return {...plan, operation: 'new_training', initialization_policy: 'fresh',
      note: '从头训练只在图级能力允许fresh时提交；runtime_policy默认可能复用状态。需选择数据和完整合法配方。'};
    throw new Error('未知训练操作。');
  }
  function retry(status, evidence, elapsed, reserved) {
    if (status !== 'failed') throw new Error('只有failed可直接retry；canceled/succeeded不能。');
    if (![elapsed,reserved].every(Number.isFinite) || elapsed < 0 || !Number.isInteger(reserved) || reserved < 0) throw new Error('预算记录无效。');
    if (evidence !== 'trusted') return {allowed: false, actualResume: 'unknown', reason: '缺可信终态预算/身份/恢复证据；不允许将硬中断当作新预算。'};
    if (elapsed >= 120 || reserved >= 256) return {allowed: false, actualResume: 'unknown', reason: '演示搜索预算已耗尽，不自动重置。'};
    return {allowed: true, actualResume: 'pending_runtime_evidence', elapsedSecondsCarried: elapsed, reservedEpochsCarried: reserved,
      note: '仅演示受理条件；预扣不等于完成。epoch0+batch>0也可能有效，需实际resume_status及来源证明。'};
  }
  function resource(role, operation) {
    if (!['train','validation','calibration','test','parent_weights','basis','environment','source_operator'].includes(role)) throw new Error('未知资源角色。');
    const scopes = {fit: ['train'], select: ['validation'], calibrate: ['calibration'], evaluate: ['test'],
      inherit: ['parent_weights'], project: ['basis'], control: ['environment'], project_rom: ['source_operator']};
    return {allowedByRole: Boolean(scopes[operation] && scopes[operation].includes(role)), role, operation,
      actualArtifactVerified: false, note: '角色审核与格式/维度/真实内容验证独立；测试专用资源不能拟合或选优。POD投影还需源算子/基底合同。'};
  }
  function comparison(parentError, childError, unit) {
    const valid = value => value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0);
    if (!valid(parentError) || !valid(childError)) throw new Error('误差须为非负有限数或null，缺失值不得补0。');
    return {status: 'review_required', parentError, childError, unit,
      childMinusParent: parentError === null || childError === null ? null : childError - parentError,
      direction: '负值表示此误差指标下降；不是统计显著或全局无遗忘结论', usedForSelection: false,
      sourceIndependenceVerified: false, productionApproved: false,
      note: '父子须相同test行；原父、从头基线、选中结果分开。CNN评估容器仍需六数组，但仅test参与比较。宏平均勿混称单一物理单位。'};
  }
  function publication(evidence) {
    const required = ['executionSucceeded','independentTestReviewed','requiredAcceptancePassed','artifactPresent',
      'digestAndFormatVerified','sameFinalIdentity','humanApproved'];
    const missing = required.filter(name => evidence[name] !== true);
    return {role: 'offline_gate_demonstration', missing, wouldPassChecklist: missing.length === 0, actuallyPublished: false,
      note: '同一最终身份的运行、测试、验收、文件及批准缺一不可；通过清单也不自动授予推理/再训练资格。'};
  }
  function importedModel(evidence) {
    const required = ['safeParsed','externalDataChecked','approvedArchitecture','allWeightsMapped','preprocessingKnown',
      'initialParity','trainingProbe','probeUpdatesDiscarded'];
    return {role: 'offline_import_reference', algorithmStatus: 'controlled_cnn_cpu_available',
      demoExecuted: false, trainingReady: false, inferenceImpliesTrainable: false, required,
      supported: {component: 'CNNFieldEncoder', spatialDimensions: [1,2,3], device: 'cpu',
        registration: 'POST /onnx-initializations', query: 'GET /onnx-initializations/{artifact_id}',
        training: 'POST /production-orders', initializationPolicy: 'import_onnx'},
      unsupported: ['arbitrary_onnx','gpu','hpo','composition','incremental'],
      missing: required.filter(key => evidence[key] !== true), adaptationIdentity: 'original bytes + adapter config + clean mapped weights',
      verificationIdentity: 'probe/report identity separate; revalidation appends a report',
      note: '受控CNN导入已接通；须单文件本地ONNX、批准定义和六数组数据，显式两行一步CPU探针。登记非幂等，勿盲重试；原始映射权重不包含探针更新。登记后仍须生产单重验，本演示不发请求、不创建制品/权重；勾选清单不是训练许可。'};
  }
  const api = {source: copy(source), training, retry, resource, comparison, publication, importedModel};
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.DSNNMLReviewWorkflows = api;
})(globalThis);
