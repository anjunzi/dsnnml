(function () {
  'use strict';
  const api = window.DSNNMLArchitectureReturn, el = id => document.getElementById(id);
  let state = api.initial();
  function show(page) {
    document.querySelectorAll('.page').forEach(x => x.classList.toggle('active', x.id === page));
    document.querySelectorAll('nav button[data-page]').forEach(x => x.classList.toggle('active', x.dataset.page === page));
  }
  function render() {
    el('arch-demo-draft').textContent = JSON.stringify(state.draft, null, 2);
    el('arch-demo-history').textContent = JSON.stringify(state.versions, null, 2);
    const algorithm = state.edit ? state.components[state.edit.componentId].baseAlgorithm : 'CNNFieldEncoder';
    const spec = api.definition(algorithm);
    el('arch-demo-actual').textContent = api.diagram(spec.design_defaults, algorithm) + '\n源码：' + spec.source_path;
    const selected = el('arch-demo-library-select').value;
    el('arch-demo-library-select').replaceChildren();
    Object.values(state.components).forEach(component => {
      const option = document.createElement('option'); option.value = component.id;
      option.textContent = component.name + ' · ' + component.id + ' · ' + (component.origin === 'builtin' ? '预置' : '自定义设计/未注册');
      el('arch-demo-library-select').appendChild(option);
    });
    el('arch-demo-library-select').value = state.components[selected] ? selected : 'builtin_cnn';
    el('arch-demo-library').textContent = JSON.stringify(state.components, null, 2);
    el('arch-demo-composition').textContent = JSON.stringify({draft: state.composition, saved: state.combinations}, null, 2);
    el('arch-demo-graph-report').textContent = '';
    renderContracts();
    el('arch-demo-templates').textContent = api.catalog.items.filter(x => x.classification === 'template')
      .map(x => x.name + '：' + x.summary_zh + '\n原合同：' + x.contracts.map(c => c.id).join(', ')).join('\n\n');
  }
  function renderContracts() {
    const component = state.components[el('arch-demo-library-select').value];
    if (!component) return;
    const spec = api.definition(component.baseAlgorithm), previous = el('arch-demo-contract').value;
    el('arch-demo-contract').replaceChildren();
    spec.contracts.forEach(contract => {
      const option = document.createElement('option'); option.value = contract.id; option.textContent = contract.id;
      el('arch-demo-contract').appendChild(option);
    });
    el('arch-demo-contract').value = spec.contracts.some(c => c.id === previous) ? previous : spec.contracts[0].id;
    el('arch-demo-ports').textContent = JSON.stringify(spec, null, 2);
  }
  function update() {
    try {
      const target = api.preview(el('arch-demo-channels').value, el('arch-demo-kernel').value,
        state.components[state.edit.componentId].baseAlgorithm);
      el('arch-demo-target').textContent = target.diagram;
      el('arch-demo-config').textContent = JSON.stringify(target, null, 2);
      el('arch-demo-error').textContent = '';
      el('arch-demo-save').disabled = el('arch-demo-apply').disabled = false;
    } catch (error) {
      el('arch-demo-target').textContent = '输入尚未有效，不展示上一次结构冒充当前结果。';
      el('arch-demo-config').textContent = '';
      el('arch-demo-error').textContent = error.message;
      el('arch-demo-save').disabled = el('arch-demo-apply').disabled = true;
    }
  }
  function open(componentId, nodeId) {
    state = api.begin(state, componentId, nodeId);
    const algorithm = state.components[state.edit.componentId].baseAlgorithm;
    const parameters = state.versions[state.edit.source].parameters;
    el('arch-demo-channels').value = algorithm === 'CNNFieldEncoder' ? JSON.stringify(parameters.channels) : JSON.stringify(parameters, null, 2);
    el('arch-demo-kernel').value = algorithm === 'CNNFieldEncoder' ? String(parameters.kernel_size) : '';
    el('arch-demo-kernel').disabled = algorithm !== 'CNNFieldEncoder';
    el('arch-demo-editor-heading').textContent = algorithm + ' 内部结构/算法配置 · target';
    el('arch-demo-name').value = state.components[state.edit.componentId].name + '（派生）';
    render(); update(); show('architecture-editor');
  }
  el('arch-demo-open').addEventListener('click', () => open());
  el('arch-demo-library-edit').addEventListener('click', () => {
    try { open(el('arch-demo-library-select').value); }
    catch (error) { el('arch-demo-library-status').textContent = error.message; }
  });
  el('arch-demo-library-select').addEventListener('change', renderContracts);
  el('arch-demo-library-add').addEventListener('click', () => {
    try {
      state = api.addToComposition(state, el('arch-demo-library-select').value, el('arch-demo-contract').value); render();
      el('arch-demo-library-status').textContent = '已按节点用法合同加入草稿；请连线并校验，不代表算法可执行。';
    } catch (error) { el('arch-demo-library-status').textContent = error.message; }
  });
  function graphAction(action) {
    try { state = action(); render(); el('arch-demo-library-status').textContent = '设计已更新，不代表算法预检或训练完成。'; }
    catch (error) { el('arch-demo-library-status').textContent = error.message; }
  }
  el('arch-demo-connect').addEventListener('click', () => graphAction(() => api.connect(state,
    el('arch-demo-from').value.trim(), el('arch-demo-output').value.trim(), el('arch-demo-to').value.trim(), el('arch-demo-input').value.trim())));
  el('arch-demo-remove').addEventListener('click', () => graphAction(() => api.removeNode(state, el('arch-demo-node').value.trim())));
  el('arch-demo-node-edit').addEventListener('click', () => {
    try {
      const node = state.composition.nodes.find(n => n.nodeId === el('arch-demo-node').value.trim());
      if (!node) throw new Error('请选择已有节点ID。');
      open(node.componentId, node.nodeId);
    } catch (error) { el('arch-demo-library-status').textContent = error.message; }
  });
  el('arch-demo-configure').addEventListener('click', () => graphAction(() => api.configureGraph(state,
    el('arch-demo-mode').value, el('arch-demo-final').value.trim(), el('arch-demo-constraint').value.trim(), el('arch-demo-target-node').value.trim())));
  el('arch-demo-validate').addEventListener('click', () => {
    el('arch-demo-graph-report').textContent = JSON.stringify(api.validateGraph(state), null, 2);
  });
  el('arch-demo-composition-save').addEventListener('click', () => {
    try {
      state = api.saveComposition(state, el('arch-demo-composition-name').value); render();
      el('arch-demo-library-status').textContent = '已保存独立的组合草稿快照，不进入基础组件库，不代表可执行。';
    } catch (error) { el('arch-demo-library-status').textContent = error.message; }
  });
  ['arch-demo-channels', 'arch-demo-kernel'].forEach(id => el(id).addEventListener('input', update));
  function save(apply) {
    try {
      const compositionEdit = Boolean(state.edit.targetNodeId);
      state = api.save(state, el('arch-demo-channels').value, el('arch-demo-kernel').value, apply, el('arch-demo-name').value);
      render(); show(compositionEdit ? 'component-library' : 'production');
      el(compositionEdit ? 'arch-demo-library-status' : 'arch-demo-status').textContent = apply ? '已创建新自定义组件并应用到原节点；待算法注册/预检，没有创建权重。'
        : '已创建新自定义组件，可在组件库再次选择；原生产草稿及节点引用不变，没有创建权重。';
    } catch (error) { el('arch-demo-error').textContent = error.message; }
  }
  el('arch-demo-save').addEventListener('click', () => save(false));
  el('arch-demo-apply').addEventListener('click', () => save(true));
  el('arch-demo-cancel').addEventListener('click', () => {
    const compositionEdit = Boolean(state.edit.targetNodeId);
    state = api.cancel(state); render(); show(compositionEdit ? 'component-library' : 'production');
    el('arch-demo-status').textContent = '未保存并返回原草稿；没有回滚其它编辑者的修改。';
  });
  el('arch-demo-conflict').addEventListener('click', () => {
    state = api.concurrentChange(state); render();
    el('arch-demo-error').textContent = '已模拟并发修改epochs；当前保存会被拒绝。';
  });
  document.querySelectorAll('nav button[data-page]').forEach(button => button.addEventListener('click', () => {
    if (state.edit) {
      state = api.cancel(state); render();
      el('arch-demo-status').textContent = '离开编辑页，未保存的目标编辑已丢弃；草稿未回滚。';
    }
  }));
  render();
})();
