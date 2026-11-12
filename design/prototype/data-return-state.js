/* Offline reference only. Pure transitions; no storage, network or algorithm calls. */
(function (root) {
  'use strict';
  const clone = value => JSON.parse(JSON.stringify(value));
  function initial() {
    return {
      demoOnly: true, nextVersion: 2,
      resources: {demo_v1: {id: 'demo_v1', revision: 1, name: '场数据（演示）', note: '仅元信息示例', actualFile: false}},
      draft: {id: 'demo_draft', revision: 1, step: '绑定数据',
        parameters: {epochs: 20, lr: 0.001},
        bindings: {'pod.snapshots': 'demo_v1', 'network.conditions': 'demo_v1', 'assessment.retention_data': 'demo_v1'},
        checks: {'pod.snapshots': '历史演示记录', 'network.conditions': '历史演示记录', 'assessment.retention_data': '历史演示记录'}},
      edit: null
    };
  }
  function begin(state) {
    if (state.edit) throw new Error('已有编辑会话，请先取消或返回。');
    const next = clone(state);
    const ports = ['pod.snapshots', 'network.conditions'];
    const source = state.draft.bindings[ports[0]];
    if (!ports.every(port => state.draft.bindings[port] === source)) {
      throw new Error('关联训练端口版本不一致，需先协调绑定，不能自动覆盖。');
    }
    next.edit = {source, ports, draftId: state.draft.id, draftRevision: state.draft.revision,
      resourceRevision: state.resources[source].revision, returnStep: state.draft.step};
    return next;
  }
  function cancel(state) {
    const next = clone(state);
    next.edit = null;
    return next; // Never restore an old draft over concurrent changes.
  }
  function commit(state, name, note) {
    const edit = state.edit;
    if (!edit) throw new Error('没有有效编辑会话。');
    if (typeof name !== 'string' || !name.trim() || name.trim().length > 80
        || typeof note !== 'string' || note.length > 500) {
      throw new Error('名称需为1至80字，备注不超过500字。');
    }
    if (state.draft.id !== edit.draftId || state.draft.revision !== edit.draftRevision
        || !state.resources[edit.source] || state.resources[edit.source].revision !== edit.resourceRevision
        || !edit.ports.every(port => state.draft.bindings[port] === edit.source)) {
      throw new Error('草稿或数据版本已变更，未保存。请取消返回后重新编辑。');
    }
    const next = clone(state);
    const id = 'demo_v' + next.nextVersion;
    if (Object.prototype.hasOwnProperty.call(next.resources, id)) throw new Error('演示版本ID冲突，未保存。');
    next.nextVersion += 1;
    next.resources[id] = {id, revision: 1, name: name.trim(), note,
      sourceVersion: edit.source, actualFile: false};
    for (const port of edit.ports) {
      next.draft.bindings[port] = id;
      next.draft.checks[port] = '待重新预检（未调用算法）';
    }
    next.draft.revision += 1;
    next.draft.step = edit.returnStep;
    next.edit = null;
    return next;
  }
  function concurrentChange(state) {
    const next = clone(state);
    next.draft.parameters.epochs += 1;
    next.draft.revision += 1;
    return next;
  }
  const api = Object.freeze({initial, begin, cancel, commit, concurrentChange});
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSNNMLDataReturn = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
