/* Bind the offline demonstration to the existing reference HTML only. */
(function () {
  'use strict';
  const api = window.DSNNMLDataReturn;
  let state = api.initial();
  const el = id => document.getElementById(id);
  function show(page) {
    document.querySelectorAll('.page').forEach(item => item.classList.toggle('active', item.id === page));
    document.querySelectorAll('nav button[data-page]').forEach(item => item.classList.toggle('active', item.dataset.page === page));
  }
  function render() {
    el('data-demo-draft').textContent = JSON.stringify(state.draft, null, 2);
    el('data-demo-versions').textContent = JSON.stringify(Object.values(state.resources), null, 2);
  }
  function cancel() {
    state = api.cancel(state);
    render();
    show('production');
    el('data-demo-status').textContent = '已取消并返回；未保存绑定，保留其它来源的草稿变更。';
  }
  el('data-demo-open').addEventListener('click', () => {
    try {
      state = api.begin(state);
      const resource = state.resources[state.edit.source];
      el('data-demo-name').value = resource.name;
      el('data-demo-note').value = resource.note;
      el('data-demo-editor-status').textContent = '来源 ' + resource.id + '；保存会派生新演示版本，旧版本不变。';
      show('data-editor');
    } catch (error) { el('data-demo-status').textContent = error.message; }
  });
  el('data-demo-cancel').addEventListener('click', cancel);
  el('data-demo-save').addEventListener('click', () => {
    try {
      state = api.commit(state, el('data-demo-name').value, el('data-demo-note').value);
      render();
      show('production');
      el('data-demo-status').textContent = '新演示版本已绑定两个训练端口；评估引用及其它参数不变，相关预检待重新执行。没有生成数组或权重。';
    } catch (error) { el('data-demo-editor-status').textContent = error.message; }
  });
  el('data-demo-conflict').addEventListener('click', () => {
    state = api.concurrentChange(state);
    render();
    el('data-demo-editor-status').textContent = '已模拟另一编辑者修改epochs；当前编辑保存将被拒绝。';
  });
  // Leaving via navigation abandons only the unsaved editor, never rolls back the draft.
  document.querySelectorAll('nav button[data-page]').forEach(button => button.addEventListener('click', () => {
    if (state.edit) {
      state = api.cancel(state);
      render();
      el('data-demo-status').textContent = '离开编辑页，未保存的元信息已丢弃；草稿未回滚。';
    }
  }));
  render();
})();
