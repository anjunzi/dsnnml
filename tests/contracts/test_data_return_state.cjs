/* Node built-ins only. No browser, network, storage or algorithm imports. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const api = require('../../design/prototype/data-return-state.js');
let passed = 0;
function check(name, fn) { fn(); passed++; console.log('PASS ' + name); }
check('begin does not mutate draft or source', () => {
  const state = api.initial(), before = JSON.stringify(state), edit = api.begin(state);
  assert.equal(JSON.stringify(state), before);
  assert.deepEqual(edit.draft, state.draft);
  assert.deepEqual(edit.resources, state.resources);
});
check('cancel is lossless', () => {
  const state = api.initial();
  assert.deepEqual(api.cancel(api.begin(state)), state);
});
check('save atomically updates training ports only', () => {
  const state = api.begin(api.initial()), before = JSON.stringify(state);
  const saved = api.commit(state, '新版本', '非真实数据');
  assert.equal(JSON.stringify(state), before);
  assert.equal(saved.draft.bindings['pod.snapshots'], 'demo_v2');
  assert.equal(saved.draft.bindings['network.conditions'], 'demo_v2');
  assert.equal(saved.draft.bindings['assessment.retention_data'], 'demo_v1');
  assert.deepEqual(saved.draft.parameters, state.draft.parameters);
  assert.deepEqual(saved.resources.demo_v1, state.resources.demo_v1);
  assert.equal(saved.resources.demo_v2.actualFile, false);
  assert.equal(saved.draft.step, state.edit.returnStep);
  assert.equal(saved.draft.checks['assessment.retention_data'], state.draft.checks['assessment.retention_data']);
  assert.match(saved.draft.checks['pod.snapshots'], /待重新预检/);
  assert.match(saved.draft.checks['network.conditions'], /待重新预检/);
});
check('concurrent draft change cannot be overwritten or canceled away', () => {
  const state = api.concurrentChange(api.begin(api.initial())), before = JSON.stringify(state);
  assert.throws(() => api.commit(state, '新', ''), /已变更/);
  assert.equal(JSON.stringify(state), before);
  assert.equal(api.cancel(state).draft.parameters.epochs, 21);
});
check('source revision and binding conflicts are rejected', () => {
  for (const mutate of [s => s.resources.demo_v1.revision++, s => s.draft.bindings['network.conditions'] = 'different']) {
    const state = api.begin(api.initial()); mutate(state);
    const before = JSON.stringify(state);
    assert.throws(() => api.commit(state, '新', ''), /已变更/);
    assert.equal(JSON.stringify(state), before);
  }
});
check('invalid form, duplicate save, and version collision fail closed', () => {
  const state = api.begin(api.initial());
  assert.throws(() => api.commit(state, ' ', ''), /名称/);
  assert.throws(() => api.commit(state, '新', 'a'.repeat(501)), /备注/);
  const saved = api.commit(state, '新', '');
  assert.throws(() => api.commit(saved, '新', ''), /没有/);
  state.nextVersion = 1;
  assert.throws(() => api.commit(state, '新', ''), /ID冲突/);
});
check('repeated derivation retains full history', () => {
  let state = api.initial();
  for (let i = 2; i <= 4; i++) state = api.commit(api.begin(state), '版本' + i, '');
  assert.equal(Object.keys(state.resources).length, 4);
  assert.equal(state.resources.demo_v4.sourceVersion, 'demo_v3');
  assert.equal(state.draft.bindings['assessment.retention_data'], 'demo_v1');
});
check('HTML wires every controller ID and local script', () => {
  const root = path.resolve(__dirname, '../..');
  const html = fs.readFileSync(path.join(root, 'design/产品原型_DSNNML平台.html'), 'utf8');
  const ui = fs.readFileSync(path.join(root, 'design/prototype/data-return-ui.js'), 'utf8');
  for (const match of ui.matchAll(/el\('([^']+)'\)/g)) assert.ok(html.includes('id="' + match[1] + '"'), match[1]);
  for (const script of ['data-return-state.js', 'data-return-ui.js']) assert.ok(html.includes('src="prototype/' + script + '"'));
  assert.ok(html.indexOf('prototype/data-return-state.js') < html.indexOf('prototype/data-return-ui.js'));
  for (const file of ['data-return-state.js', 'data-return-ui.js']) {
    const source = fs.readFileSync(path.join(root, 'design/prototype', file), 'utf8');
    assert.doesNotMatch(source, /\b(fetch|XMLHttpRequest|WebSocket|localStorage|sessionStorage|indexedDB)\b/);
    assert.doesNotMatch(source, /innerHTML/);
  }
});
function controller() {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {id, textContent: '', value: '', listeners: {},
      classList: {toggle() {}}, addEventListener(event, fn) { this.listeners[event] = fn; },
      click() { this.listeners.click(); }});
    return elements.get(id);
  }
  const navigation = element('nav-production');
  navigation.dataset = {page: 'production'};
  const document = {getElementById: element, querySelectorAll: selector =>
    selector === '.page' ? [element('production'), element('data-editor')] : [navigation]};
  const source = fs.readFileSync(path.resolve(__dirname, '../../design/prototype/data-return-ui.js'), 'utf8');
  vm.runInNewContext(source, {window: {DSNNMLDataReturn: api}, document});
  return element;
}
check('controller saves text safely and can reopen the new version', () => {
  const el = controller();
  el('data-demo-open').click();
  el('data-demo-name').value = '<b>literal name</b>';
  el('data-demo-save').click();
  const draft = JSON.parse(el('data-demo-draft').textContent);
  assert.equal(draft.bindings['pod.snapshots'], 'demo_v2');
  assert.match(el('data-demo-status').textContent, /没有生成数组/);
  el('data-demo-open').click();
  assert.equal(el('data-demo-name').value, '<b>literal name</b>');
  el('data-demo-cancel').click();
  assert.deepEqual(JSON.parse(el('data-demo-draft').textContent), draft);
});
check('controller exposes conflict and navigation abandons only unsaved metadata', () => {
  const el = controller();
  el('data-demo-open').click();
  el('data-demo-conflict').click();
  el('data-demo-save').click();
  assert.match(el('data-demo-editor-status').textContent, /已变更/);
  el('nav-production').click();
  assert.equal(JSON.parse(el('data-demo-draft').textContent).parameters.epochs, 21);
  el('data-demo-open').click();
  el('data-demo-save').click();
  assert.equal(JSON.parse(el('data-demo-draft').textContent).bindings['pod.snapshots'], 'demo_v2');
});
console.log(passed + ' checks passed; offline state/static wiring only, not browser or algorithm verification.');
