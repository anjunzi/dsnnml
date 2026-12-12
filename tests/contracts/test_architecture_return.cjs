'use strict';
// Read-only fixtures plus an in-memory DOM adapter; no runtime or browser dependency.
const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const api = require('../../design/prototype/architecture-return-state.js');
const root = path.resolve(__dirname, '../..');
let count = 0;
function check(name, fn) { fn(); count++; console.log('PASS ' + name); }
check('actual default example matches source-derived descriptor', () => {
  const contract = JSON.parse(fs.readFileSync(path.join(root, 'contracts/cnn-actual-structure.json'), 'utf8'));
  assert.deepEqual(api.initial().actual.parameters.channels, contract.production_defaults.channels);
  assert.equal(api.initial().actual.parameters.kernel_size, contract.production_defaults.kernel_size);
});
check('preview and saved design derive from identical parameters', () => {
  const preview = api.preview('[8,16,32]', '5');
  assert.match(preview.diagram, /Conv2d 2→8, k=5, padding=2/);
  assert.match(preview.diagram, /Linear\(32,1\)/);
  const state = api.begin(api.initial()), before = JSON.stringify(state);
  const saved = api.save(state, '[8,16,32]', '5', true);
  assert.equal(JSON.stringify(state), before);
  assert.deepEqual(saved.versions.demo_arch_2.parameters, preview.parameters);
  assert.deepEqual(saved.actual, state.actual);
  assert.deepEqual(saved.versions.demo_arch_1, state.versions.demo_arch_1);
  assert.equal(saved.draft.architecture, 'demo_arch_2');
  assert.equal(saved.draft.nodeId, 'cnn');
  assert.equal(saved.draft.step, state.edit.returnStep);
  assert.deepEqual(saved.draft.training, state.draft.training);
  assert.equal(saved.draft.artifact, state.draft.artifact);
  assert.match(saved.draft.preflight, /待实际算法预检/);
  assert.equal(saved.draft.executable, false);
  assert.equal(saved.versions.demo_arch_2.weightsCreated, false);
});
check('save-only and cancel do not alter the original draft', () => {
  const base = api.initial(), edit = api.begin(base);
  assert.deepEqual(api.cancel(edit), base);
  const saved = api.save(edit, '[8]', '1', false);
  assert.deepEqual(saved.draft, base.draft);
  assert.ok(saved.versions.demo_arch_2);
  assert.equal(Object.keys(base.versions).length, 16);
});
check('invalid or partial input fails without mutation', () => {
  for (const [channels, kernel] of [['[16,', '3'], ['[]', '3'], ['[true]', '3'], ['[0]', '3'], ['[1.5]', '3'],
    ['null', '3'], ['[16]', ''], ['[16]', '2'], ['[16]', '3.1'], ['[16]', 'Infinity'], ['[4097]', '3'],
    [JSON.stringify(Array(17).fill(1)), '3'], ['[16]', '101']]) {
    const state = api.begin(api.initial()), before = JSON.stringify(state);
    assert.throws(() => api.save(state, channels, kernel, true));
    assert.equal(JSON.stringify(state), before);
  }
});
check('conflicting draft, node, source and binding cannot be overwritten', () => {
  for (const mutate of [s => s.draft.revision++, s => s.draft.nodeId = 'other', s => s.draft.id = 'other',
    s => s.draft.architecture = 'other', s => s.versions.demo_arch_1.parameters.kernel_size = 7]) {
    const state = api.begin(api.initial()); mutate(state);
    const before = JSON.stringify(state);
    assert.throws(() => api.save(state, '[8]', '1', true), /已变更/);
    assert.equal(JSON.stringify(state), before);
  }
  const state = api.concurrentChange(api.begin(api.initial()));
  assert.equal(api.cancel(state).draft.training.epochs, 21);
});
check('repeated versions retain lineage and duplicate save fails', () => {
  let state = api.initial();
  const initialVersionCount = Object.keys(state.versions).length;
  for (let n = 2; n <= 4; n++) state = api.save(api.begin(state), '[8]', '3', true);
  assert.equal(state.versions.demo_arch_4.sourceVersion, 'demo_arch_3');
  assert.equal(Object.keys(state.versions).length, initialVersionCount + 3);
  assert.throws(() => api.save(state, '[8]', '3', true), /会话/);
  const edit = api.begin(state); edit.nextVersion = 1;
  assert.throws(() => api.save(edit, '[8]', '3', true), /ID冲突/);
});
function controller() {
  const elements = new Map();
  function el(id) {
    if (!elements.has(id)) elements.set(id, {id, value: '', textContent: '', disabled: false, listeners: {},
      children: [], replaceChildren() { this.children = []; }, appendChild(child) { this.children.push(child); },
      classList: {toggle() {}}, addEventListener(event, fn) { this.listeners[event] = fn; },
      fire(event) { this.listeners[event](); }});
    return elements.get(id);
  }
  const nav = el('nav'); nav.dataset = {page: 'production'};
  const document = {createElement: () => ({value: '', textContent: ''}), getElementById: el, querySelectorAll: selector => selector === '.page'
    ? [el('production'), el('architecture-editor')] : [nav]};
  vm.runInNewContext(fs.readFileSync(path.join(root, 'design/prototype/architecture-return-ui.js'), 'utf8'),
    {window: {DSNNMLArchitectureReturn: api}, document});
  return el;
}
check('UI invalidates stale preview and applies a corrected design', () => {
  const el = controller(); el('arch-demo-open').fire('click');
  const actual = el('arch-demo-actual').textContent;
  el('arch-demo-channels').value = '[8,'; el('arch-demo-channels').fire('input');
  assert.equal(el('arch-demo-apply').disabled, true);
  assert.equal(el('arch-demo-config').textContent, '');
  el('arch-demo-channels').value = '[8,16]'; el('arch-demo-channels').fire('input');
  assert.equal(el('arch-demo-apply').disabled, false);
  el('arch-demo-apply').fire('click');
  assert.equal(JSON.parse(el('arch-demo-draft').textContent).architecture, 'demo_arch_2');
  assert.equal(el('arch-demo-actual').textContent, actual);
  el('arch-demo-open').fire('click');
  assert.equal(el('arch-demo-channels').value, '[8,16]');
});
check('UI save-only, conflict, navigation and cancel preserve original references', () => {
  const el = controller(); el('arch-demo-open').fire('click'); el('arch-demo-save').fire('click');
  assert.equal(JSON.parse(el('arch-demo-draft').textContent).architecture, 'demo_arch_1');
  el('arch-demo-open').fire('click'); el('arch-demo-conflict').fire('click'); el('arch-demo-apply').fire('click');
  assert.match(el('arch-demo-error').textContent, /已变更/);
  el('nav').fire('click');
  assert.equal(JSON.parse(el('arch-demo-draft').textContent).training.epochs, 21);
  el('arch-demo-open').fire('click'); el('arch-demo-cancel').fire('click');
  assert.equal(JSON.parse(el('arch-demo-draft').textContent).architecture, 'demo_arch_1');
});
check('HTML includes all UI controls and no unsafe persistence or runtime calls', () => {
  const html = fs.readFileSync(path.join(root, 'design/产品原型_DSNNML平台.html'), 'utf8');
  for (const file of ['architecture-return-state.js', 'architecture-return-ui.js']) {
    const source = fs.readFileSync(path.join(root, 'design/prototype', file), 'utf8');
    assert.ok(html.includes('src="prototype/' + file + '"'));
    assert.doesNotMatch(source, /\b(fetch|XMLHttpRequest|WebSocket|localStorage|indexedDB|sessionStorage|innerHTML)\b/);
    if (file.endsWith('ui.js')) for (const match of source.matchAll(/'(arch-demo-[a-z]+)'/g)) {
      assert.ok(html.includes('id="' + match[1] + '"'), match[1]);
    }
  }
});
check('saving registers a new component without changing builtins or existing instances', () => {
  const base = api.initial();
  const saved = api.save(api.begin(base), '[8]', '3', false, '我的CNN');
  assert.deepEqual(saved.components.builtin_cnn, base.components.builtin_cnn);
  assert.deepEqual(saved.draft, base.draft);
  assert.equal(saved.components.custom_cnn_2.architecture, 'demo_arch_2');
  assert.equal(saved.components.custom_cnn_2.name, '我的CNN');
  const composition = api.addToComposition(saved, 'custom_cnn_2');
  const derived = api.save(api.begin(composition, 'custom_cnn_2'), '[32]', '5', false, '二次派生');
  assert.equal(derived.components.custom_cnn_3.sourceComponent, 'custom_cnn_2');
  assert.deepEqual(derived.components.custom_cnn_2, saved.components.custom_cnn_2);
  assert.deepEqual(derived.composition, composition.composition);
  assert.throws(() => api.save(api.begin(base), '[8]', '3', false, ' '), /名称/);
});
check('composition references are version pinned and never registered as basic components', () => {
  let state = api.save(api.begin(api.initial()), '[8]', '3', false, 'CNN-A');
  state = api.addToComposition(api.addToComposition(state, 'builtin_cnn'), 'custom_cnn_2');
  state = api.addToComposition(state, 'custom_cnn_2');
  assert.equal(new Set(state.composition.nodes.map(n => n.nodeId)).size, 3);
  const saved = api.saveComposition(state, '组合A');
  assert.deepEqual(saved.combinations[0].nodes, state.composition.nodes);
  assert.equal(saved.combinations[0].executable, false);
  assert.equal(saved.combinations[0].designStatus, 'draft');
  assert.equal(saved.components.demo_combination_1, undefined);
  assert.throws(() => api.addToComposition(saved, 'demo_combination_1'), /独立组件/);
  const extended = api.addToComposition(saved, 'builtin_cnn');
  assert.equal(extended.combinations[0].nodes.length, 3);
});
check('library UI supports derived component selection and combination reuse', () => {
  const el = controller(); el('arch-demo-open').fire('click');
  el('arch-demo-name').value = '组件A'; el('arch-demo-save').fire('click');
  assert.match(el('arch-demo-library').textContent, /组件A/);
  el('arch-demo-library-select').value = 'custom_cnn_2';
  el('arch-demo-library-add').fire('click');
  el('arch-demo-composition-name').value = '组合A'; el('arch-demo-composition-save').fire('click');
  assert.equal(JSON.parse(el('arch-demo-composition').textContent).saved[0].nodes[0].componentId, 'custom_cnn_2');
  el('arch-demo-library-edit').fire('click');
  assert.equal(el('arch-demo-name').value, '组件A（派生）');
});
check('all 12 component configurations derive without changing source definitions', () => {
  assert.equal(api.catalog.items.length,18);
  assert.equal(api.definition('ResNet18ImageClassifier').design_supported,false);
  assert.equal(api.catalog.items.filter(x=>x.classification==='template').length,2);
  const state = api.initial();
  for (const component of Object.values(state.components)) {
    const spec = api.definition(component.baseAlgorithm);
    if (spec.design_supported === false) {
      assert.throws(() => api.begin(state, component.id), /不支持架构派生/);
      assert.throws(() => api.preview('{}', '', spec.id), /不支持架构派生/);
      continue;
    }
    const text = spec.id === 'CNNFieldEncoder' ? JSON.stringify(spec.design_defaults.channels) : JSON.stringify(spec.design_defaults);
    const saved = api.save(api.begin(state,component.id),text,'3',false,'派生'+spec.id);
    assert.deepEqual(saved.components[component.id],component);
    assert.equal(Object.keys(saved.components).length,17);
    assert.equal(saved.versions.demo_arch_2.executable,false);
    assert.deepEqual(saved.draft,state.draft);
  }
  assert.throws(()=>api.preview('{"channels":[16]}','3','LSTMBlackbox'),/不开放/);
  const t = {...api.definition('TransformerAnomalyDetector').design_defaults,n_heads:3};
  assert.throws(()=>api.preview(JSON.stringify(t),'3','TransformerAnomalyDetector'),/整除/);
  assert.throws(()=>api.preview('{"energy_threshold":0,"n_modes":null}','','PODReducer'),/能量/);
});
function fieldGraph() {
  let state = api.initial();
  for (const [name,contract] of [['PODReducer','staged_field_encoder'],['GNNTopologyModel','staged_field_network'],['PODDecoder','staged_field_decoder']]) {
    state = api.addToComposition(state,'builtin_'+name,contract);
  }
  state = api.connect(state,'node_1','coefficients','node_2','coefficients');
  return api.connect(state,'node_2','predicted_coefficients','node_3','coefficients');
}
check('graph enforces port contracts, one writer and acyclicity', () => {
  let state = fieldGraph();
  assert.equal(state.composition.edges.length,2);
  assert.throws(()=>api.connect(state,'node_1','coefficients','node_2','coefficients'),/已有输入/);
  assert.throws(()=>api.connect(state,'node_1','bad','node_3','coefficients'),/端口/);
  state = api.addToComposition(state,'builtin_GNNTopologyModel','staged_field_network');
  state = api.connect(state,'node_2','predicted_coefficients','node_4','coefficients');
  // Remove incoming edge to isolate the cycle guard from the one-writer guard.
  state.composition.edges = state.composition.edges.filter(e=>e.to!=='node_2');
  assert.throws(()=>api.connect(state,'node_4','predicted_coefficients','node_2','coefficients'),/环路/);
  state = api.addToComposition(state,'builtin_cnn');
  assert.throws(()=>api.connect(state,'node_2','predicted_coefficients','node_5','training_data'),/不兼容/);
});
check('output reachability, attachment and removals never grant execution', () => {
  let state = api.addToComposition(fieldGraph(),'builtin_PINNConstraint');
  assert.throws(()=>api.configureGraph(state,'joint','node_4','',''),/约束/);
  state = api.configureGraph(state,'staged','node_3','node_4','node_2');
  assert.equal(api.validateGraph(state).executable,false);
  assert.ok(!api.validateGraph(state).findings.some(x=>x.includes('未通向')));
  state = api.removeNode(state,'node_2');
  assert.equal(state.composition.edges.length,0);
  assert.equal(state.composition.nodes.find(n=>n.nodeId==='node_4').targetNode,undefined);
  assert.ok(api.validateGraph(state).findings.some(x=>x.includes('未通向')));
  state = api.addToComposition(state,'builtin_cnn');
  assert.equal(state.composition.nodes.at(-1).nodeId,'node_5');
});
check('editing a combination node changes only that node and rejects stale revisions', () => {
  let state = api.saveComposition(fieldGraph(),'快照');
  const original = JSON.parse(JSON.stringify(state));
  const text = JSON.stringify({...api.definition('GNNTopologyModel').design_defaults,hidden_dim:32});
  state = api.save(api.begin(state,'builtin_GNNTopologyModel','node_2'),text,'',true,'GNN32');
  assert.deepEqual(state.draft,original.draft);
  assert.deepEqual(state.combinations,original.combinations);
  assert.deepEqual(state.composition.nodes[0],original.composition.nodes[0]);
  assert.notEqual(state.composition.nodes[1].componentId,original.composition.nodes[1].componentId);
  let stale = api.begin(original,'builtin_GNNTopologyModel','node_2');
  stale.composition.revision++;
  assert.throws(()=>api.save(stale,text,'',true,'失效'),/已变更/);
});
console.log(count + ' checks passed; reference interaction only, no real browser or algorithm execution.');
