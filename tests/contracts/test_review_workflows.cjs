'use strict';
// Node builtins only: no algorithm, server, filesystem writes or training.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const base = path.resolve(__dirname, '../..');
const api = require('../../design/prototype/review-workflows.js');
let count = 0;
function check(name, fn) { fn(); count++; console.log('PASS ' + name); }
check('copy preserves search while selected retrain removes HPO and weights', () => {
  const copy = api.training('copy_search'), selected = api.training('selected_config');
  assert.deepEqual(copy.parameters, api.source.parameters);
  assert.deepEqual(selected.parameters, api.source.selected.parameters);
  assert.equal(selected.parameters.hpo, undefined);
  assert.equal(selected.selectedCheckpoint, api.source.selected.checkpoint);
  for (const action of ['new','copy_search','selected_config','parent']) {
    const plan = api.training(action); assert.equal(plan.executable, false); assert.equal(plan.weightsCreated, false);
  }
  copy.parameters.hpo.max_trials = 99;
  assert.equal(api.training('copy_search').parameters.hpo.max_trials, 2);
  assert.throws(() => api.training('anything'));
});
check('retry carries trusted budgets and never resets exhaustion', () => {
  for (const status of ['canceled','running','succeeded']) assert.throws(() => api.retry(status, 'trusted', 1, 1));
  assert.equal(api.retry('failed','missing',0,0).allowed, false);
  assert.equal(api.retry('failed','trusted',120,0).allowed, false);
  assert.equal(api.retry('failed','trusted',0,256).allowed, false);
  const result = api.retry('failed','trusted',30,12);
  assert.equal(result.elapsedSecondsCarried,30); assert.equal(result.reservedEpochsCarried,12);
  assert.equal(result.actualResume,'pending_runtime_evidence');
  for (const bad of [-1, NaN, Infinity]) assert.throws(() => api.retry('failed','trusted',bad,0));
  assert.throws(() => api.retry('failed','trusted',0,1.5));
});
check('test resources never fit, select or calibrate', () => {
  for (const use of ['fit','select','calibrate']) assert.equal(api.resource('test',use).allowedByRole,false);
  assert.equal(api.resource('test','evaluate').allowedByRole,true);
  assert.equal(api.resource('basis','project').actualArtifactVerified,false);
  assert.throws(() => api.resource('unknown','fit'));
});
check('missing metrics stay null; improvement never grants approval', () => {
  assert.equal(api.comparison(null,0,'Pa').childMinusParent,null);
  const result = api.comparison(2,1,'Pa');
  assert.equal(result.childMinusParent,-1); assert.equal(result.status,'review_required');
  assert.equal(result.productionApproved,false); assert.equal(result.sourceIndependenceVerified,false);
  for (const bad of [-1,NaN,Infinity,'0']) assert.throws(() => api.comparison(bad,1,'Pa'));
});
check('all release gates required but checklist never publishes', () => {
  const keys = api.publication({}).missing;
  const all = Object.fromEntries(keys.map(key => [key,true]));
  assert.equal(api.publication(all).wouldPassChecklist,true);
  assert.equal(api.publication(all).actuallyPublished,false);
  for (const key of keys) assert.equal(api.publication({...all,[key]:false}).wouldPassChecklist,false);
  const imported = api.importedModel({});
  assert.equal(imported.algorithmStatus,'controlled_cnn_cpu_available');
  assert.equal(imported.demoExecuted,false);
  assert.equal(imported.trainingReady,false);
  assert.deepEqual(imported.supported.spatialDimensions,[1,2,3]);
  assert.equal(imported.supported.registration,'POST /onnx-initializations');
  assert.equal(imported.supported.initializationPolicy,'import_onnx');
  assert.ok(imported.unsupported.includes('arbitrary_onnx'));
  const checked = api.importedModel(Object.fromEntries(imported.required.map(key=>[key,true])));
  assert.deepEqual(checked.missing,[]);
  assert.equal(checked.demoExecuted,false);
  assert.equal(checked.trainingReady,false);
  assert.equal(checked.inferenceImpliesTrainable,false);
  assert.match(checked.note,/非幂等/);
});
check('HTML wiring and mock DOM preserve blank evidence and metrics', () => {
  const html = fs.readFileSync(path.join(base,'design/产品原型_DSNNML平台.html'),'utf8');
  const ui = fs.readFileSync(path.join(base,'design/prototype/review-workflows-ui.js'),'utf8');
  const elements = new Map();
  function el(id) { if (!elements.has(id)) elements.set(id,{value:'',textContent:'',events:{},addEventListener(k,fn){this.events[k]=fn;}}); return elements.get(id); }
  for (const match of ui.matchAll(/'(review-[a-z-]+)'/g)) assert.ok(html.includes('id="'+match[1]+'"'),match[1]);
  for (const file of ['review-workflows.js','review-workflows-ui.js']) {
    assert.ok(html.includes('src="prototype/'+file+'"'));
    assert.doesNotMatch(fs.readFileSync(path.join(base,'design/prototype',file),'utf8'),/\b(fetch|XMLHttpRequest|WebSocket|localStorage|indexedDB|sessionStorage|innerHTML)\b/);
  }
  vm.runInNewContext(ui,{window:{DSNNMLReviewWorkflows:api},document:{getElementById:el,querySelectorAll:()=>[]}});
  el('review-status').value='failed'; el('review-evidence').value='trusted';
  el('review-retry').events.click(); assert.match(el('review-plan').textContent,/不可留空/);
  el('review-compare').events.click(); assert.equal(JSON.parse(el('review-evaluation').textContent).parentError,null);
  el('review-action').value='selected_config'; el('review-training').events.click();
  assert.equal(JSON.parse(el('review-plan').textContent).parameters.hpo,undefined);
  el('review-gate').events.click(); assert.equal(JSON.parse(el('review-gate-report').textContent).actuallyPublished,false);
});
console.log(count+' checks passed; offline reference only.');
