(function() {
  'use strict';
  const api = window.DSNNMLReviewWorkflows, el = id => document.getElementById(id);
  function run(target, fn) { try { el(target).textContent = JSON.stringify(fn(), null, 2); } catch(error) { el(target).textContent = error.message; } }
  function budget(id) { const value = el(id).value.trim(); if (!value) throw new Error('预算证据不可留空或默认补0。'); return Number(value); }
  el('review-training').addEventListener('click', () => run('review-plan', () => api.training(el('review-action').value)));
  el('review-retry').addEventListener('click', () => run('review-plan', () => api.retry(el('review-status').value,
    el('review-evidence').value, budget('review-elapsed'), budget('review-reserved'))));
  el('review-resource').addEventListener('click', () => run('review-resource-report', () => api.resource(el('review-role').value, el('review-use').value)));
  function metric(id) { const value = el(id).value.trim(); return value === '' ? null : Number(value); }
  el('review-compare').addEventListener('click', () => run('review-evaluation', () => api.comparison(metric('review-parent-error'), metric('review-child-error'), el('review-unit').value)));
  el('review-gate').addEventListener('click', () => run('review-gate-report', () => {
    const flags = {}; document.querySelectorAll('[data-gate]').forEach(input => { flags[input.dataset.gate] = input.checked; });
    return api.publication(flags);
  }));
  el('review-import').addEventListener('click', () => run('review-import-report', () => api.importedModel({})));
  el('review-source').textContent = JSON.stringify(api.source, null, 2);
})();
