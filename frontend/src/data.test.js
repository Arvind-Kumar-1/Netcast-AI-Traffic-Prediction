import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { validateReadings, parseUpload, buildRequest, toCSV } from './data.js';
const rows = JSON.parse(readFileSync(new URL('../public/demo.json', import.meta.url))).readings;
test('CSV and JSON round trips preserve timestamps and values', () => {
  const expected = validateReadings(rows);
  assert.deepEqual(parseUpload(toCSV(rows), 'traffic.csv').readings, expected);
  assert.deepEqual(parseUpload(JSON.stringify({ readings: rows }), 'traffic.json').readings, expected);
  assert.deepEqual(parseUpload('\uFEFFtimestamp,mbps\r\n' + rows.map(r => '"' + r.timestamp + '",' + r.mbps).join('\r\n'), 'test.csv').readings, expected);
});
test('reject gaps, invalid units, missing timezone and short histories', () => {
  assert.throws(() => validateReadings(rows.slice(1)));
  for (const change of [{ timestamp: rows[1].timestamp }, { mbps: -1 }, { mbps: '1' },
    { mbps: Infinity }, { timestamp: '2023-01-01T00:00:00' }]) {
    const copy = structuredClone(rows); Object.assign(copy[0], change);
    assert.throws(() => validateReadings(copy));
  }
});
test('upload deliberately uses the last 60 readings', () => {
  const loaded = parseUpload(JSON.stringify([{ timestamp: 'ignored', mbps: 1 }, ...rows]), 'test.json');
  assert.equal(loaded.total, 61);
  assert.deepEqual(loaded.readings, validateReadings(rows));
});
test('model requests include seed and explanations only when supported', () => {
  assert.equal(buildRequest(rows, { id: 'gru', seeds: [41], supports_explanation: false }, 15, 41, true).explain, false);
  assert.equal(buildRequest(rows, { id: 'xgboost', seeds: [], supports_explanation: true }, 15, 41, true).seed, null);
});

test('render frozen accuracy and SHAP rankings for every horizon', async () => {
  const { createServer } = await import('vite');
  const { createElement } = await import('react');
  const { renderToStaticMarkup } = await import('react-dom/server');
  const snapshot = JSON.parse(readFileSync(new URL('../public/benchmarks.json', import.meta.url)));
  const vite = await createServer({ server: { middlewareMode: true, hmr: false, watch: null }, appType: 'custom' });
  try {
    const { default: Benchmarks } = await vite.ssrLoadModule('/src/Benchmarks.jsx');
    assert.equal(snapshot.period, 'test');
    assert.deepEqual(snapshot.horizons.map(h=>h.horizon_minutes), [5,15,60]);
    for (const group of snapshot.horizons) {
      const initial = group.horizon_minutes;
      const html = renderToStaticMarkup(createElement(Benchmarks, { snapshot, initial, canRun:true }));
      assert.ok(html.includes(group.models[0].mae.toFixed(2)));
      assert.ok(html.includes(group.shap.all[0].mean_abs_mbps.toFixed(2)));
      assert.ok(html.includes('Use XGBoost · '+initial+' min'));
      assert.ok(html.includes('14,578 targets'));
      assert.equal(group.models.length, 10);
      for (const rows of Object.values(group.shap)) assert.equal(rows.length,60);
    }
  } finally { await vite.close(); }
});
