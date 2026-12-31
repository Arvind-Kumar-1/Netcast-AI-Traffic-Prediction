export const names = {
  xgboost: 'XGBoost · frozen', xgboost_baseline: 'XGBoost · baseline', arima: 'ARIMA',
  lstm: 'LSTM', gru: 'GRU', haar_lstm: 'Haar-LSTM', haar_gru: 'Haar-GRU',
  vmd_lstm: 'Revised VMD-LSTM', vmd_gru: 'Revised VMD-GRU',
};
export function validateReadings(rows) {
  if (!Array.isArray(rows) || rows.length < 60) throw new Error('Provide at least 60 timestamped readings.');
  const selected = rows.slice(-60).map((r) => {
    if (typeof r.timestamp !== 'string' || !/(Z|[+-]\d{2}:\d{2})$/i.test(r.timestamp))
      throw new Error('Each timestamp needs a timezone, such as +00:00.');
    const time = Date.parse(r.timestamp);
    if (!Number.isFinite(time) || time % 60000 !== 0) throw new Error('Timestamps must fall on whole minutes.');
    if (typeof r.mbps !== 'number' || !Number.isFinite(r.mbps) || r.mbps < 0 || r.mbps > 1e9)
      throw new Error('Throughput must be a number between 0 and 1,000,000,000 Mbps.');
    return { timestamp: new Date(time).toISOString(), mbps: r.mbps };
  });
  if (selected.some((r, i) => i > 0 && Date.parse(r.timestamp) - Date.parse(selected[i - 1].timestamp) !== 60000))
    throw new Error('The latest 60 readings must be ordered, with exactly one minute between them.');
  return selected;
}
function csv(text) {
  const rows = []; let row = [], value = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"') {
      if (quoted && text[i + 1] === '"') { value += '"'; i++; } else quoted = !quoted;
    } else if (c === ',' && !quoted) { row.push(value.trim()); value = ''; }
    else if ((c === '\n' || c === '\r') && !quoted) {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(value.trim()); if (row.some(Boolean)) rows.push(row); row = []; value = '';
    } else value += c;
  }
  if (quoted) throw new Error('CSV contains an unclosed quoted field.');
  row.push(value.trim()); if (row.some(Boolean)) rows.push(row);
  const headers = rows.shift()?.map(h => h.toLowerCase());
  const time = headers?.indexOf('timestamp'), rate = headers?.indexOf('mbps');
  if (time == null || time < 0 || rate < 0) throw new Error('CSV needs timestamp and mbps columns.');
  return rows.map(r => ({ timestamp: r[time], mbps: r[rate]?.length ? Number(r[rate]) : NaN }));
}
export function parseUpload(text, filename) {
  const clean = text.replace(/^\uFEFF/, '');
  let rows;
  if (filename.toLowerCase().endsWith('.json')) {
    const data = JSON.parse(clean); rows = Array.isArray(data) ? data : data.readings;
  } else rows = csv(clean);
  return { readings: validateReadings(rows), total: rows.length };
}
export function buildRequest(readings, model, horizon, seed, explain) {
  return { readings: validateReadings(readings), model: model.id, horizon_minutes: Number(horizon),
    seed: model.seeds.length ? Number(seed) : null, explain: model.supports_explanation && explain };
}
export function toCSV(readings) {
  return 'timestamp,mbps\n' + readings.map(r => r.timestamp + ',' + r.mbps).join('\n');
}
export function download(text, filename, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a'); a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export async function api(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 60000);
  try {
    const response = await fetch((import.meta.env.VITE_API_BASE || '') + path, {
      ...options, signal: controller.signal, headers: { 'Content-Type': 'application/json', ...options.headers },
    });
    const raw = await response.text();
    let data; try { data = JSON.parse(raw); } catch { throw new Error('The API is unavailable. Check that the prediction server is running.'); }
    if (!response.ok) throw new Error(Array.isArray(data.detail) ? data.detail.map(e => e.msg).join(' · ') : data.detail || 'Request failed.');
    return data;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('Request timed out. Check prediction history before retrying.');
    throw error;
  } finally { clearTimeout(timeout); }
}
