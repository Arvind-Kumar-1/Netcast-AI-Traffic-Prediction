import Benchmarks from './Benchmarks';
import { useEffect, useRef, useState } from 'react';
import { Activity, ArrowDownToLine, ArrowRight, ArrowUpRight, BarChart3, ChevronLeft, ChevronRight, Clock3, Database, FileUp, FlaskConical, History, Info, Layers3, LoaderCircle, Play, Radio, RefreshCw, Sparkles, X } from 'lucide-react';
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, buildRequest, download, names, parseUpload, toCSV, validateReadings } from './data';

const fmt = (v, digits = 2) => Number(v).toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
const time = (v) => new Date(v).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: 'UTC' });
const date = (v) => new Date(v).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' });
const navs = [{ id: 'forecast', name: 'Forecast workspace', icon: Activity }, { id: 'models', name: 'Model comparison', icon: Layers3 }, { id: 'history', name: 'Prediction history', icon: History }];
function initialView() { return navs.some(n => n.id === location.hash.slice(1)) ? location.hash.slice(1) : 'forecast'; }

function SignalChart({ readings, result }) {
  const points = readings.map(r => ({ timestamp: Date.parse(r.timestamp), observed: r.mbps / 1000 }));
  if (result && points.length) {
    points[points.length - 1].forecast = points.at(-1).observed;
    points.push({ timestamp: Date.parse(result.target_time), forecast: result.forecast_mbps / 1000 });
  }
  const origin = readings.at(-1)?.timestamp;
  return <div className="chart-wrap" role="img" aria-label={result ? 'Historical traffic and a single future forecast, in Gbps' : 'Sixty historical traffic readings in Gbps'}>
    {points.length ? <ResponsiveContainer width="100%" height="100%" minWidth={0} initialDimension={{width:600,height:230}}><ComposedChart data={points} margin={{ top: 20, right: 24, left: -20, bottom: 5 }}>
      <defs><linearGradient id="traffic-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#6657d9" stopOpacity={0.17}/><stop offset="100%" stopColor="#6657d9" stopOpacity={0}/></linearGradient></defs>
      <CartesianGrid vertical={false} stroke="#edf0f5"/>
      <XAxis dataKey="timestamp" type="number" domain={['dataMin', 'dataMax']} tickFormatter={time} tick={{ fontSize: 11, fill: '#59657b' }} axisLine={false} tickLine={false} tickCount={6} minTickGap={35}/>
      <YAxis tick={{ fontSize: 11, fill: '#59657b' }} axisLine={false} tickLine={false} domain={['auto', 'auto']} tickFormatter={v => fmt(v, 1)}/>
      <Tooltip labelFormatter={v => time(v) + ' UTC'} formatter={(v, name) => [fmt(v, 3) + ' Gbps', name === 'observed' ? 'Observed' : 'Forecast guide']} contentStyle={{ border: '1px solid #e9ebf1', borderRadius: 12, fontSize: 12 }}/>
      <Area dataKey="observed" type="linear" stroke="#7361db" strokeWidth={2.5} fill="url(#traffic-fill)" isAnimationActive={false}/>
      {result && <ReferenceLine x={Date.parse(origin)} stroke="#c6ccda" strokeDasharray="4 4"/>}
      <Line dataKey="forecast" stroke="#168775" strokeWidth={2.5} strokeDasharray="5 4" connectNulls={false} isAnimationActive={false} dot={({ cx, cy, payload }) => payload.timestamp === Date.parse(result?.target_time) ? <circle key="future" cx={cx} cy={cy} r={5} fill="#168775" stroke="white" strokeWidth={3}/> : <g key={payload.timestamp}/>}/>
    </ComposedChart></ResponsiveContainer> : <div className="empty"><Activity/><p>Load traffic readings to see the chart.</p></div>}
  </div>;
}
function Explanation({ data, horizon, compact = false }) {
  const [expanded, setExpanded] = useState(false);
  if (!data) return <div className="explain-empty"><div className="icon-box"><Sparkles size={20}/></div><div><h3>A forecast you can inspect</h3><p>Run XGBoost with explanations enabled to see which historical readings influence its predicted change.</p></div></div>;
  const terms = Object.entries(data.contributions_mbps).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, expanded ? 60 : compact ? 4 : 6);
  const max = Math.max(...terms.map(([, v]) => Math.abs(v)), 1);
  return <div className="explanation">
    <div className="contribution-formula"><span>Latest reading <b>{fmt(data.persistence_mbps)} Mbps</b></span><span>Tree bias <b>{fmt(data.tree_bias_mbps)} Mbps</b></span><span>Predicted change <b>{data.predicted_change_mbps >= 0 ? '+' : ''}{fmt(data.predicted_change_mbps)} Mbps</b></span></div>
    {terms.map(([key, value]) => <div className="contribution" key={key}><span>{Number(key.slice(4)) === horizon ? 'Latest reading' : (Number(key.slice(4)) - horizon) + ' min earlier'}</span><div className="bar-track"><div className={value >= 0 ? 'bar positive' : 'bar negative'} style={{ width: Math.max(1, Math.abs(value) / max * 100) + '%' }}/></div><b className={value >= 0 ? 'positive-text' : 'negative-text'}>{value > 0 ? '+' : ''}{fmt(value, 1)}</b></div>)}
    <button className="table-button" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>{expanded ? 'Show strongest contributions' : 'Show all 60 contributions'}</button>
    <p className="footnote">Signed contributions in Mbps, measured from the forecast origin. Reconstruction error {fmt(data.reconstruction_error_mbps, 5)} Mbps. All 60 contributions plus the bias explain the change from the latest reading. Correlated lags limit causal interpretation.</p>
  </div>;
}

export default function App() {
  const [view, setView] = useState(initialView);
  const [catalog, setCatalog] = useState([]);
  const [connected, setConnected] = useState(null);
  const [readings, setReadings] = useState([]);
  const [source, setSource] = useState({ name: '', note: '' });
  const [benchmarks, setBenchmarks] = useState(null);
  const [modelId, setModelId] = useState('xgboost');
  const [horizon, setHorizon] = useState(15);
  const [seed, setSeed] = useState(41);
  const [explain, setExplain] = useState(true);
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState([]);
  const [history, setHistory] = useState({ items: [], total: 0 });
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const file = useRef(null);
  const dialog = useRef(null);
  const current = catalog.find(m => m.id === modelId);
  const latest = readings.at(-1);
  async function refreshHistory(page = offset) {
    const data = await api('/v1/predictions?limit=10&offset=' + page);
    setHistory(data);
  }
  async function connect() {
    try {
      const [health, models] = await Promise.all([api('/health'), api('/v1/models')]);
      setConnected(health.status === 'ok'); setCatalog(models.models);
      await refreshHistory();
    } catch (e) { setConnected(false); setError(e.message); }
  }
  async function loadSample() {
    try {
      const r = await fetch('/demo.json'); if (!r.ok) throw new Error('Could not load the example.');
      const demo = await r.json(); setReadings(validateReadings(demo.readings));
      setSource({ name: 'CESNET sample', note: 'Historical validation sample. UTC labels are assigned for demonstration; the source timezone is unconfirmed.' });
      setResult(null); setComparison([]); setError('');
    } catch (e) { setError(e.message); }
  }
  useEffect(() => { connect(); loadSample(); }, []);
  useEffect(() => {
    if (connected === null) return;
    let active = true;
    async function loadBenchmarks() {
      try {
        const data = connected ? await api('/v1/benchmarks') : await fetch('/benchmarks.json').then(r => r.json());
        if (active) setBenchmarks(data.period === 'test' && data.horizons ? {...data, offline: !connected} : null);
      } catch { if (active) setBenchmarks(null); }
    }
    loadBenchmarks();
    return () => { active = false; };
  }, [connected, catalog]);
  useEffect(() => {
    const listener = () => setView(initialView()); window.addEventListener('hashchange', listener);
    return () => window.removeEventListener('hashchange', listener);
  }, []);
  useEffect(() => { if (connected) refreshHistory().catch(e => setError(e.message)); }, [offset]);
  useEffect(() => {
    if (!selected) return;
    const previous = document.activeElement;
    const focusable = () => [...dialog.current.querySelectorAll('button:not(:disabled),a[href],input,select')];
    focusable()[0]?.focus();
    const listener = event => {
      if (event.key === 'Escape') setSelected(null);
      if (event.key === 'Tab') {
        const elements = focusable(), first = elements[0], last = elements.at(-1);
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    };
    document.addEventListener('keydown', listener);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => { document.removeEventListener('keydown', listener); document.body.style.overflow = previousOverflow; previous?.focus(); };
  }, [selected]);
  function navigate(id) { location.hash = id; setView(id); }
  function changeModel(id) {
    const model = catalog.find(m => m.id === id);
    setModelId(id); if (!model?.horizons_minutes.includes(horizon)) setHorizon(15);
    setResult(null); setComparison([]);
  }
  async function upload(event) {
    const f = event.target.files?.[0]; if (!f) return;
    try {
      if (f.size > 2 * 1024 * 1024) throw new Error('Choose a CSV or JSON file smaller than 2 MB.');
      const loaded = parseUpload(await f.text(), f.name);
      setReadings(loaded.readings); setSource({ name: f.name, note: 'Using the latest 60 of ' + loaded.total + ' readings. Times are displayed in UTC.' });
      setResult(null); setComparison([]); setError('');
    } catch (e) { setError(e.message); }
    event.target.value = '';
  }
  async function run(compare = false) {
    if (!current || !readings.length) return;
    setError(''); setComparison([]);
    const models = compare ? catalog.filter(m => m.available && m.horizons_minutes.includes(horizon)) : [current];
    const answers = [];
    try {
      for (const [i, model] of models.entries()) {
        setBusy(compare ? 'Comparing ' + (i + 1) + ' of ' + models.length : 'Generating forecast');
        const body = buildRequest(readings, model, horizon, seed, explain);
        const prediction = await api('/v1/predict', { method: 'POST', body: JSON.stringify(body) });
        answers.push(prediction);
        if (model.id === modelId) setResult(prediction);
        if (compare) setComparison([...answers]);
      }
      setOffset(0); await refreshHistory(0);
    } catch (e) { setError(e.message + (compare && answers.length ? ' Completed ' + answers.length + ' models; partial results are shown.' : '')); }
    finally { setBusy(''); }
  }
  useEffect(() => { window.scrollTo(0, 0); }, [view]);
  const change = result && latest?.mbps > 0 ? (result.forecast_mbps - latest.mbps) / latest.mbps * 100 : null;
  const titles = { forecast: ['Forecast workspace', 'Network overview', 'Understand traffic today. Anticipate demand next.'], models: ['Research benchmarks', 'Model comparison', 'Held-out forecast accuracy, CPU cost and feature importance.'], history: ['Saved activity', 'Prediction history', 'A record of the forecasts generated by your local API.'] };
  return <div className="shell">
    <aside className="sidebar"><a className="brand" href="#forecast" aria-label="Netcast forecast workspace"><div className="brand-mark"><Activity size={23}/></div><span>netcast<span className="brand-dot">.</span></span></a>
      <div className="workspace"><div className="workspace-icon"><Radio size={16}/></div><div><b>Traffic intelligence</b><span>Research workspace</span></div><span className="workspace-dot"/></div>
      <div className="nav-label">WORKSPACE</div><nav>{navs.map(n => <a href={'#' + n.id} aria-label={n.name} className={view === n.id ? 'nav-item active' : 'nav-item'} key={n.id} aria-current={view === n.id ? 'page' : undefined}><n.icon size={18}/><span>{n.name}</span>{view === n.id && <span className="nav-dot"/>}</a>)}</nav>
      <div className="sidebar-note"><FlaskConical size={19}/><h3>Built on real research</h3><p>Accuracy, efficiency, and explanations in one workspace.</p><div className="note-tag">CESNET test complete</div></div>
      <div className="sidebar-bottom"><div className="avatar">MP</div><div><b>Major project</b><span>Local environment</span></div><span className="local-dot"/></div>
    </aside>
    <div className="main-shell"><header className="topbar"><div className="breadcrumb">Workspace <span>/</span><b>{titles[view][0]}</b></div><div className="top-actions"><span className={'connection ' + (connected ? 'online' : connected === false ? 'offline' : '')}><i/>{connected ? 'API connected' : connected === false ? 'API offline' : 'Connecting'}</span><a className="text-link" href={new URL('/docs', import.meta.env.VITE_API_BASE || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : location.origin)).href} target="_blank" rel="noreferrer">API docs <ArrowUpRight size={13}/></a></div></header>
      <main><div className="page-heading"><div><div className="eyebrow"><span/>NETWORK TRAFFIC INTELLIGENCE</div><h1>{titles[view][1]}</h1><p>{titles[view][2]}</p></div><div className="heading-actions"><button className="button secondary icon-only" title="Refresh API and history" aria-label="Refresh API and history" onClick={() => { setError(''); connect(); }} disabled={!!busy}><RefreshCw size={16}/></button>{view === 'forecast' && <><button className="button secondary" onClick={loadSample} disabled={!!busy}><Database size={15}/>Load sample</button><button className="button dark" onClick={() => file.current.click()} disabled={!!busy}><FileUp size={16}/>Upload traffic</button></>}</div></div>
        <input type="file" className="file-input" accept=".csv,.json" onChange={upload} ref={file} aria-label="Upload traffic CSV or JSON"/>
        {error && <div className="error-banner" role="alert"><Info size={17}/><span>{error}</span><button aria-label="Dismiss error" onClick={() => setError('')}><X size={16}/></button></div>}
        {connected === false && <div className="connection-help"><p>Start the prediction server to run forecasts.</p><code>python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000</code><button onClick={connect}>Try connection again <ArrowRight size={13}/></button></div>}
        {view === 'forecast' && <>
          <div className="metrics-grid">
            <Metric title="Latest observation" value={latest ? fmt(latest.mbps / 1000) : '—'} unit="Gbps" icon={Activity} detail={latest ? time(latest.timestamp) + ' UTC · most recent reading' : 'Load traffic to begin'}/>
            <Metric title="Predicted traffic" value={result ? fmt(result.forecast_mbps / 1000) : '—'} unit="Gbps" icon={Sparkles} accent detail={result ? time(result.target_time) + ' UTC · ' + result.horizon_minutes + ' min ahead' : 'Generate your first forecast'}/>
            <Metric title="Projected change" value={change === null ? '—' : (change > 0 ? '+' : '') + fmt(change, 1)} unit="%" icon={ArrowUpRight} detail="Compared with the latest observation"/>
            <Metric title="Prediction time" value={result ? fmt(result.inference_ms, 1) : '—'} unit="ms" icon={Clock3} detail="Includes SHAP when enabled and any model load"/>
          </div>
          {result?.warnings?.filter(w => !w.startsWith("Research prototype")).map(w => <div className="error-banner" role="status" key={w}><Info size={16}/>{w}</div>)}<div className="forecast-grid"><section className="panel traffic-panel"><div className="panel-heading"><div><h2>Traffic forecast <span className="tag">{source.name || 'No data'}</span></h2><p>{readings.length} observations · one-minute intervals · Gbps</p></div><div className="legend"><span><i className="purple"/>Observed</span><span><i className="green"/>Forecast</span></div></div>
            <SignalChart readings={readings} result={result}/>
            <div className="chart-footer"><span><Clock3 size={13}/>{latest ? date(latest.timestamp) + ' · UTC' : 'Awaiting readings'}</span><span>{result ? 'Dashed line connects origin to one forecast target' : 'Forecast appears after you run a model'}</span></div>
          </section>
          <section className="panel controls"><div className="panel-heading"><div><h2>Configure forecast</h2><p>Select a model and look ahead.</p></div><div className="icon-box small"><Layers3 size={17}/></div></div>
            <label htmlFor="model">Forecasting model</label><select id="model" value={modelId} onChange={e => changeModel(e.target.value)} disabled={!!busy || !catalog.length}>{!catalog.length && <option value="xgboost">Waiting for API</option>}{catalog.map(m => <option value={m.id} key={m.id} disabled={!m.available}>{names[m.id]}{!m.available ? ' · unavailable' : ''}</option>)}</select>
            {current && <p className="release-note">{current.validation_status}</p>}
            <label>Prediction horizon</label><div className="segmented">{[5, 15, 60].map(h => <button key={h} className={horizon === h ? 'selected' : ''} onClick={() => { setHorizon(h); setResult(null); setComparison([]); }} disabled={!!busy || !current?.horizons_minutes.includes(h)}>{h} min</button>)}</div>
            {!!current?.seeds.length && <><label htmlFor="seed">Model seed</label><select id="seed" value={seed} onChange={e => { setSeed(Number(e.target.value)); setResult(null); }} disabled={!!busy}>{current.seeds.map(s => <option key={s} value={s}>Seed {s}</option>)}</select><p className="control-note">One saved model fit per forecast.</p></>}
            <label className={'toggle-row ' + (!current?.supports_explanation ? 'muted' : '')}><span><Sparkles size={15}/>Include explanation</span><input type="checkbox" checked={explain && !!current?.supports_explanation} onChange={e => { setExplain(e.target.checked); setResult(null); }} disabled={!!busy || !current?.supports_explanation}/></label>
            <button className="button primary run-button" onClick={() => run()} disabled={!!busy || !connected || !current?.available || !readings.length}>{busy ? <LoaderCircle className="spin" size={17}/> : <Play size={15} fill="currentColor"/>}{busy || 'Generate forecast'}{!busy && <ArrowRight size={15}/>}</button>
            <button className="compare-button" disabled={!!busy || !connected || !readings.length || catalog.filter(m => m.available && m.horizons_minutes.includes(horizon)).length < 2} onClick={() => run(true)}><BarChart3 size={14}/>Compare available models</button>
          </section></div>
          <div className="insight-grid"><section className="panel"><div className="panel-heading"><div><h2><Sparkles size={17}/>Forecast explanation</h2><p>{result?.explanation ? 'Which readings influenced the predicted change?' : 'Inspect XGBoost with SHAP contributions.'}</p></div><span className="tag subtle">TreeSHAP</span></div><Explanation key={result?.id} horizon={result?.horizon_minutes} data={result?.explanation}/></section>
          <section className="panel source-panel"><div className="panel-heading"><div><h2>Input window</h2><p>The observations behind your forecast.</p></div><Database size={18}/></div><dl><div><dt>Source</dt><dd title={source.name}>{source.name || '—'}</dd></div><div><dt>Readings</dt><dd>{readings.length} / 60</dd></div><div><dt>Period</dt><dd>{readings.length ? time(readings[0].timestamp) + '–' + time(latest.timestamp) + ' UTC' : '—'}</dd></div><div><dt>Input unit</dt><dd>Mbps</dd></div></dl><p className="source-note"><Info size={14}/><span>{source.note || 'Upload a CSV with timestamp and mbps columns, or a JSON readings array.'}</span></p><button className="download-link" disabled={!readings.length} onClick={() => download(toCSV(readings), 'traffic-window.csv', 'text/csv')}><ArrowDownToLine size={14}/>Download input CSV</button></section></div>
          {comparison.length > 0 && <section className="panel comparison-results"><div className="panel-heading"><div><h2>Same input. Different models.</h2><p>Forecast values from individual saved fits. Actual future traffic is unknown.</p></div></div><div className="table-scroll"><table><thead><tr><th>Model</th><th>Forecast</th><th>Seed</th><th>Request time</th></tr></thead><tbody>{comparison.map(r => <tr key={r.id}><td>{names[r.model]}</td><td>{fmt(r.forecast_mbps)} Mbps</td><td>{r.seed ?? '—'}</td><td>{fmt(r.inference_ms, 1)} ms</td></tr>)}</tbody></table></div></section>}
          <div className="research-footnote"><FlaskConical size={15}/><span>Research prototype · CESNET scores apply to the test period only. Forecasts have no calibrated uncertainty interval.</span>{result && <button onClick={() => download(JSON.stringify(result, null, 2), 'prediction-' + result.id + '.json')}><ArrowDownToLine size={13}/>Export prediction</button>}</div>
        </>}
        {view === 'models' && <Benchmarks snapshot={benchmarks} initial={horizon}
          canRun={connected && !busy && catalog.some(m => m.id === 'xgboost' && m.available && m.artifact_version === benchmarks?.artifact_version)}
          onUse={h => { changeModel('xgboost'); setHorizon(h); setExplain(true); navigate('forecast'); }}/>}
        {view === 'history' && <section className="panel history-panel"><div className="panel-heading"><div><h2>Saved forecasts <span className="tag">{history.total}</span></h2><p>Saved locally. Choose Inspect to view a prediction.</p></div><button className="button secondary" onClick={() => refreshHistory().catch(e => setError(e.message))}><RefreshCw size={14}/>Refresh</button></div>{history.items.length ? <div className="table-scroll"><table><thead><tr><th>Created · UTC</th><th>Model</th><th>Target · UTC</th><th>Forecast</th><th>Horizon</th><th/></tr></thead><tbody>{history.items.map(r => <tr key={r.id}><td>{date(r.created_at)}<span className="cell-secondary">{time(r.created_at)}</span></td><td>{r.model === 'xgboost' ? 'XGBoost' : names[r.model]}<span className="cell-secondary">{r.seed ? 'Seed ' + r.seed : r.artifact_version}</span></td><td>{date(r.target_time)}<span className="cell-secondary">{time(r.target_time)}</span></td><td><b>{fmt(r.forecast_mbps / 1000)} Gbps</b></td><td>{r.horizon_minutes} min ahead</td><td><button className="table-button" onClick={() => setSelected(r)}>Inspect <ArrowUpRight size={13}/></button></td></tr>)}</tbody></table></div> : <div className="empty"><History size={26}/><h3>No forecasts yet</h3><p>Generate a forecast to start your history.</p></div>}<div className="pagination"><span>{history.total ? offset + 1 : 0}–{Math.min(offset + 10, history.total)} of {history.total}</span><div><button className="button secondary" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 10))}><ChevronLeft size={14}/>Previous</button><button className="button secondary" disabled={offset + 10 >= history.total} onClick={() => setOffset(offset + 10)}>Next<ChevronRight size={14}/></button></div></div></section>}
        <footer><span>NETCAST <i/> AI-based network traffic prediction</span><span>Python + React · Local research environment</span></footer>
      </main>
    </div>
    {selected && <div className="modal-backdrop" onClick={() => setSelected(null)}><section ref={dialog} className="modal" role="dialog" aria-modal="true" aria-label="Saved prediction details" onClick={e => e.stopPropagation()}><div className="panel-heading"><div><h2>{selected.model === "xgboost" ? "XGBoost" : names[selected.model]}</h2><p>{selected.artifact_version}</p></div><button className="button secondary icon-only" aria-label="Close prediction details" onClick={() => setSelected(null)}><X size={18}/></button></div><div className="modal-prediction">{fmt(selected.forecast_mbps / 1000)} <span>Gbps</span><p>Target {date(selected.target_time)} at {time(selected.target_time)} UTC</p></div>{selected.explanation ? <Explanation horizon={selected.horizon_minutes} data={selected.explanation} compact/> : <p className="table-note">No SHAP explanation was stored for this prediction.</p>}<p className="table-note">Original input readings are not stored in prediction history.</p><button className="button primary" onClick={() => download(JSON.stringify(selected, null, 2), 'prediction-' + selected.id + '.json')}><ArrowDownToLine size={15}/>Download response</button></section></div>}
  </div>;
}
function Metric({ title, value, unit, icon: Icon, detail, accent }) {
  return <section className={'metric ' + (accent ? 'metric-accent' : '')}><div className="metric-top"><span>{title}</span><Icon size={17}/></div><div className="metric-value">{value}<span>{unit}</span></div><p>{detail}</p></section>;
}
