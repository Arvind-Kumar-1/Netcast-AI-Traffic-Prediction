import { useState } from 'react';
import { ArrowRight, ArrowDownToLine } from 'lucide-react';
import { download } from './data';

const num = (v, digits = 2) => v == null ? '—' : v.toLocaleString('en-US', {minimumFractionDigits:digits, maximumFractionDigits:digits});

export default function Benchmarks({ snapshot, initial, canRun, onUse }) {
  const [horizon, setHorizon] = useState(initial);
  const [level, setLevel] = useState('all');
  const [cost, setCost] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const group = snapshot?.horizons.find(g => g.horizon_minutes === horizon);
  if (!group) return <section className="panel empty">Final benchmark data unavailable. Refresh the API connection.</section>;
  const ranks = group.shap[level];
  return <div className="benchmarks">
    <section className="panel">
      <div className="panel-heading">
        <div><h2>CESNET-AGG23 <span className="tag">Final test</span></h2>
          <p>{num(snapshot.targets,0)} targets · {snapshot.test_start.slice(0,10)} to {snapshot.test_end.slice(0,10)} · {snapshot.offline ? 'Saved snapshot' : 'Recorded results'}</p></div>
        <div className="segmented" aria-label="Benchmark horizon">{snapshot.horizons.map(({horizon_minutes:h}) =>
          <button key={h} aria-pressed={h===horizon} className={h===horizon?'selected':''} onClick={()=>setHorizon(h)}>{h} min</button>)}</div>
      </div>
      <div className="bench-tools">
        <div className="segmented">{['Accuracy','CPU & memory'].map((label,i)=>
          <button key={label} aria-pressed={cost===!!i} className={cost===!!i?'selected':''} onClick={()=>setCost(!!i)}>{label}</button>)}</div>
        <button className="table-button" disabled={!canRun} onClick={()=>onUse(horizon)}>Use XGBoost · {horizon} min <ArrowRight size={14}/></button>
      </div>
      <p className="scroll-cue">Scroll sideways for more metrics →</p>
      <div className="table-scroll" tabIndex={0} role="region" aria-label="Benchmark metrics"><table>
        <thead><tr><th>MAE rank / model</th>{(cost ? ['Median · ms','p95 · ms','Batch · s','Peak RSS · MiB','File · KiB'] : ['MAE · Mbps','RMSE · Mbps','sMAPE','Median · ms','Evaluation']).map(t=><th key={t}>{t}</th>)}</tr></thead>
        <tbody>{group.models.map((m,i)=><tr key={m.id}>
          <td><span className={'rank '+(!i?'best':'')}>{i+1}</span><b>{m.name}</b>{!i && <span className="best-label">Best MAE</span>}</td>
          {cost ? <><td>{num(m.p50_ms,4)}</td><td>{num(m.p95_ms,4)}</td><td>{num(m.batch_s,4)}</td><td>{num(m.batch_peak_mib,1)}</td><td>{m.file_bytes ? num(m.file_bytes/1024,1) : '—'}</td></>
            : <><td>{num(m.mae)}</td><td>{num(m.rmse)}</td><td>{num(m.smape_pct)}%</td><td>{num(m.p50_ms,4)}</td><td>{m.runs===5?'5-seed mean':m.p50_ms==null?'Lookup':'Single fit'}</td></>}
        </tr>)}</tbody>
      </table></div>
      <p className="table-note">{cost ? 'Warm CPU timings include preprocessing. API, SHAP and disk access are excluded. Batch peak RSS includes the Python process. Neural batch times sum preparation and inference. Dashes indicate unprofiled lookups.' :
        'Lower errors are better. These scores apply to the CESNET test period. The forecast workspace serves frozen XGBoost and separate legacy comparison models.'}</p>
    </section>
    <section className="panel">
      <div className="panel-heading"><div><h2>XGBoost · global TreeSHAP</h2>
        <p>Mean absolute contribution to the predicted change · {num(ranks[0].n,0)} forecasts · Mbps</p></div>
        <select aria-label="Traffic level" value={level} onChange={e=>setLevel(e.target.value)}>
          <option value="all">All traffic</option><option value="low">Low traffic</option>
          <option value="middle">Middle traffic</option><option value="high">High traffic</option>
        </select>
      </div>
      <div className="global-ranks">{ranks.slice(0,expanded?60:6).map(r=>
        <div className="contribution" key={r.feature} title={r.feature}>
          <span>{r.age ? r.age+' min earlier':'Latest reading'}</span>
          <div className="bar-track"><div className="bar" style={{background:'#7161cd',width:(100*r.mean_abs_mbps/ranks[0].mean_abs_mbps)+'%'}}/></div><b>{num(r.mean_abs_mbps)}</b>
        </div>)}
        <button className="table-button" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>{expanded?'Show top six':'Show all 60 readings'}</button>
      </div>
      <p className="table-note">Age is measured from the forecast origin. Training quartiles of the latest reading define traffic levels. These rankings describe the model across test windows. Generate a forecast to inspect its signed contributions.</p>
    </section>
    <div className="bench-tools"><span>{snapshot.artifact_version}</span>
      <button className="table-button" onClick={()=>download(JSON.stringify(group,null,2),'cesnet-'+horizon+'min.json')}><ArrowDownToLine size={14}/>Export {horizon} min results</button></div>
  </div>;
}
