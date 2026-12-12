import { useState } from 'react'
import { Citation } from './Knowledge'
import evidence from '../../backend/evidence.json'
import benchmark from '../../backend/benchmark.json'
import importance from '../../backend/global_importance.json'

const labels = {
  age_midpoint: 'Age band midpoint', time_in_hospital: 'Length of stay (days)',
  number_inpatient: 'Prior inpatient visits', num_medications: 'Medication count',
  number_emergency: 'Prior emergency visits', number_outpatient: 'Prior outpatient visits',
  discharge_disposition_id: 'Discharge destination', admission_source_id: 'Admission source',
  admission_type_id: 'Admission type', diag_1_group: 'Primary diagnosis group',
  diag_2_group: 'Secondary diagnosis group', diag_3_group: 'Third diagnosis group',
  num_procedures: 'Procedures', num_lab_procedures: 'Lab procedures', number_diagnoses: 'Diagnosis count',
  diabetesMed: 'Diabetes medication prescribed', change: 'Diabetes medication changed',
  max_glu_serum: 'Maximum serum glucose', A1Cresult: 'A1C result',
}
const label = key => labels[key] || key.replaceAll('_', ' ')
const percent = v => `${(v * 100).toFixed(1)}%`
const sections = {
  'Encounter overview': ['age_midpoint','time_in_hospital','number_inpatient','num_medications'],
  'Admission & demographics': ['admission_type_id','admission_source_id','discharge_disposition_id',
    'medical_specialty','payer_code','race','gender'],
  'Visits, tests & diagnoses': ['number_emergency','number_outpatient','num_lab_procedures','num_procedures',
    'number_diagnoses','diag_1_group','diag_2_group','diag_3_group','A1Cresult','max_glu_serum'],
}
const groupedKeys = new Set(Object.values(sections).flat())

async function submit(endpoint, features) {
  const response = await fetch(`/api/${endpoint}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features }), signal: AbortSignal.timeout(60000),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(typeof body.detail === 'string' ? body.detail : 'The research API could not complete the request.')
  }
  return response.json()
}

function Factors({ factors, unsigned = false }) {
  const max = Math.max(...factors.map(f => Math.abs(f.contribution)), .000001)
  return <><p className="chart-key">{unsigned ? 'Mean absolute contribution · longer bars indicate larger average shifts' : '← Lowers estimate　 |　 Raises estimate →'}</p>{factors.map(({feature, contribution}) => <div className="factor" key={feature}>
    <b>{label(feature)}</b><div className={unsigned?'magnitude':'diverging'}><i style={{width: `${(unsigned?100:50)*Math.abs(contribution)/max}%`,
      [contribution < 0 ? 'right' : 'left']: unsigned?'0%':'50%',
      background: contribution < 0 ? '#6777ae' : '#078980'}} /></div>
    <strong>{!unsigned && contribution > 0 ? '+' : ''}{(100*contribution).toFixed(2)} pp</strong>
  </div>)}</>
}

export function ResearchEvidence() {
  const [mode,setMode]=useState(1),[round,setRound]=useState(5)
  const experiment=benchmark[mode]
  const step=experiment.history[round-1]
  return <><section className="card"><div className="eyebrow">Matched experiment · validation set</div>
    <h2>Centralized vs federated training</h2><p>One 32-unit hidden layer, identical initialization, five passes over the same encounters. In the age-skewed run, patient groups are assigned to sites by mean age. This single-seed benchmark is separate from the deployed DNN.</p>
    <table><thead><tr><th>Training protocol</th><th>PR-AUC</th><th>ROC-AUC</th></tr></thead><tbody>{benchmark.map(row => <tr key={row.method}><td>{row.method}</td><td>{row.pr_auc.toFixed(3)}</td><td>{row.roc_auc.toFixed(3)}</td></tr>)}</tbody></table>
    <h3>Inspect a training round</h3><div className="round-controls"><label>Protocol <select value={mode} onChange={e=>setMode(Number(e.target.value))}>{benchmark.map((m,i)=><option key={m.method} value={i}>{m.method}</option>)}</select></label>
    <label>Round / epoch <select value={round} onChange={e=>setRound(Number(e.target.value))}>{experiment.history.map(s=><option key={s.round}>{s.round}</option>)}</select></label></div>
    <p>{mode===0?'Centralized epoch; no aggregation.':`Aggregated ${experiment.sites.length} updates, weighted by local encounter count.`} Validation PR-AUC: {step.pr_auc.toFixed(3)} · ROC-AUC: {step.roc_auc.toFixed(3)}.</p>
    <div className="table-scroll"><table><thead><tr><th>Site</th><th>Patients</th><th>Encounters</th><th>Positive rate</th><th>Data share</th><th>Local loss</th></tr></thead><tbody>{experiment.sites.map((s,i)=><tr key={i}><td>{mode===0?'Pooled':i+1}</td><td>{s.patients.toLocaleString()}</td><td>{s.encounters.toLocaleString()}</td><td>{percent(s.positive_rate)}</td><td>{percent(s.weight)}</td><td>{step.local_losses[i].toFixed(3)}</td></tr>)}</tbody></table></div>
    </section><section className="card"><div className="eyebrow">Deployment evidence · held-out test set</div>
    <h2>Probability calibration</h2><p>A logistic calibrator fitted on validation logits lowered the test Brier score from <b>{evidence.raw_brier.toFixed(3)}</b> to <b>{evidence.calibrated_brier.toFixed(3)}</b> (lower is better). Test PR-AUC: {evidence.pr_auc.toFixed(3)}; prevalence: {percent(evidence.prevalence)}.</p>
    <details><summary>Inspect observed vs estimated risk in 15,000 encounters</summary>
    <table><thead><tr><th>Risk decile</th><th>Mean estimate</th><th>Observed</th></tr></thead><tbody>{evidence.reliability.map((bin,i)=><tr key={i}><td>{i+1}</td><td>{percent(bin.mean_prediction)}</td><td>{percent(bin.observed)}</td></tr>)}</tbody></table></details>
    </section><section className="card"><div className="eyebrow">Uncertainty & subgroup audit</div>
    <h2>How stable are the estimates?</h2><p>95% patient-bootstrap intervals (300 resamples): PR-AUC {evidence.pr_auc_ci.map(n=>n.toFixed(3)).join('–')}; ROC-AUC {evidence.roc_auc_ci.map(n=>n.toFixed(3)).join('–')}. These quantify uncertainty in cohort metrics, not an individual's prediction.</p>
    <table><thead><tr><th>Age</th><th>Encounters</th><th>Estimate</th><th>Observed</th></tr></thead><tbody>{evidence.age_groups.map(g=><tr key={g.group}><td>{g.group}</td><td>{g.n.toLocaleString()}</td><td>{percent(g.mean_prediction)}</td><td>{percent(g.observed)}</td></tr>)}</tbody></table>
    <p>Average agreement within these groups does not establish fairness or performance at a new site.</p></section></>
}

export function PatientWorkspace({page, schema, retry}) {
  const [changes, setChanges] = useState({})
  const [result, setResult] = useState(null)
  const [narrative, setNarrative] = useState(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [all, setAll] = useState(false)
  const [allGlobal,setAllGlobal]=useState(false)
  async function run(endpoint) {
    setBusy(endpoint); setError('')
    try {
      const data = await submit(endpoint, changes)
      if (endpoint === 'narrative') setNarrative(data)
      else { setResult(data); setNarrative(null) }
    } catch (e) { setError(`Request failed. ${e.message} Check the API and retry.`) }
    finally { setBusy('') }
  }
  function input([key, spec]) {
    const props = { value: changes[key] ?? spec.default, onChange: e => {
      const value = spec.choices || e.target.value === '' ? e.target.value : Number(e.target.value)
      setChanges({...changes, [key]: value}); setResult(null); setNarrative(null); setError('')
    }}
    return <label key={key}>{label(key)}{spec.choices
      ? <select {...props}>{spec.choices.map(v=><option key={v}>{v}</option>)}</select>
      : <><input {...props} type="number" min={spec.min} max={spec.max} step={key === 'age_midpoint' ? 10 : 1} required /><small>{spec.min}–{spec.max}{key==='age_midpoint'?' · ten-year age bands':''}</small></>}</label>
  }
  const fields = Object.entries(schema || {})
  return <div className="workspace" hidden={!['prediction','explainability'].includes(page)}>
    {page === 'prediction' && <div className="training"><form className="card" onSubmit={e=>{e.preventDefault();run('shap')}}>
      <div className="eyebrow">Synthetic encounter · discharge time</div><h2>Patient information</h2>
      <p>Start with fictional defaults. Prior visits cover the preceding year.</p>
      {schema ? <fieldset disabled={Boolean(busy)}><div className="fields">{sections['Encounter overview'].map(k=>input([k,schema[k]]))}</div>
        {Object.entries(sections).slice(1).map(([title,keys])=><details key={title}><summary>{title} · {keys.length}</summary><div className="fields">{keys.map(k=>input([k,schema[k]]))}</div></details>)}
        <details><summary>Medication status · {fields.filter(([k])=>!groupedKeys.has(k)).length}</summary><div className="fields">{fields.filter(([k])=>!groupedKeys.has(k)).map(input)}</div></details>
        <details><summary>Derived missingness indicators · 8</summary><p>Calculated from Unknown or Not measured; never entered separately.</p>{fields.filter(([,s])=>s.indicator).map(([k,s])=><div className="indicator" key={k}>{label(k)} <b>{['Unknown','Not measured'].includes(changes[k]??s.default)?'Missing':'Present'}</b></div>)}</details>
        <button className="action">{busy === 'shap' ? 'Computing…' : 'Predict & explain'}</button></fieldset>
        : <button type="button" onClick={retry}>Reconnect to research API</button>}
      </form><section className="card" aria-live="polite"><div className="eyebrow">Calibrated FedAvg model</div><h2>30-day readmission</h2>
      {result ? <><strong className="prob">{percent(result.probability)}</strong><b>Calibrated probability</b><p>Estimated frequency after validation-set calibration.</p>
        <hr/><h3>Validation-cohort rank</h3><div className="rank-track" aria-hidden="true"><i style={{left:`${result.validation_percentile}%`}}/></div><div className="chartfoot"><span>Lower</span><span>Middle</span><span>Upper</span></div>
        <p><b>Percentile: {result.validation_percentile.toFixed(1)}</b> · {result.category} third. {result.validation_percentile.toFixed(1)}% of {result.validation_count.toLocaleString()} validation encounters scored at or below this estimate.</p>
        <hr/><p>Raw model score: <b>{result.raw_score.toFixed(3)}</b> on a 0–1 scale, before calibration. Use the calibrated value above for probability.</p><p>Individual confidence interval: not estimated.</p></> : <p>Submit the encounter to calculate its probability and contributing factors.</p>}</section></div>}
    {error && <p className="card" role="alert">{error}</p>}
    {page === 'explainability' && <section className="card"><div className="eyebrow">Global feature importance</div><h2>What moves the model?</h2>
      <p>Mean absolute SHAP contribution across 96 seeded validation encounters, in percentage points (pp).</p>
      <Factors unsigned factors={Object.entries(importance).slice(0,allGlobal?undefined:8).map(([feature, contribution])=>({feature, contribution}))}/>
      <button className="secondary" onClick={()=>setAllGlobal(!allGlobal)}>{allGlobal?'Show top eight':'Explore all global features'}</button></section>}
    {result ? <><section className="card"><div className="eyebrow">Individual explanation</div><h2>Patient-level SHAP</h2>
      <div className="reference"><span>Reference mean <b>{percent(result.baseline)}</b></span><span>Net shift <b>{result.probability>=result.baseline?'+':''}{((result.probability-result.baseline)*100).toFixed(2)} pp</b></span><span>Prediction <b>{percent(result.probability)}</b></span></div>
      <p>Compared with 12 training references. All contributions sum to the net shift; the strongest eight are shown initially. These are model associations, not causes.</p>
      <Factors factors={all ? result.factors : result.factors.slice(0,8)}/>
      <button className="secondary" onClick={()=>setAll(!all)}>{all ? 'Show strongest eight' : 'Show all contributions'}</button></section>
      <section className="card" aria-live="polite"><div className="eyebrow">Local language model</div><h2>AI Explanation</h2>
      {narrative ? <><h3>Patient-specific model findings</h3><p>{narrative.text}</p><small>{narrative.source} · {narrative.model || 'Local model unavailable or output rejected'}</small>
        <h3>Published evidence</h3>{narrative.literature?<><Citation card={narrative.literature}/><p>This study context does not explain causation for the submitted encounter.</p></>:<p>No reviewed evidence directly matched the leading factors.</p>}</> : <p>Summarize the three strongest contributions alongside matching, cited literature. No patient record is sent to an external provider.</p>}
      <button className="secondary" disabled={Boolean(busy)} onClick={()=>run('narrative')}>{busy === 'narrative' ? 'Generating locally…' : 'Generate explanation'}</button></section></>
      : page==='explainability' && <p className="card"><a href="#prediction">Open Patient Prediction</a> to inspect an individual encounter.</p>}
  </div>
}
