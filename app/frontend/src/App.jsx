import { useEffect, useState } from 'react'
import historyCsv from '../../../federated_learning/results/federated_validation_by_round.csv?raw'
import clientCsv from '../../../federated_learning/results/client_partition_summary.csv?raw'
import metrics from '../../../federated_learning/results/federated_early_stopping_test_metrics.json'
import { PatientWorkspace, ResearchEvidence } from './Research'
import { Knowledge } from './Knowledge'
import './App.css'

const rows = csv => csv.trim().split(/\r?\n/).slice(1).map(line => line.split(',').map(Number))
const history = rows(historyCsv)
const clients = rows(clientCsv)
const rounds = history.at(-1)[0]
const pages = [
  ['dashboard', 'Dashboard', 'grid'], ['prediction', 'Patient Prediction', 'pulse'],
  ['explainability', 'Model Explainability', 'bars'], ['federated', 'Federated Learning', 'network'],
  ['knowledge', 'Knowledge Graph & RAG', 'network'], ['security', 'LLM Security & Robustness', 'shield'],
  ['privacy', 'Privacy & Security', 'shield'], ['about', 'About', 'info'],
]
const paths = {
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  pulse: 'M2 12h5l3-8 4 16 3-8h5', bars: 'M4 20V13h3v7z M11 20V8h3v12z M18 20V3h3v17z',
  network: 'M9 3h6v5H9z M3 16h6v5H3z M15 16h6v5h-6z M12 8v4 M6 16v-4h12v4',
  shield: 'M12 2l8 3v6c0 5-4 9-8 11-4-2-8-6-8-11V5z M8 12l3 3 5-6',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M12 11v6 M12 7v1',
  layers: 'M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5',
  target: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0 M12 12h.1',
  repeat: 'M4 10a8 8 0 0 1 14-5l2 2 M20 2v5h-5 M20 14a8 8 0 0 1-14 5l-2-2 M4 22v-5h5',
  hospital: 'M4 21V5h12v16 M16 10h4v11 M2 21h20 M8 9h4 M10 7v4 M8 21v-5h4v5',
  arrow: 'M4 12h15 M14 6l6 6-6 6', menu: 'M3 6h18 M3 12h18 M3 18h18',
}
function Icon({ name, size = 19 }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>
}
function Wave() {
  return <svg className="wave" viewBox="0 0 400 210" preserveAspectRatio="none" aria-hidden="true">
    <defs><pattern id="mesh" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" fill="none" stroke="#7ce6de" opacity=".18"/></pattern></defs>
    <rect width="400" height="210" fill="url(#mesh)"/>
    {[35,85,135,185].map((y,i)=><g key={y} transform={`translate(${i%2*36},${y})`}><path d="M-40 0H25l5-5 5 5h16l5 7 7-35 8 50 7-24 6 2h29q8-14 17 0h50l6-5 5 5h17l5 7 7-35 8 50 7-24 6 2h28q8-14 17 0h100" fill="none" stroke={i===1?'#7df1de':'#57b4ad'} opacity={i===1?1:.48} strokeWidth={i===1?2:1.4}/></g>)}
  </svg>
}
function Stats() {
  const items = [['layers','Model type','Fed-DNN','Deep neural network'],['target','Prediction target','30 days','Post-discharge readmission'],['network','Simulated clients',String(clients.length).padStart(2,'0'),'Patient-grouped partitions'],['repeat','Completed rounds',metrics.last_completed_round,'Best: round '+metrics.best_validation_round],['bars','Test ROC-AUC',metrics.roc_auc.toFixed(3),'Early-stopped checkpoint']]
  return <div className="stats">{items.map(([icon,label,value,note],i)=><div className="stat" key={label}><span className={'iconbox tint'+i}><Icon name={icon}/></span><small>{label}</small><strong>{value}</strong><span>{note}</span></div>)}</div>
}
function Training() {
  const [metric,setMetric]=useState('PR-AUC')
  const pr=metric==='PR-AUC', min=pr?.1:.5, max=pr?.3:.7
  const column=pr?1:2
  const x=r=>44+r/rounds*430, y=v=>134-(v-min)/(max-min)*112
  const points=history.map(r=>`${x(r[0])},${y(r[column])}`).join(' ')
  return <div className="training"><section className="card"><div className="split"><div><div className="eyebrow">Training analytics</div><h2>Performance history</h2></div><select aria-label="Validation metric" value={metric} onChange={e=>setMetric(e.target.value)}><option>PR-AUC</option><option>ROC-AUC</option></select></div><p>Validation performance across federated rounds.</p>
    <small>Archive: 20 rounds. Deployed run: stopped at {metrics.last_completed_round}, serving round {metrics.best_validation_round}.</small><svg className="chart" viewBox="0 0 492 164" role="img" aria-label={`Validation ${metric} from ${history[0][column].toFixed(3)} at round 0 to ${history.at(-1)[column].toFixed(3)} at round ${rounds}`}>
    <defs><linearGradient id="area" x2="0" y2="1"><stop stopColor="#14a39c" stopOpacity=".22"/><stop offset="1" stopColor="#14a39c" stopOpacity=".02"/></linearGradient></defs>
    {[0,1,2,3,4].map(i=>{const v=min+i*(max-min)/4;return <g key={i}><text x="3" y={y(v)+4}>{v.toFixed(2)}</text><path d={`M44 ${y(v)}h430`} stroke="#dfe9ea" strokeDasharray="4 4"/></g>})}
    <polygon points={`44,134 ${points} 474,134`} fill="url(#area)"/><polyline points={points} fill="none" stroke="#098c84" strokeWidth="2.8"/>{history.map(r=><circle key={r[0]} cx={x(r[0])} cy={y(r[column])} r="2.5" fill="#078980"><title>Round {r[0]}: {r[column].toFixed(3)}</title></circle>)}
    {[0,5,10,15,20].map(r=><text key={r} x={x(r)} y="154" textAnchor="middle">{r}</text>)}</svg><div className="chartfoot"><span><i/> Validation {metric}</span><span>Training round</span></div></section>
    <section className="card"><div className="eyebrow">Federated network</div><h2>Client partitions</h2><p>Local training data by simulated site.</p><div className="sites">{clients.map(([id,,count])=><div className="site" key={id}><span className="siteicon"><Icon name="hospital" size={16}/></span><b>Client {String(id+1).padStart(2,'0')}</b><span>{count.toLocaleString('en-US')} encounters</span></div>)}</div></section></div>
}
function currentPage(){return pages.find(p=>p[0]===location.hash.slice(1))||pages[0]}
export default function App(){
  const [page,setPage]=useState(currentPage),[open,setOpen]=useState(false)
  const [schema,setSchema]=useState(null),[status,setStatus]=useState('Connecting')
  const [attempt,setAttempt]=useState(0)
  useEffect(()=>{
    let active=true
    async function load(){
      try {
        const response=await fetch('/api/schema',{signal:AbortSignal.timeout(6000)})
        if(!response.ok)throw new Error()
        const fields=await response.json()
        if(active){setSchema(fields);setStatus('Model ready')}
      }catch{if(active){setSchema(null);setStatus('API offline')}}
    }
    load()
    return ()=>{active=false}
  },[attempt])
  useEffect(()=>{function go(){setPage(currentPage());setOpen(false);window.scrollTo(0,0)}window.addEventListener('hashchange',go);return ()=>window.removeEventListener('hashchange',go)},[])
  const id=page[0]
  return <><aside className={open?'open':''}><div className="brand"><span><Icon name="pulse" size={26}/></span>FedMed<span className="ai">AI</span></div><div className="navlabel">Workspace</div><nav>{pages.map(([key,label,icon])=><a href={'#'+key} key={key} aria-current={id===key?'page':undefined} onClick={()=>setOpen(false)}><Icon name={icon}/>{label}</a>)}</nav><div className="sidefoot"><span className="dot"/> Research environment</div></aside>
   <main><header><button className="mobile" aria-label="Toggle navigation" aria-expanded={open} onClick={()=>setOpen(!open)}><Icon name="menu"/></button><span>FedMed AI <em>/</em> <b>{page[1]}</b></span><span className="status"><span className="dot"/> {status}</span></header><div className="content">
  {id==='dashboard'?<><section className="hero"><Wave/><div className="heroText"><div className="heroLabel"><i/> Clinical intelligence workspace</div><h1>Research dashboard</h1><p>Explainable, federated learning for diabetes readmission prediction.</p><a className="cta" href="#prediction">Open patient prediction <Icon name="arrow" size={16}/></a></div></section>
  <div className="sectionhead"><div className="eyebrow">Experiment snapshot</div><h2>Model overview</h2></div><Stats/><Training/></>:<>
  <div className="pagehead"><div className="eyebrow">Research workspace</div><h1>{page[1]}</h1></div>
  {id==='federated'&&<><Stats/><Training/><ResearchEvidence/></>}
  {id==='knowledge'&&<Knowledge key="graph"/>}
  {id==='security'&&<Knowledge key="security" security/>}
  {id==='privacy'&&<section className="card"><div className="eyebrow">Data flow</div><h2>Local-data simulation</h2><ol><li>Patients are grouped into five simulated client partitions.</li><li>Each client trains on its local partition and returns model updates.</li><li>The coordinator averages updates and distributes the next global model.</li></ol><h2>Privacy limitations</h2><p>Partitions simulate separate sites on one machine. Model updates may reveal information; this setup does not establish differential privacy or secure aggregation.</p><h2>Inference and language generation</h2><p>Synthetic form values go to local FastAPI for prediction and SHAP. Loopback Ollama receives approved factor and literature statements; it never receives the search query or raw encounter. The application does not store submitted encounters.</p></section>}
  {id==='about'&&<section className="card"><div className="eyebrow">About the project</div><h2>Explainable diabetes readmission prediction</h2><p>FedMed AI explores discharge-time prediction using the UCI Diabetes 130-US Hospitals dataset (1999–2008). The target is a readmission in fewer than 30 days.</p><p>The deployed checkpoint was selected by validation PR-AUC. Probability calibration, grouped SHAP and local language generation are separate stages. The historical data and simulated sites do not establish generalizability to current hospitals.</p></section>}</>}
  {id==='privacy'&&<section className="card"><div className="eyebrow">Inference boundary · one research machine</div><h2>Where information travels</h2><div className="reference"><span>Browser<b>Synthetic form</b>44 editable fields</span><span>→ Local FastAPI<b>FedAvg + SHAP</b>Model inputs stay here after submission</span><span>→ Local Ollama<b>Summary only</b>Approved factor statements</span></div><p>The probability comes from FastAPI. A language-model failure only changes the source of the narrative.</p></section>}
  <PatientWorkspace page={id} schema={schema} retry={()=>setAttempt(attempt+1)}/>
  <footer><Icon name="shield"/><div><b>Research use only</b><p>This workspace is an experimental research prototype. Do not use its outputs for clinical decisions or patient care.</p></div></footer>
  </div></main></>
}
