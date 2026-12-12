import { useEffect, useState } from 'react'

export function Citation({card}) {
  return <article className="evidence-card"><p>{card.statement}</p>
    <a href={`https://doi.org/${card.doi}`} target="_blank" rel="noreferrer">{card.author} · p. {card.page} ↗</a>
    {card.path.length > 0 && <p><small>Graph path: {card.path.join(' → ')}</small></p>}</article>
}

export function Knowledge({security = false}) {
  const [data,setData]=useState(null), [error,setError]=useState(''), [busy,setBusy]=useState(false)
  const [query,setQuery]=useState('previous admissions'), [results,setResults]=useState(null)
  const [refresh,setRefresh]=useState(0)
  useEffect(()=>{
    const controller=new AbortController()
    async function load(){
      try {
        const response=await fetch(security?'/api/security':'/api/knowledge',{signal:controller.signal})
        if(!response.ok) throw new Error('Could not load the research API.')
        setData(await response.json())
      } catch(e){if(!controller.signal.aborted)setError(e.message)}
    }
    load()
    return ()=>controller.abort()
  },[security,refresh])
  async function search(e){
    e.preventDefault(); setError(''); setResults(null); setBusy(true)
    try {
      const response=await fetch('/api/knowledge/search',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({query}),signal:AbortSignal.timeout(10000)})
      const body=await response.json()
      if(!response.ok) throw new Error(typeof body.detail==='string'?body.detail:'Query was not accepted.')
      setResults(body.evidence)
    } catch(err){setError(err.message)} finally {setBusy(false)}
  }
  return <><section className="card"><div className="eyebrow">{security?'Generation boundary':'Curated literature'}</div>
    {security?<><h2>LLM Security & Robustness</h2><ol>
      <li><b>Input:</b> typed encounter fields; bounded research queries screened for instruction overrides, role changes and prompt disclosure.</li>
      <li><b>Retrieval:</b> only reviewed statements with approved sources and graph concepts enter the index. Search text never becomes a generation prompt.</li>
      <li><b>Generation:</b> local Ollama receives permitted patient and literature statements, with no tools or raw records.</li>
      <li><b>Output:</b> exact schema keys and allowed statements are checked. Unsupported output or an unavailable provider selects a labelled template.</li></ol>
      <p>Pattern detection is heuristic. These checks do not certify jailbreak resistance or clinical accuracy.</p>
      <h3>Pipeline events</h3><p>{data?.scope}</p>{data && <dl>{Object.entries({
        accepted_search:'Accepted queries', blocked_search:'Queries blocked by detector', verified_generation:'Verified generations',
        output_rejected:'Outputs rejected',provider_unavailable:'Provider fallbacks',
      }).map(([key,name])=><div className="indicator" key={key}><dt>{name}</dt><dd>{data.events[key]||0}</dd></div>)}</dl>}
      <button className="secondary" onClick={()=>{setError('');setRefresh(refresh+1)}}>Refresh status</button></>
    :<><h2>Find evidence by concept</h2><p>Search the reviewed papers by clinical or research topic. Local latent semantic search and directed graph traversal rank relevant passages. Scores are retrieval relevance, not clinical confidence.</p>
      <form onSubmit={search}><label>Research concept<input value={query} onChange={e=>setQuery(e.target.value)} minLength={2} maxLength={240} required placeholder="e.g. length of stay"/></label>
      <button className="secondary" disabled={busy}>{busy?'Searching…':'Search literature'}</button></form>
      {results && <div aria-live="polite"><h3>Ranked evidence</h3>{results.length===0?<p>No reviewed evidence matched this query.</p>:results.map(c=><div key={c.id}><Citation card={c}/><small>Semantic similarity {c.semantic.toFixed(2)} · combined relevance {c.score.toFixed(2)}</small></div>)}</div>}</>}
    {error && <p role="alert">{error}</p>}</section>
    {!security && data && <section className="card"><div className="eyebrow">{data.nodes.length} concepts · {data.edges.length} relationships</div><h2>Evidence graph</h2>
      <div className="table-scroll"><table><thead><tr><th>Concept</th><th>Relationship</th><th>Connected concept</th><th>Source</th></tr></thead><tbody>
      {data.edges.map(edge=><tr key={edge.subject+edge.object}><td>{edge.subject}</td><td>{edge.relation}</td><td>{edge.object}</td><td>{edge.citation}</td></tr>)}</tbody></table></div></section>}</>
}
