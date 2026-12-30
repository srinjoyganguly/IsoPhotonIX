import { useEffect, useRef, useState, type FormEvent } from 'react';

type Index = { name: string; guide_id: string; mode_id: string; wavelength_um: number; n_eff: number | null; qualified: boolean; reason?: string };
type Row = { id: string; case: Index; reference: Index; propagation_length_um: number; phase_tolerance_rad: number; delta_n_eff: number | null; delta_phase_rad: number | null; status: 'pass' | 'fail' | 'inconclusive' };
type Report = { counts: Record<Row['status'], number>; comparisons: Row[] };
const rowsPerPage = 12;
const number = (x: number | null) => x === null ? '—' : Number(x.toPrecision(7)).toString();

function download(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = fileName;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function compare(body: string, format: 'json' | 'csv') {
  const response = await fetch('/api/analysis/propagation?format=' + format, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Unable to compare these measurements.');
  }
  return response;
}

async function inputText(file: File) {
  const limit=4*1024*1024;
  if(file.size>limit)throw Error('Comparison files must fit within 4 MiB.');
  const signature=new Uint8Array(await file.slice(0,2).arrayBuffer());
  if(signature[0]!==31||signature[1]!==139)return file.text();
  if(typeof DecompressionStream==='undefined')throw Error('Uncompress the file and open its JSON in this browser.');
  const reader=file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const decoder=new TextDecoder('utf-8',{fatal:true});
  let size=0, text='';
  try{
    for(;;){
      const {value,done}=await reader.read();
      if(done)return text+decoder.decode();
      size+=value.byteLength;
      if(size>limit)break;
      text+=decoder.decode(value,{stream:true});
    }
  }catch{throw Error('Could not read the gzip comparison. Check the file and try again.');}
  finally{await reader.cancel().catch(()=>{});}
  throw Error('Expanded comparisons must fit within 4 MiB.');
}

function PhaseBar({row,scale}:{row:Row;scale:number}){
  if(row.delta_phase_rad===null)return null;
  const x=50+48*(row.delta_phase_rad/scale);
  const span=48*(row.phase_tolerance_rad/scale);
  return <svg aria-hidden="true" viewBox="0 0 100 14" className="phase-bar">
    <rect x={50-span} width={2*span} y="1" height="12" rx="2" fill="var(--tint)"/>
    <path d="M2,7H98 M50,0V14" stroke="var(--muted)" strokeWidth=".65"/>
    <path d={'M50,7H'+x} stroke="currentColor" strokeWidth="3"/>
    <circle cx={x} cy="7" r="2" fill="currentColor"/>
  </svg>;
}

export function PropagationComparison({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const upload = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<{ report: Report; source: string; label: string } | null>(null);
  const [page, setPage] = useState(0);
  const [filter,setFilter]=useState('all');
  const [query,setQuery]=useState('');
  const [sort,setSort]=useState('input');
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  async function run(source: string, label: string) {
    setBusy(true); setError(''); setResult(null); setPage(0); setFilter('all'); setQuery(''); setSort('input');
    try {
      const report: Report = await (await compare(source, 'json')).json();
      setResult({ report, source, label });
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  async function openFile(file?: File) {
    if (!file) return;
    setBusy(true); setResult(null); setError('');
    try {
      await run(await inputText(file), file.name);
    } catch (e) { setResult(null); setError((e as Error).message); }
    finally { setBusy(false); if (upload.current) upload.current.value = ''; }
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const value = (name: string) => Number(fields.get(name));
    const common = {guide_id: 'straight-guide', mode_id: 'fundamental', wavelength_um: value('wave'),
      qualified: fields.has('qualified')};
    const comparison = {id: 'manual', propagation_length_um: value('length'), phase_tolerance_rad: value('tolerance'),
      case: {...common, name: 'Case', n_eff: value('case')},
      reference: {...common, name: 'Reference', n_eff: value('reference')}};
    void run(JSON.stringify({schema: 'isophotonix-propagation-comparison', schema_version: 1, comparisons: [comparison]}), 'Entered indices');
  }
  async function exportCsv() {
    if (!result) return;
    setBusy(true); setError('');
    try { download(await (await compare(result.source, 'csv')).blob(), 'propagation-comparison.csv'); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  const rows=result?.report.comparisons??[];
  const q=query.trim().toLowerCase();
  const shown=rows.filter(r=>(filter==='all'||r.status===filter)&&(!q||
    [r.id,r.case.name,r.reference.name,r.case.guide_id,r.case.mode_id].some(s=>s.toLowerCase().includes(q))));
  const magnitude=(r:Row)=>r.delta_phase_rad===null?-1:Math.abs(r.delta_phase_rad);
  if(sort==='error')shown.sort((a,b)=>magnitude(b)-magnitude(a));
  if(sort==='wavelength')shown.sort((a,b)=>a.case.wavelength_um-b.case.wavelength_um);
  const scale=rows.reduce((s,r)=>Math.max(s,magnitude(r),r.phase_tolerance_rad),0)||1;
  const count=shown.length;
  return <dialog ref={dialog} className="storage-dialog propagation-dialog" aria-labelledby="prop-title" onCancel={event => { event.preventDefault(); onClose(); }}>
    <header className="studio-row"><h2 id="prop-title">Compare propagation</h2><button className="studio-action" onClick={onClose}>Close</button></header>
    <p>Compare the accumulated phase of two measurements of the same guided mode over a physical path length.</p>
    <form className="studio-form phase-form" onSubmit={submit} onChange={() => { setResult(null); setError(''); }}>
      <fieldset disabled={busy}><legend>Fundamental mode</legend><div className="phase-inputs">
        <label>Case effective index<input name="case" type="number" step="any" required /></label>
        <label>Reference effective index<input name="reference" type="number" step="any" required /></label>
        <label>Wavelength (µm)<input name="wave" type="number" step="any" defaultValue="1.55" required /></label>
        <label>Path length (µm)<input name="length" type="number" step="any" required /></label>
        <label>Phase tolerance (rad)<input name="tolerance" type="number" step="any" defaultValue="0.1" required /></label>
      </div><label className="phase-check"><input type="checkbox" name="qualified" />Both indices passed their measurement checks for this guide and mode.</label></fieldset>
      <div className="studio-tools"><button className="studio-action primary" disabled={busy}>Compare indices</button>
        <button type="button" className="studio-action" disabled={busy} onClick={() => upload.current?.click()}>Open comparison file…</button></div>
    </form>
    <p className="studio-muted">Open JSON or JSON.gz · Maximum 4 MiB before and after expansion.</p>
    <input type="file" hidden ref={upload} disabled={busy} accept="application/json,application/gzip,.json,.gz" aria-label="Propagation comparison file" onChange={e => void openFile(e.target.files?.[0])}/>
    {busy && <p role="status">Processing comparison…</p>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {result && <section aria-label="Phase comparison results"><div className="studio-row"><h3>{result.label}</h3>
      <div className="studio-tools"><button className="studio-action" disabled={busy} onClick={exportCsv}>Export CSV</button>
        <button className="studio-action" onClick={() => download(new Blob([result.source], {type:'application/json'}),'propagation-input.json')}>Save input JSON</button></div></div>
      <p role="status">{result.report.counts.pass} passed · {result.report.counts.fail} failed · {result.report.counts.inconclusive} inconclusive</p>
      {rows.length>1&&<div className="phase-filters studio-form">
        <label>Find a comparison<input type="search" placeholder="Name, guide, mode or ID" value={query}
          onChange={e=>{setQuery(e.target.value);setPage(0);}}/></label>
        <label>Show results<select value={filter} onChange={e=>{setFilter(e.target.value);setPage(0);}}>
          <option value="all">All results</option><option value="fail">Failed</option>
          <option value="pass">Passed</option><option value="inconclusive">Inconclusive</option></select></label>
        <label>Order by<select value={sort} onChange={e=>{setSort(e.target.value);setPage(0);}}>
          <option value="input">Input order</option><option value="error">Largest |Δ phase|</option>
          <option value="wavelength">Wavelength</option></select></label>
      </div>}
      {rows.length>1&&<p aria-live="polite">{count} of {rows.length} comparisons · Exports include all rows in input order.</p>}
      {!count?<p>No matching comparisons. Change the search or result filter.</p>:
      <div className="phase-table" tabIndex={0} role="region" aria-label="Signed phase differences"><table>
        <caption>Unwrapped phase difference, case minus reference
          <small>All bars use ±{number(scale)} rad. The shaded interval is each row’s tolerance. Unqualified pairs have no bar.</small>
        </caption>
        <thead><tr><th scope="col">Case / reference</th><th scope="col">λ (µm)</th><th scope="col">Length (µm)</th><th scope="col">Δ index</th><th scope="col">Δ phase (rad)</th><th scope="col">Limit (rad)</th><th scope="col">Result</th></tr></thead>
        <tbody>{shown.slice(page*rowsPerPage,(page+1)*rowsPerPage).map(r => <tr key={r.id} data-status={r.status}>
          <th scope="row" title={r.id}>{r.case.name}<small>{r.reference.name}</small></th><td data-label="λ (µm)">{number(r.case.wavelength_um)}</td><td data-label="Length (µm)">{number(r.propagation_length_um)}</td>
          <td data-label="Δ index">{number(r.delta_n_eff)}</td><td data-label="Δ phase (rad)">{number(r.delta_phase_rad)}<PhaseBar row={r} scale={scale}/></td><td data-label="Limit (rad)">{number(r.phase_tolerance_rad)}</td>
          <td data-label="Result">{r.status}{r.status==='inconclusive' && <small>{[r.case,r.reference].filter(x=>!x.qualified).map(x=>x.reason || (x.name+' unqualified')).join(', ')}</small>}</td>
        </tr>)}</tbody></table></div>}
      {count>rowsPerPage && <nav className="studio-tools" aria-label="Comparison pages"><button className="studio-action" disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
        <span>Page {page+1} of {Math.ceil(count/rowsPerPage)}</span><button className="studio-action" disabled={(page+1)*rowsPerPage>=count} onClick={()=>setPage(page+1)}>Next</button></nav>}
    </section>}
  </dialog>;
}
