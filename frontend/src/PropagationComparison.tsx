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

export function PropagationComparison({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const upload = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<{ report: Report; source: string; label: string } | null>(null);
  const [page, setPage] = useState(0);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  async function run(source: string, label: string) {
    setBusy(true); setError(''); setResult(null); setPage(0);
    try {
      const report: Report = await (await compare(source, 'json')).json();
      setResult({ report, source, label });
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  async function openFile(file?: File) {
    if (!file) return;
    setBusy(true);
    try {
      if (file.size > 4 * 1024 * 1024) throw new Error('Comparison files must fit within 4 MiB.');
      await run(await file.text(), file.name);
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
  const count = result?.report.comparisons.length ?? 0;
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
    <input type="file" hidden ref={upload} accept="application/json,.json" aria-label="Propagation comparison file" onChange={e => void openFile(e.target.files?.[0])}/>
    {busy && <p role="status">Processing comparison…</p>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {result && <section aria-label="Phase comparison results"><div className="studio-row"><h3>{result.label}</h3>
      <div className="studio-tools"><button className="studio-action" disabled={busy} onClick={exportCsv}>Export CSV</button>
        <button className="studio-action" onClick={() => download(new Blob([result.source], {type:'application/json'}),'propagation-input.json')}>Save input JSON</button></div></div>
      <p role="status">{result.report.counts.pass} passed · {result.report.counts.fail} failed · {result.report.counts.inconclusive} inconclusive</p>
      <div className="phase-table"><table><caption>Unwrapped phase difference, case minus reference</caption>
        <thead><tr><th scope="col">Case / reference</th><th scope="col">λ (µm)</th><th scope="col">Length (µm)</th><th scope="col">Δ index</th><th scope="col">Δ phase (rad)</th><th scope="col">Limit (rad)</th><th scope="col">Result</th></tr></thead>
        <tbody>{result.report.comparisons.slice(page*rowsPerPage,(page+1)*rowsPerPage).map(r => <tr key={r.id}>
          <th scope="row">{r.case.name}<small>{r.reference.name}</small></th><td>{number(r.case.wavelength_um)}</td><td>{number(r.propagation_length_um)}</td>
          <td>{number(r.delta_n_eff)}</td><td>{number(r.delta_phase_rad)}</td><td>{number(r.phase_tolerance_rad)}</td>
          <td>{r.status}{r.status==='inconclusive' && <small>{[r.case,r.reference].filter(x=>!x.qualified).map(x=>x.reason || (x.name+' unqualified')).join(', ')}</small>}</td>
        </tr>)}</tbody></table></div>
      {count>rowsPerPage && <nav className="studio-tools" aria-label="Comparison pages"><button className="studio-action" disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
        <span>Page {page+1} of {Math.ceil(count/rowsPerPage)}</span><button className="studio-action" disabled={(page+1)*rowsPerPage>=count} onClick={()=>setPage(page+1)}>Next</button></nav>}
    </section>}
  </dialog>;
}
