import {useState} from 'react';
import {request} from './api';
import {downloadCircuit, saveCircuitJson} from './circuitModel';

type Report = {
  top_cell: string; version: string; status: 'pass' | 'fail'; total_markers: number;
  categories: Record<string, number>; scope: string; upstream: string;
  markers: {category: string; cell: string; geometry: string[]; multiplicity: number}[];
};

function encodeMask(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.onerror = () => reject(Error('The selected mask could not be read.'));
    reader.readAsDataURL(file);
  });
}

export function PublicEbeamRules() {
  const [source, setSource] = useState('GOOD');
  const [file, setFile] = useState<File>();
  const [top, setTop] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [report, setReport] = useState<Report>();
  const [category, setCategory] = useState('');
  const uploaded = source === 'upload';
  function clear() { setReport(undefined); setCategory(''); setError(''); }
  async function run(exportCode: boolean) {
    if (busy) return;
    setBusy(true); setError('');
    if (!exportCode) setReport(undefined);
    try {
      if (uploaded && (!file || file.size > 4 * 1024 ** 2)) throw Error('Choose a GDSII or OASIS file up to 4 MiB.');
      const input = uploaded && file ? {mask_base64: await encodeMask(file), top_cell: top.trim() || null} :
        {example: 'ebeam-controls', top_cell: source};
      if (exportCode) {
        const response = await fetch('/api/gds/ebeam-bundle', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(input)});
        if (!response.ok) throw Error((await response.json()).detail || 'The replay could not be exported.');
        downloadCircuit(await response.blob(), 'public-ebeam-mask.zip');
      } else {
        const result = await request<Report>('/api/gds/ebeam-drc', input);
        setReport(result);
        setCategory(result.markers[0]?.category || '');
      }
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  return <section aria-label="Public SiEPIC EBeam rules" className="drc-report">
    <h4>Public SiEPIC EBeam rules</h4>
    <p>Check a mask with the original rule deck in your local KLayout installation. Select a top cell to check its hierarchy.</p>
    <fieldset disabled={busy}><legend>Native mask</legend>
      <label>Mask input<select value={source} onChange={e => {setSource(e.target.value); clear();}}>
        <option value="GOOD">Bundled passing controls</option><option value="DEFECTS">Bundled defect controls</option>
        <option value="upload">Open GDSII or OASIS</option></select></label>
      {uploaded && <><label>Native mask file<input type="file" accept=".gds,.gdsii,.oas,.oasis" onChange={e => {setFile(e.target.files?.[0]); clear();}}/></label>
        <label>Top cell<input maxLength={128} value={top} placeholder="Automatic for a single top cell" onChange={e => {setTop(e.target.value); clear();}}/></label></>}
      <button type="button" disabled={uploaded && !file} onClick={() => void run(false)}>Check public EBeam rules</button>
    </fieldset>
    {busy && <p role="status">Running KLayout…</p>}{error && <p role="alert" className="mask-error">{error}</p>}
    {report && <section aria-label="EBeam results"><h4>{report.top_cell} · {report.total_markers} markers</h4>
      <p>{report.version} · {report.status === 'pass' ? 'All public rules passed' : 'Violations found'}</p>
      <div className="mask-table"><table><caption>Native rule counts</caption><thead><tr><th>Rule</th><th>Markers</th></tr></thead>
        <tbody>{Object.entries(report.categories).map(([name, count]) => <tr key={name}><th>{name}</th><td>{count}</td></tr>)}</tbody></table></div>
      {report.markers.length > 0 && <><label>Inspect marker category<select value={category} onChange={e => setCategory(e.target.value)}>
        {[...new Set(report.markers.map(m => m.category))].map(name => <option key={name}>{name}</option>)}</select></label>
        <p>Native marker coordinates in µm. Up to 250 entries are displayed.</p>
        <ul>{report.markers.filter(m => m.category === category).map((m, i) => <li key={i} style={{overflowWrap:'anywhere'}}>{m.cell} · {m.geometry.join(' · ')}{m.multiplicity > 1 && ' × ' + m.multiplicity}</li>)}</ul></>}
      <p>{report.scope} <a href={report.upstream} target="_blank" rel="noreferrer">Original rule deck</a></p>
      <div className="mask-tools"><button type="button" onClick={() => saveCircuitJson(report, 'public-ebeam-mask.json')}>Export EBeam report</button>
        <button type="button" disabled={busy} onClick={() => void run(true)}>Export EBeam Python + notebook</button></div>
    </section>}
  </section>;
}
