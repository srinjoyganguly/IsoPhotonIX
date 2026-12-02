import { useEffect, useRef, useState } from 'react';
import { request } from './api';

type Usage = { state_path: string; groups: { name: string; allocated_bytes: number }[];
  managed: { eligible_bytes: number; entries: { path: string; kind: string; status: string; allocated_bytes: number }[] } };
const sizes = (n: number) => n < 1024 ? n + ' B' : n < 1024**2 ? (n / 1024).toFixed(1) + ' KiB' : (n / 1024**2).toFixed(1) + ' MiB';
export function ProjectStorage({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [usage,setUsage] = useState<Usage | null>(null);
  const [error,setError] = useState('');
  useEffect(() => {
    dialog.current?.showModal();
    let active = true;
    request<Usage>('/api/storage').then(value => { if (active) setUsage(value); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; dialog.current?.close(); };
  }, []);
  return <dialog ref={dialog} className="storage-dialog" aria-labelledby="storage-title" onCancel={onClose}>
    <div className="studio-row"><h2 id="storage-title">Local storage</h2><button className="studio-action" onClick={onClose}>Close</button></div>
    {error && <p className="studio-error" role="alert">{error}</p>}{!usage && !error && <p role="status">Measuring allocated space…</p>}
    {usage && <><p className="storage-path">{usage.state_path}</p><dl className="storage-groups">{usage.groups.map(g => <div key={g.name}><dt>{g.name}</dt><dd>{sizes(g.allocated_bytes)}</dd></div>)}</dl>
      <h3>Cleanup preview</h3><p>{sizes(usage.managed.eligible_bytes)} eligible. Saved solver results are protected.</p>
      {usage.managed.entries.length > 0 && <ul>{usage.managed.entries.map(e => <li key={e.path}>{e.path} · {sizes(e.allocated_bytes)} · {e.status}</li>)}</ul>}
      <p>Inspect managed scratch at the command line with <code>isophotonix clean --dry-run</code>.</p></>}
  </dialog>;
}
