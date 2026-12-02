import { useEffect, useRef, useState } from 'react';

type Command = { label: string; shortcut?: string; run: () => void; disabled?: boolean };
export function StudioCommands({ commands, close }: { commands: Command[]; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState('');
  const actions = commands.filter(c => !c.disabled && c.label.toLowerCase().includes(query.trim().toLowerCase()));
  useEffect(() => {
    const el=dialog.current;
    el?.showModal();
    return () => el?.close();
  }, []);
  function choose(command: Command) { close(); command.run(); }
  return <dialog className="storage-dialog command-dialog" ref={dialog} onCancel={close} aria-labelledby="commands-heading">
    <div className="studio-row"><h2 id="commands-heading">Project commands</h2><button className="studio-action" onClick={close}>Close</button></div>
    <label className="command-search">Find a command<input type="search" autoFocus value={query} onChange={e=>setQuery(e.target.value)}
        onKeyDown={e=>{if(e.key==='Enter' && actions.length) {e.preventDefault();choose(actions[0]);}}}/></label>
    <ul>{actions.map(c=><li key={c.label}><button onClick={()=>choose(c)}>{c.label}<kbd>{c.shortcut}</kbd></button></li>)}</ul>
    {!actions.length && <p role="status">No matching commands.</p>}
  </dialog>;
}
