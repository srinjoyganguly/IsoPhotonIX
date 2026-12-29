import {LoadedRingMeasurements} from './LoadedRingMeasurements';
import {LocalGuides} from './LocalGuides';
import type {Project} from './projectStore';
import {useEffect,useRef,useState} from 'react';
import './studioHelp.css';

export function StudioHelp({close,startExample,openProject}:{close:()=>void;startExample?:()=>void;openProject?:(p:Project)=>Promise<void>}){
  const [page,setPage]=useState<'start'|'guides'|'ring'>('start');
  const dialog=useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    const popup=dialog.current;
    popup?.showModal();
    return ()=>popup?.close();
  },[]);
  return <dialog className="storage-dialog studio-help" ref={dialog} aria-labelledby="studio-help-title" onCancel={close}>
    <div className="studio-row"><h2 id="studio-help-title">Studio help</h2><button className="studio-action" onClick={close} autoFocus>Close</button></div>
    <div className="studio-tools guide-pages" aria-label="Help sections">
      <button className="studio-action" aria-pressed={page==='start'} onClick={()=>setPage('start')}>Getting started</button>
      <button className="studio-action" aria-pressed={page==='guides'} onClick={()=>setPage('guides')}>Local engineering guides</button>
      <button className="studio-action" aria-pressed={page==='ring'} onClick={()=>setPage('ring')}>Ring measurements</button>
    </div>
    {page==='ring'?<LoadedRingMeasurements/>:page==='guides'?<LocalGuides openProject={openProject}/>:<>
    <h3>Run a first example</h3>
    <ol>
      <li>Under <strong>Projects</strong>, name the project and choose <strong>Dielectric step · eigenmode expansion</strong>.</li>
      <li>In <strong>Design</strong>, select either guide section to inspect its width. Drag in the 3D view to rotate and scroll to zoom.</li>
      <li>In <strong>Studies &amp; results</strong>, select the CPU execution target, choose <strong>Add study</strong>, then <strong>Run mode-matching study</strong>.</li>
      <li>Inspect the power, signed phase or field for either incident port. A masked phase or field carries its numerical qualification reason.</li>
    </ol>
    <p>This example uses NumPy in the application environment. It models a two-dimensional dielectric step between finite transverse walls.</p>
    {startExample&&<button className="studio-action primary" onClick={startExample}>Choose the dielectric step</button>}
    <details><summary>Inspecting 3D geometry</summary>
      <p>Type / to find solids. Use Fit selection (Shift+F) for a close view. Orthographic shows a projected scale. Top, Front and Right align the view to a coordinate plane. Returning to perspective refits the view.</p>
      <p>Choose Measure and click two visible surfaces. The readout gives both positions, the displacement from A to B and its length in µm. A third click starts another pair. These picks depend on the image resolution and surface triangles. Use the object dimensions for design values.</p>
    </details>
    <details><summary>Finite-height waveguides and native solvers</summary>
      <p>Choose <strong>3D waveguide fields · Meep or FDTDX</strong> and select an available execution target. In Studies &amp; results, check the grid and estimated steps, then run the native waveguide study. Meep on NVIDIA supports the default Ey sheet on a whole-cell grid without point or modal probes. Check the native step count in the result.</p>
      <p>For a straight or interrupted finite-height guide with modal transmission and reflection, choose <strong>Two-port waveguide gap</strong>. A two-port study launches both ways on Meep CPU or an available FDTDX CPU or NVIDIA target. The geometry sets the gap and the solver reports the reference planes.</p>
      <p>The older <code>waveguide-3d</code> JSON opens as its original finite-height sheet-source study. A general <code>layout-3d</code> field study uses a local dipole. Each study lists its source and dimensional assumptions.</p>
      <p>Install a native profile with <code>isophotonix setup meep</code>, <code>isophotonix setup fdtdx-cpu</code> or <code>isophotonix setup fdtdx-cuda12</code>. Meep setup installs CPU Meep and MPB. Use <code>isophotonix doctor</code> to inspect configured targets.</p>
      <p>For Meep on NVIDIA, use a separate Linux or WSL2 Python environment with the packages in <code>requirements-meep-cuda.txt</code>. Set <code>MEEP_GPU_PYTHON</code> to that environment’s Python path before starting Studio. Run <code>isophotonix doctor</code> and check the 3D target. Large grids require double-precision PyMeep 1.37.0 and one visible NVIDIA device.</p>
    </details>
    <details><summary>Save a design, recover results and replay code</summary>
      <p><strong>Save project file</strong> downloads the editable scene and studies. <strong>Recent projects</strong> lives in this browser profile. Keep the JSON file when moving to another profile or machine.</p>
      <p>Select a study and a <strong>Saved run</strong> to inspect its original inputs and fields. Editing the scene leaves the saved measurements available. <strong>Download results</strong> contains the numerical data. <strong>Download run Python + notebook</strong> includes the captured implementation and instructions for replay against those data.</p>
      <p>To reopen the design from a project-run ZIP, extract <code>project.json</code>, then choose <strong>Open file</strong>. To run a saved study at the command line, use <code>isophotonix run design.json --study STUDY_ID --output new-run</code>.</p>
    </details>
    <details><summary>Storage and keyboard controls</summary>
      <p><strong>Local storage</strong> shows allocated disk space, apparent size, skipped entries and a preview of abandoned temporary files. Saved solver results and user files remain protected. <code>isophotonix clean --dry-run</code> prints the inspection without removing files.</p>
      <p>In a project, use <kbd>Ctrl</kbd> or <kbd>⌘</kbd> with <kbd>K</kbd> for commands, <kbd>S</kbd> to save a project file or <kbd>O</kbd> to open one. <kbd>Esc</kbd> closes the current dialog.</p>
    </details>
    <p><a href="https://github.com/srinjoyganguly/IsoPhotonIX/tree/main/docs" target="_blank" rel="noreferrer">Browse published guides online ↗</a></p>
    </>}
  </dialog>;
}
