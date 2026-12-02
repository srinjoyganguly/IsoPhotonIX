import { lazy, StrictMode, Suspense } from 'react';
import ReactDOM from 'react-dom/client';
import './style.css';
const legacy = new URLSearchParams(location.search).get('workspace') === 'legacy';
if (legacy) document.title = 'IsoPhotonIX · Waveguide study';
const Workspace = legacy ? lazy(() => import('./App')) : lazy(() => import('./ProjectStudio'));
ReactDOM.createRoot(document.getElementById('root')!).render(<StrictMode><Suspense fallback={<p role="status">Opening IsoPhotonIX…</p>}><Workspace/></Suspense></StrictMode>);
