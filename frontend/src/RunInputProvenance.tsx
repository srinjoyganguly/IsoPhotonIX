import {useMemo} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import type {Project, ProjectStudy} from './projectStore';

function canonical(value:unknown):string{
  if(Array.isArray(value))return '['+value.map(canonical).join(',')+']';
  if(value!==null&&typeof value==='object'){
    const object=value as Record<string,unknown>;
    return '{'+Object.keys(object).sort().map(key=>JSON.stringify(key)+':'+canonical(object[key])).join(',')+'}';
  }
  return JSON.stringify(value);
}
export function RunInputProvenance({project,study,saved}:{project:Project;study:ProjectStudy;saved:object|undefined}){
  const check=useStudyAdmission<Record<string,unknown>>(project,study);
  const changed=useMemo(()=>{
    if(!saved||!('schema_version' in saved)||!check.data)return undefined;
    const prior=saved as Record<string,unknown>,current=check.data;
    return [...new Set([...Object.keys(prior),...Object.keys(current)])].filter(key=>canonical(prior[key])!==canonical(current[key]));
  },[check.data,saved]);
  const text=check.error?'Current study inputs could not be verified.':changed===undefined?'Checking saved study inputs…':
    changed.length?'Current study inputs differ from this saved run.':'Current study inputs match this saved run.';
  return <div className={check.error||changed?.length?'run-inputs stale':'run-inputs'} aria-label="Saved run inputs" role="group">
    <p role="status">{text}</p>
    {check.error&&<p>{check.error} The results below belong to the saved run.</p>}
    {changed&&changed.length>0&&<p>Changed inputs · {changed.join(', ')}. The fields and exports below use the original settings.</p>}
  </div>;
}
