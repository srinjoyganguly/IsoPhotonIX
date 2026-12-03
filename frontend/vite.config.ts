import {createHash} from 'node:crypto';
import {readdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve, relative, sep, posix} from 'node:path';
import {defineConfig} from 'vite';

function regularFiles(root:string, part:string):string[] {
  return readdirSync(resolve(root,part),{withFileTypes:true}).flatMap(entry=>{
    const name=posix.join(part,entry.name);
    if(entry.isDirectory())return regularFiles(root,name);
    if(!entry.isFile())throw new Error('Unexpected indirect frontend input: '+name);
    return [name];
  });
}

function fingerprint(root:string, names:string[]) {
  const hash=createHash('sha256');
  for(const name of [...names].sort()) {
    const value=createHash('sha256').update(readFileSync(resolve(root,name))).digest('hex');
    hash.update(name+'\0'+value+'\n','utf8');
  }
  return {files:names.length,sha256:hash.digest('hex')};
}

function inputs(root:string) {
  return fingerprint(root,[...regularFiles(root,'src'),'index.html','package.json','pnpm-lock.yaml','pnpm-workspace.yaml','tsconfig.json','vite.config.ts']);
}

export default defineConfig({
  server:{host:'127.0.0.1',proxy:{'/api':'http://127.0.0.1:8000'}},
  build:{outDir:'dist',manifest:true},
  plugins:[{
    name:'isophotonix-build-identity',apply:'build',enforce:'post',
    buildStart() { initial=inputs(process.cwd()); },
    writeBundle(options) {
      const root=process.cwd(), dist=resolve(options.dir??resolve(root,'dist'));
      if(relative(root,dist).split(sep).join('/')!=='dist')throw new Error('Use the project frontend dist directory for a packaged build.');
      if(!initial||inputs(root).sha256!==initial.sha256)throw new Error('Interface source changed during compilation. Rebuild the pinned inputs.');
      const files=[...regularFiles(dist,'assets'),'index.html','.vite/manifest.json'];
      const record={schema:'isophotonix-studio-build-v1',inputs:initial,outputs:fingerprint(dist,files)};
      writeFileSync(resolve(dist,'.vite/build-identity.json'),JSON.stringify(record)+'\n');
    }
  }]
});

let initial:ReturnType<typeof inputs>|undefined;
