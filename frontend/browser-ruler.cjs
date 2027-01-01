/** Read-only test against a saved guide, including signed pixels and physical coordinates. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function inspect(page,base,dir,id) {
  const label=name=>page.getByLabel(name,{exact:true});
  const click=name=>page.getByRole('button',{name,exact:true}).click();
  const canvas=page.locator('.slice3d-canvas');
  const pane=page.locator('.volume3d-results');
  const get=async suffix=>{
    const res=await page.request.get(base+'/api/jobs/'+id+'/'+suffix);
    assert.ok(res.ok());
    return res.json();
  };
  const download=async()=>{
    const [file]=await Promise.all([page.waitForEvent('download'),click('Export profile CSV')]);
    return fs.readFile(await file.path(),'utf8');
  };
  await page.goto(new URL('/?workspace=legacy',base).href);
  await label('Recent 3D run').selectOption(id);
  await canvas.waitFor();
  const v=await get('volume');
  const placement=label('Native Meep placement');
  const native=v.metadata.meep_backend;
  if(native){
    assert.equal(native.name,'cuda');
    const text=await placement.innerText();
    assert.ok(text.includes(native.backend_steps+' native steps'));
    assert.match(text,/0 fallback steps/);
    assert.match(text,/1 upload · 1 download\b/);
  } else assert.equal(await placement.count(),0);
  const cost=await label('Measured field simulation cost').innerText();
  assert.ok(cost.includes(v.metadata.performance.synchronized_step_seconds.toFixed(3)+' s'));
  assert.equal(cost.includes('CUDA event time'),v.metadata.performance.cuda_event_elapsed_seconds!=null);
  const peak=v.field_peaks_by_component.Ey;
  assert.ok(peak>0);
  const section=(plane,i)=>get('slice?plane='+plane+'&index='+i+'&component=Ey');
  const s=await section('xy',Number(await canvas.getAttribute('data-slice-index')));
  const nextPaint=()=>page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
  async function pixels(c,cut,strength) {
    await nextPaint();
    const bad=await c.evaluate((node,{grid,peak,strength})=>{
      const data=node.getContext('2d').getImageData(0,0,node.width,node.height).data;
      if(node.width!==grid[0].length||node.height!==grid.length)return 'size';
      for(let i=0;i<data.length;i+=4){
        const n=grid[node.height-1-Math.floor(i/4/node.width)][i/4%node.width]/peak;
        const a=Math.abs(n);
        const f=strength ? Math.log(strength*a+Math.hypot(1,strength*a))/
          Math.log(strength+Math.hypot(1,strength)) : a;
        const edge=n<0?[73,141,249]:[255,157,104];
        const expected=[19,28,41].map((b,j)=>Math.round((1-f)*b+f*edge[j]));
        if(expected.some((x,j)=>x!==data[i+j])||data[i+3]!==255)return {i,n,expected,pixel:[...data.slice(i,i+4)]};
      }
      return null;
    },{grid:cut.field,peak,strength});
    assert.equal(bad,null);
  }
  await pixels(canvas,s,0);
  const probe=label('Move field probe');
  await probe.press('ArrowLeft');
  const axis=await download();
  const start=await label('Move field probe').boundingBox();
  assert.ok(start.width>100);
  await click('Set ruler start');
  await probe.press('Shift+ArrowRight');
  await probe.press('Shift+ArrowUp');
  await probe.press('ArrowRight');
  await click('Along ruler');
  const csv=await download();
  await fs.writeFile(path.join(dir,'diagonal.csv'),csv,{flag:'wx'});
  const [header,...rows]=csv.trim().split('\r\n');
  assert.equal(header,'distance_um,x_um,y_um,z_um,Ey_au_bilinear,epsilon_r_bilinear');
  const [nx,ny]=[s.u_um.length,s.v_um.length];
  const i=Math.floor(nx/2)-1, j=Math.floor(ny/2);
  const first=rows[0].split(',').map(Number), last=rows.at(-1).split(',').map(Number);
  for(const [record,x,y] of [[first,i,j],[last,i+11,j+10]])
    assert.deepEqual(record.slice(1),[s.u_um[x],s.v_um[y],s.coordinate_um,s.field[y][x],s.epsilon[y][x]]);
  const length=Math.hypot(last[1]-first[1],last[2]-first[2]);
  const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-11*(1+Math.abs(b)),a+' vs '+b);
  close(last[0],length);
  assert.equal(rows.length,41);
  let prev=-1;
  for(const row of rows) {
    const [d,x,y,z,field,epsilon]=row.split(',').map(Number);
    assert.ok(d>prev); prev=d;
    close(z,s.coordinate_um);
    const t=d/length;
    close(x,first[1]+(last[1]-first[1])*t);
    close(y,first[2]+(last[2]-first[2])*t);
    const u=i+11*t, w=j+10*t;
    const l=Math.floor(u),m=Math.floor(w);
    for(const [grid,value] of [[s.field,field],[s.epsilon,epsilon]]) {
      let sum=0;
      for(const b of [m,m+1])for(const a of [l,l+1])
        sum+=grid[b][a]*(1-Math.abs(b-w))*(1-Math.abs(a-u));
      close(value,sum);
    }
  }
  const readings=await page.locator('.sample-readings').innerText();
  for(const strength of [10,100]){
    await label('Field contrast').selectOption(String(strength));
    await pixels(canvas,s,strength);
    assert.equal(await download(),csv);
    assert.equal(await page.locator('.sample-readings').innerText(),readings);
    const half=peak/Math.sqrt(2*(1+Math.sqrt(1+strength**2)));
    const labels=await page.locator('.field-key-labels span').evaluateAll(nodes=>nodes.map(n=>Number(n.title)));
    assert.equal(labels.length,5);
    labels.forEach((label,k)=>close(label,[-peak,-half,0,half,peak][k]));
  }
  for(const width of [1536,390,320]){
    await page.setViewportSize({width,height:1080});
    await pane.scrollIntoViewIfNeeded();
    await nextPaint();
    await pane.screenshot({path:path.join(dir,'ruler-'+width+'.png')});
    assert.ok(await pane.evaluate(n=>n.scrollWidth<=n.clientWidth+1));
    const boxes=await pane.locator('.field-key-labels span').evaluateAll(ns=>ns.map(n=>n.getBoundingClientRect().toJSON()));
    for(const [i,a] of boxes.entries()) {
      assert.ok(a.left>=0 && a.right<=width);
      for(const b of boxes.slice(i+1)) assert.ok(a.right<=b.left || a.bottom<=b.top || b.bottom<=a.top);
    }
  }
  await page.setViewportSize({width:1536,height:1050});
  await click('Material grid');
  assert.ok(await label('Field contrast').isDisabled());
  assert.equal(await download(),csv);
  await click('Material grid');
  await pixels(canvas,s,100);
  await probe.press('Shift+ArrowLeft');
  await probe.press('Shift+ArrowDown');
  await probe.press('ArrowLeft');
  assert.ok(await page.getByRole('button',{name:'Export profile CSV'}).isDisabled());
  await click('Clear ruler');
  await probe.press('ArrowLeft');
  await probe.press('ArrowRight');
  assert.equal(await download(),axis);
  await click('Linked sections');
  await page.locator('.linked-sections .field-key').waitFor();
  for(const plane of ['xy','xz','yz']){
    const c=page.locator('.cut-'+plane+' canvas');
    await pixels(c,await section(plane,Number(await c.getAttribute('data-index'))),100);
  }
  await page.locator('.linked-sections').screenshot({path:path.join(dir,'linked.png')});
  await click('Inspect YZ profile');
  await page.locator('canvas[data-plane=yz]').waitFor();
  assert.equal(await label('Field contrast').inputValue(),'100');
  assert.equal(await page.locator('.sample-ruler').count(),0);
  console.log(id,v.shape,'signed colour, legend, diagonal, axis and linked sections passed');
}
(async()=>{
  const [base,dir,id]=process.argv.slice(2);
  assert.equal(new URL(base).hostname,'127.0.0.1');
  assert.match(id,/^[a-f0-9]{32}$/);
  const browser=await chromium.launch({headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1536,height:1050},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await inspect(page,base,dir,id);
    assert.deepEqual(errors,[]);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
