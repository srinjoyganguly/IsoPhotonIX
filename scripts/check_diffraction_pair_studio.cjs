/** Select real signed outputs from two saved TE methods using a hidden installed Studio. */
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict'),{chromium}=require('playwright');
async function main(){
  const [origin,source,fdfdId,out,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const project=JSON.parse(await fs.readFile(source));await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:930},acceptDownloads:true});
    const problems=[],external=[],requests=[];
    page.on('pageerror',e=>problems.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())){const u=new URL(r.url());if(u.origin!==origin)external.push(u.origin);requests.push([r.method(),u.pathname,u.search]);}});
    const b=n=>page.getByRole('button',{name:n,exact:true}),s=n=>page.getByRole('combobox',{name:n,exact:true});
    const json=async r=>{assert.ok(r.ok(),await r.text());return r.json();};
    await page.goto(origin);await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'cell.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
    await b('Studies & results').click();
    await page.locator('.study-link').filter({hasText:project.studies[0].name}).click();
    let fourier;
    if(process.env.ISOPHOTONIX_PAIR_FOURIER_JOB){
      fourier=process.env.ISOPHOTONIX_PAIR_FOURIER_JOB;await s('Saved runs').selectOption(fourier);
    }else{
      const reply=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
      await b('Run diffraction study').click();fourier=(await json(await reply)).id;
      await fs.writeFile(path.join(out,'fourier-id.txt'),fourier+'\n');
    }
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:90000});
    await page.getByText('Compare saved diffraction runs',{exact:true}).click();
    const other=s('Companion diffraction run'),button=b('Compare signed orders');
    assert(await button.isDisabled());await other.selectOption('manual');await page.getByLabel('Companion run ID',{exact:true}).fill('0'.repeat(32));
    await button.click();await page.getByRole('alert').filter({hasText:'Run not found'}).waitFor();
    await other.selectOption(fdfdId);
    const pairReply=page.waitForResponse(r=>new URL(r.url()).pathname==='/api/analysis/diffraction-pair');
    await button.click();const report=await json(await pairReply);
    await page.getByLabel('Paired signed diffraction measurements').waitFor();
    await s('Comparison wavelength').selectOption(String(report.samples.findIndex(r=>r.wavelength_um===1.55)));
    await s('Compared order').selectOption('-1');await s('Compared output').selectOption('t');
    const r=report.samples.find(r=>r.wavelength_um===1.55).orders.find(v=>v.order===-1).t;
    assert.equal(r.status,'resolved');
    assert(Math.abs(Number(await page.locator('[data-pair-number=power]').innerText())-r.power_delta)<1e-8);
    assert(Math.abs(Number(await page.locator('[data-pair-number=phase]').innerText())-r.phase_delta_rad)<1e-8);
    const special=report.samples.find(r=>r.wavelength_um===1.55).orders.find(o=>o.t.status==='missing-order');
    assert(special);await s('Compared order').selectOption(String(special.order));await page.getByText(/Only one run retained this signed order/).waitFor();
    assert.equal(await page.locator('[data-pair-number=phase]').innerText(),'—');await s('Compared order').selectOption('-1');
    const pixels=[];
    for(const width of [1440,320]){
      await page.setViewportSize({width,height:width===320?730:930});
      const docWidth=await page.evaluate(()=>document.documentElement.scrollWidth);assert(docWidth<=width+1);
      assert(await page.getByRole('button',{name:'Export comparison JSON'}).isVisible());pixels.push({width,doc_width:docWidth});
    }
    const [dl]=await Promise.all([page.waitForEvent('download'),b('Export comparison JSON').click()]);
    const raw=await fs.readFile(await dl.path());assert.deepEqual(JSON.parse(raw),report);await fs.writeFile(path.join(out,'comparison.json'),raw);
    await page.locator('.study-link').filter({hasText:project.studies.find(v=>v.settings.study_type==='periodic-fdfd').name}).click();
    await s('Saved runs').selectOption(fdfdId);await page.getByText('Run status · completed',{exact:true}).waitFor();
    await page.getByText('Compare saved diffraction runs',{exact:true}).click();await s('Companion diffraction run').selectOption(fourier);
    const reverse=page.waitForResponse(r=>new URL(r.url()).pathname==='/api/analysis/diffraction-pair');await button.click();
    assert.deepEqual(await json(await reverse),report);assert.deepEqual(problems,[]);assert.deepEqual(external,[]);
    assert(!requests.some(r=>r[2].includes('gpu')));const submissions=requests.filter(r=>r[0]==='POST'&&r[1].endsWith('/jobs')).length;
    assert.equal(submissions,process.env.ISOPHOTONIX_PAIR_FOURIER_JOB?0:1);
    await fs.writeFile(receipt,JSON.stringify({procedure:'scripts/check_diffraction_pair_studio.cjs',fourier_job:fourier,fdfd_job:fdfdId,
      source_sha256:{fourier:report.fourier.array_sha256,fdfd:report.fdfd.array_sha256},native_wavelengths_um:report.samples.map(v=>v.wavelength_um),
      selected:{wavelength_um:1.55,order:-1,side:'transmitted',...r},missing_order_held_out:special.order,
      missing_id_rejected:true,comparison_identical_from_either_input:true,downloaded_json_matches_api:true,
      additional_solver_submissions:submissions,screens:pixels,external_requests:0,unhandled_errors:0},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
