/** Verify real compact data in the local Studio and download its measured Python/notebook source. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const crypto=require('node:crypto');
const {chromium}=require('playwright');

async function main(){
  const [origin,output,archive]=process.argv.slice(2);
  const url=new URL(origin);
  assert(['localhost','127.0.0.1','[::1]'].includes(url.hostname));
  url.searchParams.set('workspace','legacy');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const data=[],errors=[];
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:920}});
      page.on('pageerror',error=>errors.push(error.message));
      await page.goto(url.href);
      await page.getByRole('button',{name:'Calibrated components',exact:true}).click();
      const lab=page.getByRole('region',{name:'Calibrated components',exact:true});
      await lab.getByRole('button',{name:'3D finite-width grating',exact:true}).click();
      const panel=lab.getByRole('region',{name:'Measured finite grating comparison'});
      await panel.getByText('Inspect nonuniform mesh controls',{exact:true}).click();
      const table=panel.getByRole('table',{name:'Compact rectilinear grating measurements'});
      await table.waitFor();
      const proof=(await (await page.request.get(new URL('/api/benchmarks/metric-gratings',url).href)).json()).compact;
      const rows=table.locator('tbody tr');
      assert.equal(await rows.count(),5);
      const signed=(real,imag)=>`${real.toFixed(4)} ${imag<0?'−':'+'} ${Math.abs(imag).toFixed(4)}i`;
      for(let i=0;i<proof.wavelength_um.length;i++){
        assert.deepEqual(await rows.nth(i).locator('th,td').allTextContents(),[
          String(Math.round(proof.wavelength_um[i]*1000)),(100*proof.guide_power[i]).toFixed(3)+'%',
          signed(proof.s11.real[i],proof.s11.imag[i]),signed(proof.s21.real[i],proof.s21.imag[i])]);
      }
      assert(await panel.getByRole('heading',{name:'Curved Ansys geometry'}).isVisible());
      const click=page.waitForEvent('download');
      await panel.getByRole('link',{name:'Download compact Python and notebook'}).click();
      const download=await click;
      assert.equal(download.suggestedFilename(),'compact-metric-grating-python-notebook.zip');
      await download.saveAs(archive+'.'+width);
      const bytes=await fs.readFile(archive+'.'+width);
      data.push({width,scientific_rows:5,signed_coefficients:10,archive_bytes:bytes.length,archive_sha256:crypto.createHash('sha256').update(bytes).digest('hex')});
      await page.close();
    }
  }finally{await browser.close();}
  assert.deepEqual(errors,[]);
  assert.equal(data[0].archive_sha256,data[1].archive_sha256);
  await fs.writeFile(output,JSON.stringify({views:data,browser_errors:errors},null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
