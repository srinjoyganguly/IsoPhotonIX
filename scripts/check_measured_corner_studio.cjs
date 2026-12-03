/** Verify the measured die preset actually builds the displayed and downloadable geometry. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main(){
  const [origin,output]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const checked=[];
    for (const [die,base,height] of [['center',469.34,211.58],['edge',463.88,212.86]]){
      const page=await browser.newPage({acceptDownloads:true});
      await page.goto(origin);
      const combo=name=>page.getByRole('combobox',{name,exact:true});
      const button=name=>page.getByRole('button',{name,exact:true});
      await page.getByLabel('Project name',{exact:true}).fill('Measured '+die+' die');
      await combo('Starting geometry').selectOption('etched');
      await combo('Starting process').selectOption(die);
      await page.getByText(new RegExp('base width '+base)).waitFor();
      assert.equal(await combo('Execution target').inputValue(),'');
      await combo('Execution target').selectOption('meep/cpu');
      await button('Preview fabricated geometry').click();
      const [download]=await Promise.all([page.waitForEvent('download'),button('Download fabrication record').click()]);
      const record=JSON.parse(await fs.readFile(await download.path()));
      assert.equal(record.starting_measurement.optically_extracted_mean_base_width_nm,base);
      assert.equal(record.starting_measurement.optically_extracted_mean_height_nm,height);
      assert(Math.abs(record.report.rails[0].base_width_um-base/1000)<1e-12);
      await button('Create project').click();
      await page.locator('.geometry-3d-host canvas').waitFor();
      checked.push({die,width_nm:base,height_nm:height,top_width_nm:1000*record.report.rails[0].top_width_um});
      await page.close();
    }
    await fs.writeFile(output,JSON.stringify(checked,null,2)+'\n');
  } finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
