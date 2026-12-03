/** Exercise finite-height sections, both input planes, native fields, complex scattering and exports. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises');
const {chromium}=require('playwright');
async function main(){
 const [origin,receipt]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');
 const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
 try{
  const page=await browser.newPage({acceptDownloads:true});const errors=[],external=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
  const button=n=>page.getByRole('button',{name:n,exact:true});
  await page.goto(origin);await page.getByLabel('Project name',{exact:true}).fill('Finite-height vector check');
  await page.getByRole('combobox',{name:'Starting geometry',exact:true}).selectOption('vectorEme');
  await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();
  await button('Studies & results').click();
  await page.getByRole('combobox',{name:'Execution target',exact:true}).selectOption('cpu');
  await page.getByText('The solver accepts the finite sections and transverse boundaries.',{exact:true}).waitFor({timeout:90000});
  await button('Add study').click();
  const [response]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),button('Run full-vector expansion').click()]);
  assert(response.ok(),await response.text());const {id}=await response.json();
  const status=page.getByText(/^Run status · (completed|failed|interrupted|cancelled)$/);
  await status.waitFor({timeout:360000});assert.equal(await status.innerText(),'Run status · completed');
  const region=page.getByLabel('Full-vector scattering results');await region.getByLabel('Native vector-mode electric intensity').waitFor();
  await region.getByLabel('Field section').selectOption('1');await region.getByLabel('Incident channel').selectOption('2');
  await region.getByLabel('Position along section').selectOption('0.75');
  const link=region.getByRole('link',{name:'Download complex scattering and field data'});
  const [download]=await Promise.all([page.waitForEvent('download'),link.click()]);
  const raw=JSON.parse(await fs.readFile(await download.path()));
  assert.equal(raw.section,1);assert.equal(raw.input_channel,2);assert.equal(raw.x_um,15);
  assert.equal(raw.S_re[0].length,4);assert.equal(raw.S_im[0].length,4);assert(raw.power_rt[0][2][1]>0);
  assert(raw.electric_intensity.flat().every(x=>Number.isFinite(x)&&x>=0));assert(Math.max(...raw.electric_intensity.flat())>0);
  assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
  await fs.writeFile(receipt,JSON.stringify({job:id,physical_x_um:raw.x_um,mode_channels:4,field_grid:[raw.y_um.length,raw.z_um.length],
      right_input_power:raw.power_rt[0][2],native_qualification:raw.qualified,errors,external},null,2)+'\n');
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
