/** Reproduce a registered tooth spectrum through the real editor, native job, fields and exports. */
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main() {
  const [origin, proofPath, receiptPath, bundlePath] = process.argv.slice(2);
  assert.ok(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const proof = JSON.parse(await fs.readFile(proofPath));
  const hash = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
  const browser = await chromium.launch({headless:true, channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true});
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    const button = name => page.getByRole('button',{name,exact:true});
    const combo = name => page.getByRole('combobox',{name,exact:true});
    const download = async link => {
      const [transfer] = await Promise.all([page.waitForEvent('download'), link.click()]);
      return fs.readFile(await transfer.path());
    };
    await page.goto(origin);
    await page.getByLabel('Project name',{exact:true}).fill('Straight tooth verification');
    await combo('Starting geometry').selectOption('straight-tooth');
    const target = combo('Diffraction execution target');
    await target.waitFor();
    assert.equal(await target.inputValue(),'');
    assert.ok(await button('Create project').isDisabled());
    await target.selectOption('cpu');
    await page.getByText(/Available locally ·/).waitFor();
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    const project = JSON.parse(await download(button('Save project file')));
    assert.deepEqual(project.geometry.objects.map(s=>s.name),
      ['Top oxide','Patterned silicon tooth','Residual silicon film','Buried oxide']);
    assert.equal(project.studies[0].settings.device,'cpu');
    await button('Studies & results').click();
    await page.getByLabel('Periodic geometry check').waitFor();
    const submission = page.waitForResponse(r=>r.request().method()==='POST' && new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run diffraction study').click();
    const res = await submission;
    assert.ok(res.ok(),await res.text());
    const job = (await res.json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:180000});
    const panel = page.getByLabel('Measured diffraction orders and fields');
    await panel.waitFor();
    const response = await page.request.get(new URL('/api/jobs/'+job+'/periodic',origin).toString());
    assert.ok(response.ok(),await response.text());
    const data = await response.json();
    assert.equal(data.metadata.actual_device,'CPU / NumPy');
    assert.equal(data.samples.length,41);
    let largest = 0;
    for (const [i,sample] of data.samples.entries()) {
      assert.ok(sample.valid);
      assert.ok(Math.abs(sample.wavelength_um-proof.wavelength_um[i])<=1e-14);
      await combo('Diffraction wavelength').selectOption(String(i));
      for (const [label,value,expected] of [['Total reflected power',sample.R,proof.continuous['25'].R_T[i][0]],
                                            ['Total transmitted power',sample.T,proof.continuous['25'].R_T[i][1]]]) {
        assert.equal(Number(await panel.locator('[data-diffraction-total="'+label+'"]').getAttribute('data-value')),value);
        largest = Math.max(largest,Math.abs(value-expected));
      }
    }
    assert.ok(largest<1e-8);
    const field = data.field;
    assert.equal(field.component,'Ey');
    assert.equal(field.wavelength_um,1.55);
    const center = [Math.floor(field.x_um.length/2),Math.floor(field.depth_um.length/2)];
    const values = {};
    for (const [key,a] of [['real',field.electric_real],['imag',field.electric_imag],['epsilon',field.epsilon]]) {
      await combo('Map quantity').selectOption(key);
      for (const [label,v] of [['Lateral field sample',center[0]],['Depth field sample',center[1]]])
        await page.getByLabel(label,{exact:true}).fill(String(v));
      values[key] = Number(await panel.locator('[data-field-value]').getAttribute('data-field-value'));
      assert.equal(values[key],a[center[1]][center[0]]);
    }
    const native = await download(button('Export diffraction data JSON'));
    assert.deepEqual(JSON.parse(native),data);
    const zip = await download(page.getByRole('link',{name:'Download run Python + notebook'}));
    assert.equal(zip.subarray(0,2).toString(),'PK');
    await fs.writeFile(bundlePath,zip);
    await page.setViewportSize({width:390,height:850});
    const bounds = await panel.boundingBox();
    assert.ok(bounds.x>=-1 && bounds.x+bounds.width<=391,JSON.stringify(bounds));
    assert.deepEqual(errors,[]);
    const audit = {schema:'isophotonix-tooth-periodic-studio-v1',job_id:job,explicit_cpu_target:true,actual_device:data.metadata.actual_device,
      wavelengths_verified:41,max_power_error_vs_qualified_reference:largest,field_component:field.component,field_wavelength_um:field.wavelength_um,
      field_xy_coordinates:{x_um:field.x_um[center[0]],depth_um:field.depth_um[center[1]]},field_values:values,
      native_json_sha256:hash(native),completed_python_notebook_zip_sha256:hash(zip),viewports:[1440,390],page_errors:errors};
    await fs.writeFile(receiptPath,JSON.stringify(audit,null,2)+'\n');
    console.log(JSON.stringify(audit));
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
