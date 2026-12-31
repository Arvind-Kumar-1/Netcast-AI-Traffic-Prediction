/** Rehearse the defense sequence on the actual release, with an isolated history. */
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import assert from 'node:assert/strict';
const {chromium}=createRequire(import.meta.url)('playwright-core');
const root=resolve(process.argv[2] || '..');
const dir=await mkdtemp(join(tmpdir(),'netcast-defense-'));
const proc=spawn(process.env.PYTHON || 'python',['run_demo.py','--port','0'],{
  cwd:root,windowsHide:true,env:{...process.env,TRAFFIC_DATABASE:join(dir,'history.sqlite3')}});
let browser;
try{
  const url=await new Promise((ok,fail)=>{
    const timer=setTimeout(()=>fail(Error('Server startup timed out')),90000);
    timer.unref();
    proc.on('error',fail);
    proc.on('exit',code=>fail(Error('API exit '+code)));
    proc.stderr.on('data',data=>{
      const match=String(data).match(/http:\/\/127\.0\.0\.1:\d+/);
      if(match){clearTimeout(timer);ok(match[0])}else process.stderr.write(data);
    });
  });
  browser=await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome'});
  const page=await browser.newPage({viewport:{width:1366,height:768},reducedMotion:'reduce'});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});
  await page.goto(url);
  const see=t=>page.getByText(t,{exact:true}).first().waitFor();
  const click=(name,role='button')=>page.getByRole(role,{name,exact:true}).click();
  await see('API connected'); await see('CESNET sample');
  assert.equal(await page.getByRole('link',{name:'API docs'}).getAttribute('href'),url+'/docs');
  const start=Date.now();
  const [r]=await Promise.all([page.waitForResponse(r=>r.url().endsWith('/v1/predict')),click('Generate forecast')]);
  const row=await r.json();
  assert.equal(r.status(),201);
  assert.equal(row.artifact_version,'cesnet-frozen-7769a5222d94');
  assert.equal(row.horizon_minutes,15);
  assert.ok(Math.abs(row.forecast_mbps-7438.634)<.005);
  assert.equal(Date.parse(row.target_time)-Date.parse(row.origin),900000);
  console.log('Forecast',row.origin,row.target_time,row.latest_mbps,row.forecast_mbps);
  await click('Show all 60 contributions');
  assert.equal(await page.locator('.explanation .contribution').count(),60);
  const e=row.explanation;
  const diff=Math.abs(e.persistence_mbps+e.tree_bias_mbps+Object.values(e.contributions_mbps).reduce((a,b)=>a+b,0)-row.forecast_mbps);
  assert.ok(diff<.02);
  console.log('60 SHAP terms, reconstruction error',diff);
  await click('Model comparison','link');await click('60 min');
  await see('652.40');await see('707.31');
  await click('CPU & memory');await see('0.2641');await see('4.9082');
  await page.getByLabel('Traffic level').selectOption('low');await see('531.77');
  assert.match(await page.locator('.global-ranks .contribution').first().innerText(),/59 min earlier/);
  console.log('One-hour accuracy, CPU and low-traffic SHAP passed');
  await click('Prediction history','link');await click('Inspect');
  const modal=page.getByRole('dialog');
  await modal.getByText(row.artifact_version).waitFor();
  const [dl]=await Promise.all([page.waitForEvent('download'),click('Download response')]);
  assert.deepEqual(JSON.parse(await readFile(await dl.path(),'utf8')),row);
  assert.deepEqual(errors,[]);
  console.log('History and export passed. Automated interaction time in seconds',(Date.now()-start)/1000);
  for(const h of [5,60]){
    const demo=await (await page.request.get(url+'/demo.json')).json();
    const resp=await page.request.post(url+'/v1/explain',{data:{...demo,horizon_minutes:h}});
    assert.equal(resp.status(),201);
    const f=await resp.json();
    assert.ok(Math.abs(f.forecast_mbps-(h===5?6691.52247:9487.19041))<.005);
    console.log(h,'minute replay passed');
  }
  console.log('REHEARSAL PASSED');
} finally {
  await browser?.close();
  if(proc.pid && proc.exitCode===null){const closed=once(proc,'exit');proc.kill();await closed}
  await rm(dir,{recursive:true,force:true,maxRetries:3});
}

