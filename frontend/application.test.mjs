/** Regression test for the built React app and real API using isolated local storage. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { preview } from 'vite';

const { chromium } = createRequire(import.meta.url)('playwright-core');
const dir = await mkdtemp(join(tmpdir(), 'netcast-qa-'));
const out = '../reports/application';
await mkdir(out, {recursive:true});
const api = spawn(process.env.PYTHON || 'python', ['-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','0'], {
  cwd:'..', windowsHide:true, env:{...process.env, TRAFFIC_DATABASE:join(dir,'qa.sqlite3')}
});
let browser, web;
try {
  const target = await new Promise((resolve,reject) => {
    const timer = setTimeout(()=>reject(Error('API startup timeout')),90000);
    timer.unref();
    api.on('error',reject);
    api.on('exit',code=>reject(Error('API exited '+code)));
    api.stderr.on('data',data=>{
      const url = String(data).match(/http:\/\/127\.0\.0\.1:\d+/);
      if (url) { clearTimeout(timer); resolve(url[0]); }
      else process.stderr.write(data);
    });
  });
  web = await preview({configFile:false,preview:{host:'127.0.0.1',port:0,proxy:{'/v1':target,'/health':target}}});
  const url = 'http://127.0.0.1:'+web.httpServer.address().port;
  browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome', headless:true});
  console.log('Browser',browser.version());
  const page = await browser.newPage({viewport:{width:1440,height:960}, reducedMotion:'reduce'});
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('console',m=>{if(m.type()==='error') errors.push([m.location().url,m.text()])});
  const button = name=>page.getByRole('button',{name,exact:true});
  const nav = name=>page.getByRole('link',{name,exact:true}).click();
  const visible = text=>page.getByText(text,{exact:true}).first().waitFor();
  const shot = async name=>{
    if (name !== 'history-detail') await page.evaluate(()=>window.scrollTo(0,0));
    await page.evaluate(()=>document.fonts.ready);
    await page.screenshot({path:out+'/'+name+'.png',fullPage:true,animations:'disabled'});
    const excess=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
    console.log(name,'overflow',excess);
    assert.ok(excess<=1,name+' horizontal overflow');
  };
  const download = async name=>{
    const [d]=await Promise.all([page.waitForEvent('download'),button(name).click()]);
    return JSON.parse(await readFile(await d.path(),'utf8'));
  };
  const predict = async h=>{
    const [res]=await Promise.all([page.waitForResponse(r=>r.url().endsWith('/v1/predict')),button('Generate forecast').click()]);
    assert.equal(res.status(),201);
    const data=await res.json();
    assert.equal(data.horizon_minutes,h);
    assert.match(data.artifact_version,/^cesnet-frozen-/);
    const e=data.explanation, terms=Object.values(e.contributions_mbps);
    assert.equal(terms.length,60);
    assert.ok(Math.abs(e.persistence_mbps+e.tree_bias_mbps+terms.reduce((a,b)=>a+b,0)-data.forecast_mbps)<.02);
    await button('Generate forecast').waitFor();
    await button('Show all 60 contributions').waitFor();
    console.log('Forecast',h,data.forecast_mbps);
    return data;
  };
  await page.goto(url);
  await visible('API connected');
  await visible('CESNET sample');
  const first=await predict(15);
  await shot('forecast');
  assert.deepEqual(await download('Export prediction'),first);
  await button('Show all 60 contributions').click();
  assert.equal(await page.locator('.explanation .contribution').count(),60);
  await nav('Model comparison');
  await visible('Final test');
  for (const [h,mae] of [[5,'300.27'],[15,'384.08'],[60,'652.40']]) {
    await button(h+' min').click();
    await visible(mae);
    assert.equal(await page.locator('tbody tr').count(),10);
  }
  await page.getByLabel('Traffic level').selectOption('low');
  await visible('531.77');
  assert.match(await page.locator('.global-ranks .contribution').first().innerText(),/59 min earlier/);
  await button('Show all 60 readings').click();
  assert.equal(await page.locator('.global-ranks .contribution').count(),60);
  await button('Show top six').click();
  await shot('accuracy');
  await button('CPU & memory').click();
  await visible('0.2641');
  await shot('efficiency');
  assert.equal((await download('Export 60 min results')).horizon_minutes,60);
  await button('Use XGBoost · 60 min').click();
  await predict(60);
  await page.setViewportSize({width:390,height:844});
  await shot('mobile-forecast');
  await page.getByLabel('Upload traffic CSV or JSON').setInputFiles('public/sample.csv');
  await visible('sample.csv');
  await button('5 min').click();
  await predict(5);
  await page.getByLabel('Upload traffic CSV or JSON').setInputFiles({name:'bad.csv',mimeType:'text/csv',buffer:Buffer.from('timestamp,mbps\n')});
  await page.getByRole('alert').waitFor();
  await button('Dismiss error').click();
  await page.getByLabel('Upload traffic CSV or JSON').setInputFiles('public/demo.json');
  await visible('demo.json');
  await button('15 min').click();
  await button('Compare available models').click();
  await page.locator('.comparison-results tbody tr').nth(8).waitFor({timeout:60000});
  await button('Generate forecast').waitFor();
  await nav('Prediction history');
  await button('Inspect').first().waitFor();
  await shot('mobile-history');
  assert.ok(await button('Inspect').first().evaluate(el=>el.getBoundingClientRect().right<=innerWidth));
  await button('Next').click();
  await page.getByText('11–12 of 12').waitFor();
  await button('Inspect').first().click();
  await page.getByRole('dialog').getByText('Show all 60 contributions').waitFor();
  await page.screenshot({path:out+'/history-detail.png',animations:'disabled'});
  assert.ok(await page.getByRole('dialog').evaluate(el=>el.scrollWidth<=el.clientWidth));
  await page.keyboard.press('Escape');
  await page.getByRole('dialog').waitFor({state:'hidden'});
  await nav('Model comparison');
  await visible('Final test');
  await shot('mobile-benchmark');
  await page.setViewportSize({width:360,height:800});
  await button('CPU & memory').click();
  const table = page.getByRole('region',{name:'Benchmark metrics'});
  await table.evaluate(el=>{el.scrollLeft=el.scrollWidth});
  await shot('mobile-cost');
  await page.setViewportSize({width:1024,height:768});
  await nav('Forecast workspace');
  await page.locator('#model').selectOption('gru');
  assert.ok(await button('60 min').isDisabled());
  assert.ok(await page.getByRole('checkbox').isDisabled());
  await page.locator('#model').selectOption('xgboost');
  await page.getByRole('checkbox').uncheck();
  await button('Generate forecast').click();
  await button('Export prediction').waitFor();
  assert.equal((await download('Export prediction')).explanation,null);
  await shot('tablet');
  await nav('Prediction history');
  await button('Inspect').first().waitFor();
  await shot('history');
  assert.deepEqual(errors,[]);
  await page.route('**/health',route=>route.fulfill({status:503,json:{detail:'Offline test'}}));
  await page.goto(url+'/#models');
  await page.reload();
  await visible('API offline');
  await page.getByText(/Saved snapshot/).waitFor();
  assert.ok(await button('Use XGBoost · 15 min').isDisabled());
  await page.unroute('**/health');
  await button('Refresh API and history').click();
  await visible('API connected');
  await page.getByText(/Recorded results/).waitFor();
  assert.ok(await button('Use XGBoost · 15 min').isEnabled());
  console.log('All browser checks passed');
} finally {
  await browser?.close();
  web?.httpServer.closeAllConnections();
  web?.httpServer.close();
  if(api.exitCode===null && api.pid) { const closed=once(api,'exit'); api.kill(); await closed; }
  await rm(dir,{recursive:true,force:true,maxRetries:3});
}
