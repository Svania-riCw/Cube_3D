// Run against a disposable capture folder using the local camera fixture.
const {chromium}=require('../continuum/node_modules/playwright')
const {readFileSync,statSync}=require('node:fs'), {resolve}=require('node:path'),assert=require('node:assert/strict')
const [dir,source,reference]=process.argv.slice(2)
assert.ok(!resolve(dir).endsWith('/.cube-local/cv3/live'))
const url=readFileSync(dir+'/.url','utf8').trim()
const expected=JSON.parse(readFileSync(reference)).state
;(async()=>{
 const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream','--use-file-for-fake-video-capture='+resolve(source)]})
 const page=await browser.newPage({viewport:{width:1400,height:970}})
 page.setDefaultTimeout(90000)
 const failures=[],results=[]
 page.on('pageerror',e=>failures.push(e.message))
 page.on('request',req=>{
  if(req.url().endsWith('/trial')){
   const payload=JSON.parse(req.postData())
   assert.ok(!('truth' in payload || 'scramble' in payload || 'state' in payload))
  }
 })
 page.on('response',async res=>{
  if(res.url().endsWith('/trial'))results.push((await res.json()).trial)
 })
 try{
  await page.goto(url)
  await page.waitForSelector('#camera:enabled')
  await page.click('#camera')
  await page.waitForFunction(()=>document.getElementById('connection').textContent.includes('已连接'))
  if(!await page.locator('#blind').evaluate(e=>e.open))await page.click('#blind summary')
  await page.click('#forget')
  await page.selectOption('#scenario','tilt')
  for(const type of ['incomplete','wrong','correct']){
   // Test the scoring UI against a known reference without sending it to the scanner.
   await page.evaluate(ref=>{
    const orig=window.Cube.prototype.asString
    if(ref) window.Cube.prototype.asString=()=>ref
    const restart=document.querySelector('#restartBlind')
    if(restart.hidden)document.querySelector('#scramble').click()
    else restart.click()
    window.Cube.prototype.asString=orig
   },type==='correct'?expected:null)
   await page.click('#coachClose')
   await page.locator('#auto').setChecked(type!=='incomplete')
   await page.click('#record')
   await page.waitForSelector('#record.live')
   if(type==='incomplete'){await page.waitForTimeout(1200);await page.click('#record')}
   await page.waitForSelector('#record:not(.live):enabled')
   const row=results.at(-1)
   assert.equal(row?.result,type)
   assert.equal(row.scenario,'tilt')
   console.log(type,row.matches,row.first,row.reason)
  }
  assert.match(await page.textContent('#scramble'), /接着打乱/)
  await page.click('#scramble')
  assert.equal(await page.evaluate(()=>JSON.parse(sessionStorage.getItem('cubeBlindChain')).base),expected)
  await page.click('#coachClose')
  await page.reload()
  await page.waitForSelector('#trialList table')
  const [exported]=await Promise.all([page.waitForEvent('download'),page.click('#export')])
  const history=JSON.parse(readFileSync(await exported.path()))
  assert.equal(history[0].matches,54)
  assert.equal(history[0].replay,true)
  assert.equal(history[2].result,'incomplete')
  const [video]=await Promise.all([page.waitForEvent('download'),page.locator('#trialList button').first().click()])
  assert.equal(statSync(await video.path()).size,statSync(dir+'/'+history[0].name).size)
  assert.deepEqual(failures,[])
  console.log('Saved trials, refresh, export, authenticated recording download passed')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
