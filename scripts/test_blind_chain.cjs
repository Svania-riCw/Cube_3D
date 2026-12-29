// Test continuation and browser-only state against a single cumulative Cube.js sequence.
const {chromium}=require('../continuum/node_modules/playwright')
const {readFileSync}=require('node:fs'),{resolve}=require('node:path'),assert=require('node:assert/strict')
const [dir]=process.argv.slice(2)
const url=readFileSync(dir+'/.url','utf8').trim()
;(async()=>{
 const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader']})
 const p=await browser.newPage({viewport:{width:390,height:844}})
 const errors=[],posts=[]
 p.on('pageerror',e=>errors.push(e.message))
 p.on('request',r=>{if(r.method()==='POST')posts.push(new URL(r.url()).pathname)})
 p.setDefaultTimeout(30000)
 try{
  const info=p.waitForResponse(r=>r.url().endsWith('/check'))
  await p.goto(url)
  const {lastPassed}=await (await info).json()
  await p.waitForFunction(()=>document.querySelector('#connection').textContent.includes('已连接'))
  if(!await p.locator('#blind').evaluate(e=>e.open))await p.click('#blind summary')
  if(lastPassed){
   assert.equal(await p.locator('#checkFaces i').count(),27)
   assert.match(await p.innerText('#scramble'),/上次通过/)
  }
  const results=await p.evaluate(start=>{
   const el=id=>document.getElementById(id)
   const solved=new window.Cube().asString()
   const running=window.Cube.fromString(start||solved)
   let count=0
   for(let n=0;n<10;n++){
    el('scramble').click()
    const trial=JSON.parse(sessionStorage.getItem('cubeBlindChain'))
    if(!trial||trial.base!==running.asString()||trial.moves.length!==14)throw Error('Wrong start for round '+n)
    running.move(trial.moves.join(' '))
    // Skip directly to the last step to exercise the same completion callback.
    el('coachSteps').lastElementChild.click()
    el('coachNext').disabled=false
    el('coachNext').click()
    if(el('checkFaces').querySelectorAll('i').length!==27)throw Error('No preview')
    if(el('coach').open)throw Error('Still open')
    count++
   }
   return count
  },lastPassed)
  assert.equal(results,10)
  await p.reload()
  await p.waitForSelector('#resumeCoach:visible')
  assert.match(await p.textContent('#scramble'),/接着/)
  await p.click('#resumeCoach')
  await p.waitForSelector('#coachNext:enabled')
  assert.equal(await p.locator('[aria-current="step"]').getAttribute('aria-label').then(t=>t.startsWith('第 14 步')),true)
  await p.click('#coachClose')
  await p.click('#restartBlind')
  assert.ok(await p.evaluate(()=>JSON.parse(sessionStorage.getItem('cubeBlindChain')).base===new window.Cube().asString()))
  await p.click('#coachClose')
  await p.click('#forget')
  await p.reload()
  await p.waitForFunction(()=>document.querySelector('#connection').textContent.includes('已连接'))
  assert.ok(await p.locator('#checkFaces').isHidden())
  assert.deepEqual(errors,[])
  assert.ok(posts.every(x=>['/check','/trials'].includes(x)))
  console.log('10 consecutive starts, reload, last-step animation, restart, cancellation and privacy passed. Previous verified session available:',Boolean(lastPassed))
 }catch(e){console.error(errors,e.message.split('http')[0]);process.exitCode=1}
 finally{await browser.close()}
})()
