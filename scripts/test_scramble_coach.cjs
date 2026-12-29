// Test the live page without accessing the camera or sending any trial data.
const {chromium}=require('../continuum/node_modules/playwright')
const fs=require('node:fs'), {resolve}=require('node:path'), assert=require('node:assert/strict')
const [dir,output]=process.argv.slice(2)
const url=fs.readFileSync(dir+'/.url','utf8').trim()
;(async()=>{
 const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage','--use-angle=swiftshader','--enable-unsafe-swiftshader']})
 const p=await browser.newPage({viewport:{width:1380,height:950}})
 const errors=[],posted=[]
 p.on('pageerror',e=>errors.push(e.message))
 p.on('request',r=>{if(r.method()==='POST')posted.push(new URL(r.url()).pathname)})
 p.setDefaultTimeout(25000)
 try{
  await p.goto(url)
  await p.waitForSelector('#blind')
  await p.waitForFunction(()=>document.getElementById('connection').textContent.includes('已连接'))
  if(!await p.locator('#blind').evaluate(e=>e.open))await p.click('#blind summary')
  await p.click('#forget')
  async function generate(moves){
   await p.evaluate(moves=>{
    const orig=Math.random, digits=[]
    for(const m of moves)digits.push(('URFDLB'.indexOf(m[0])+.3)/6,(['',"'","2"].indexOf(m.slice(1))+.3)/3)
    Math.random=()=>digits.length?digits.shift():orig()
    try{document.getElementById('scramble').click()}finally{Math.random=orig}
   },moves)
   await p.waitForSelector('#coach[open]')
   assert.equal(await p.locator('#coachSteps button').count(),14)
   assert.equal((await p.locator('#challenge').textContent()).split(/\s+/).join(' '),moves.join(' '))
  }
  const seq="R U F' D L2 B R' U' D' L B' R2 F U2".split(' ')
  await generate(seq)
  await p.waitForSelector('#coachNext:enabled')
  await p.locator('#coach').screenshot({path:output+'/coach.png'})
  await p.click('#coachReplay')
  await p.waitForSelector('#coachNext:enabled')
  await p.click('#coachNext')
  await p.click('#coachPrev')
  await p.waitForSelector('#coachNext:enabled')
  assert.equal(await p.textContent('#coachMove'),'R')
  for(const m of seq){
   await p.waitForSelector('#coachNext:enabled')
   assert.equal(await p.textContent('#coachMove'),m)
   await p.click('#coachNext')
  }
  await p.waitForSelector('#coach:not([open])',{state:'attached'})
  await p.click('#resumeCoach')
  await p.waitForSelector('#coachNext:enabled')
  assert.equal(await p.textContent('#coachMove'),'U2')
  await p.keyboard.press('Escape')
  await p.setViewportSize({width:390,height:844})
  await generate("B2 F2 D2 L' U2 R' D L F B D2 U' R2 F'".split(' '))
  for(let i=0;i<4;i++){
   await p.waitForSelector('#coachNext:enabled')
   if(i===0)await p.locator('#coach').screenshot({path:output+'/mobile.png'})
   assert.ok(await p.evaluate(()=>{const d=document.querySelector('#coach');return d.scrollWidth<=d.clientWidth}))
   await p.click('#coachNext')
  }
  await p.click('#coachClose')
  await p.click('#forget')
  assert.equal(await p.textContent('#challenge'),'')
  assert.ok(await p.locator('#resumeCoach').isHidden())
  assert.deepEqual(errors,[])
  assert.ok(posted.every(x=>['/check','/trials'].includes(x)))
  console.log('18 notations, 14-step sequence, replay, navigation, mobile sizing and request isolation passed')
 }catch(e){
  console.log(errors,await p.locator('#coachNote').textContent(),await p.locator('#coachMove').textContent())
  console.error(e.message.split('http')[0]);process.exitCode=1
 }finally{await browser.close()}
})()
