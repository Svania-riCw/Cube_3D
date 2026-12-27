import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {mkdirSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const out = resolve(process.env.CUBE_TEST_OUT || '.cube-local/atlas-test')
mkdirSync(out, {recursive:true})
const errors = []
const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
let p=await browser.newPage({viewport:{width:1440,height:900}}),engine=!!process.env.ONLINE
const log=(...a)=>console.log(...a),wait=t=>p.waitForTimeout(t),click=s=>p.locator(s).first().click(),tab=i=>click('#chapters button:nth-child('+i+')'),shot=async n=>{await wait(1050);await p.screenshot({path:resolve(out, n+'.jpg'),quality:96});log(n,await p.locator('#status').textContent())}
p.setDefaultTimeout(180000)
p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')log(m.text().slice(0,140))})
await p.goto(engine?(process.env.CUBE_URL||'http://127.0.0.1:18767/cube'):pathToFileURL(resolve(process.env.CUBE_FILE||'demo/CUBE.html')).href,{timeout:180000})
await p.waitForSelector('#enter',{timeout:180000})
const js=s=>p.evaluate(s=>document.querySelector(s).click(),s)

await p.addStyleTag({content:'body{animation:none}'})
await js('#chapters button:last-child')
const count=async n=>{let got=await p.locator('#library button').count();log('catalog',got);if(n!==got)throw Error('count '+got)}
await count(140)
await js('#real');await count(100)
for(const [k,n] of [['mvs',6],['laser',7],['inferred',87]]){
 await p.evaluate(k=>{let s=document.querySelector('#sourceKind');s.value=k;s.dispatchEvent(new Event('change'))},k);await count(n)
}
await js('#classic');await count(100)
await wait(900)
await js('#chosen');await count(6)
await p.hover('#library button:nth-child(2)');await shot('map')
await p.waitForFunction(()=>document.getElementById('tooltip').innerText.includes('泰姬陵') && document.querySelector('#tooltip img')?.naturalWidth > 0)
await js('#send');await p.waitForSelector('#reuse');await shot('world')
await js('#faces button:nth-child(3)');await shot('taj')
await js('#faces button:first-child')
const d=p.waitForEvent('download');await js('#export')
await (await d).saveAs(resolve(out, 'tour.glb'));log('exported')
await p.addStyleTag({content:'#orbit{width:310px!important;height:310px!important}#after{display:none}'})
await p.evaluate(()=>{document.querySelector('#speed').value='4';document.querySelector('#reuse').click()})
await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('均已复原'));log('classic PASS')
await js('#advance');await js('#clear')
for(const i of [2,13,54,69,112,134])await js('#library [data-id="'+i+'"]')
await js('#send');await p.waitForSelector('#reuse');await js('#reuse')
await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('均已复原'));log('mixed PASS')
await js('#advance');await p.setViewportSize({width:390,height:844});await shot('small')
assert.deepEqual(errors, [])
}finally{await browser.close()}
