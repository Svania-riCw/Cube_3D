import {chromium} from 'playwright'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {existsSync,mkdirSync} from 'node:fs'
import Cube from 'cubejs'
const chrome=process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium')
const b=await chromium.launch({executablePath:existsSync(chrome)?chrome:undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
const dest=process.env.OUT||'/tmp/cubepass'
mkdirSync(dest,{recursive:true})
const online=process.env.ENGINE
const p=await b.newPage({viewport:{width:1280,height:720}}),errors=[]
p.on('pageerror',e=>{errors.push(e.message);console.log('ERROR',e.message.slice(0,140))})
p.setDefaultTimeout(120000)
async function shot(n){
 await p.waitForTimeout(850)
 await p.screenshot({path:dest+'/'+n+'.jpg',quality:94})
}
const press=sel=>p.evaluate(s=>{const b=document.querySelector(s);if(!b||b.disabled||!b.getClientRects().length)throw Error('Inactive '+s);b.click()},sel),tab=i=>press('#chapters button:nth-child('+i+')')
const log=(...a)=>console.log(...a)
const current=()=>p.evaluate(()=>document.querySelector('#scanner').contentWindow.scanState())
try{
 await p.goto(online||'file://'+resolve('demo/CUBE.html'));await p.waitForSelector('#enter');await press('#enter')
 await p.waitForFunction(()=>document.querySelector('#scanner').contentWindow.scanState)
 const f=p.frameLocator('#scanner')
 assert.equal(await f.locator('#btn-ar-coach').count(),0)
 await shot(online?'service':'local')
 await press('#quick');let expected=await current()
 assert.equal(expected.length,54)
 if(!online){
  await f.locator('#btn-reset-empty').click()
  await f.locator('#imageLocal').setInputFiles('datasets/cube_pose/images/val/cube_00001.jpg')
  await f.locator('#localHint').filter({hasText:'四角置信度'}).waitFor()
  log(await f.locator('#localHint').textContent())
  await shot('detector')
  await f.locator('#collect').click()
  assert.equal((await current()).replaceAll('?','').length,14)
  await f.locator('#btn-reset-empty').click()
  for(let i=0;i<6;i++){
   const data=await p.evaluate(a=>{
    let c=document.createElement('canvas');c.width=c.height=600
    let g=c.getContext('2d');g.fillStyle='#303030';g.fillRect(0,0,600,600)
    ;[...a].forEach((x,j)=>{g.fillStyle=['#f8fafc','#dc2626','#16a34a','#facc15','#f97316','#2563eb']['URFDLB'.indexOf(x)];g.fillRect(144+j%3*104,144+Math.floor(j/3)*104,104,104)})
    return c.toDataURL().split(',')[1]
   },expected.slice(i*9,i*9+9))
   await f.locator('#imageLocal').setInputFiles({name:'face.png',mimeType:'image/png',buffer:Buffer.from(data,'base64')})
   await f.locator('#localHint').filter({hasText:/顺时针|置信度/}).waitFor()
   await f.locator('#collect').click()
  }
  assert.equal(await current(),expected);log('six image inputs match',expected)
 }
 await press('#bring');await p.waitForSelector('#moves button')
 let route=await p.locator('#moves button').allTextContents()
 assert.ok(Cube.fromString(expected).move(route.join(' ')).isSolved());log('verified solution',route.length)
 await shot(online?'solution-server':'solution-local')
 await press('#next');await press('#prev')
 await p.selectOption('#speed','4')
 await press('#start')
 await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('已复原'))
 assert.equal(await current(),expected)
 if(online){
  await press('#brand');await p.waitForSelector('#enter');await press('#enter')
  await f.locator('#btn-method-toggle').click();await p.waitForTimeout(500)
  await press('#bring');await p.waitForSelector('#moves button')
  const second=await p.locator('#moves button').allTextContents()
  assert.ok(Cube.fromString(expected).move(second.join(' ')).isSolved())
  log('other method verified',second.length)
 }else{
  await press('#advance');await p.waitForSelector('[data-theme=bridge].sel');await press('#solve')
  await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('均已复原'))
  log('carried into picture solver')
  await press('#advance');await shot('compact')
  await p.waitForSelector('[data-theme=bridge].sel');await press('#advance')
  await p.waitForSelector('[data-view=photo].sel')
  await press('[data-view=fly]');await p.waitForSelector('[data-view=cube].sel');await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('6 处实景重建'))
  await shot('after-flight')
  await tab(6);assert.equal(await p.locator('#library button').count(),147)
  await p.fill('#search','玉皇阁');assert.equal(await p.locator('#library button').count(),1)
  await press('#example')
  await p.setViewportSize({width:390,height:844});await shot('small-map')
 }
 assert.deepEqual(errors,[]);log('PASS')
}finally{await b.close()}
