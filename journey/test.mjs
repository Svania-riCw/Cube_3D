import {chromium} from 'playwright'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
const b=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 const p=await b.newPage({viewport:{width:1440,height:900},acceptDownloads:true})
 let errors=[]
 p.on('pageerror',e=>{console.log('ERR',e.message.slice(0,180));errors.push(e.message)})
 p.on('console',m=>{if(m.type()==='error'||m.type()==='warning')console.log(m.type(),m.text().slice(0,160))})
 p.on('request',r=>{if(r.url().startsWith('http'))console.log('net',r.url().slice(0,100))})
 p.setDefaultTimeout(260000)
 const click=s=>p.locator(s).first().click(),go=x=>click('nav [data-go='+x+']'),shot=async n=>{await p.screenshot({timeout:240000,path:'/tmp/fc/'+n+'.jpg',quality:90,type:'jpeg'});console.log(n)},lab=async i=>{await click('#modes button:nth-child('+i+')')}
 const wait=(s,t)=>p.waitForFunction(([s,t])=>document.querySelector(s).textContent.includes(t),[s,t])
 await p.goto('file://'+resolve('demo/World_in_a_Cube.html'))
 await p.waitForSelector('#loading',{state:'hidden'})
 console.log('started')
 await shot('cover');await click('#play');await wait('#clock','00:0');await p.waitForTimeout(1520);console.log('sound',await p.textContent('#clock'),await p.textContent('#play'))
 await click('#chap button:nth-child(7)');await click('#play');await shot('arch')
 await go('lab');await shot('model')
 for(let i of [6,2,4,5,1]){
  await lab(i);await click('#scramble');await click('#solve');await p.waitForFunction(()=>!document.querySelector('#solve').disabled)
  console.log('solver',i,await p.textContent('#results'),await p.textContent('#movelist'))
  assert.ok((await p.textContent('#movelist')).length);if(i===6){await wait('#results','归位');await shot('posters')}
 }
 await go('cam');await shot('hand-test')
 for(let n of ['triface','pose']){
  if(n==='pose')await click('#scanMode')
  await p.setInputFiles('#upload',n==='pose'?'datasets/cube_pose/images/val/cube_00001.jpg':'datasets/cube_triface/images/val/tri_00000.jpg');await p.waitForTimeout(500)
  await p.waitForFunction(()=>!document.querySelector('#readout').textContent.includes('载入角点模型'))
  assert.match(await p.textContent('#readout'),/自动定位/);console.log('detect',n,await p.textContent('#readout'),await p.textContent('#notice'));await shot('cam'+n)
 }
 await click('#capture');console.log('capture',await p.textContent('#notice'))
 await click('#sample');await click('#solveScan');await p.waitForFunction(()=>!document.querySelector('#solveScan').disabled)
 await shot('guide-shot');assert.ok(await p.isVisible('#guideLab'));console.log('solver scan',await p.textContent('#notice'));if(await p.isVisible('#guideLab')){await click('#guideNext');await click('#guideLab');await shot('scanned')}
 await go('atlas');const f=p.frameLocator('#atlasFrame');await f.locator('#library button').first().waitFor()
 console.log('locations',await f.locator('#library button').count());await shot('map')
 for(let k of [0,2,7,21,28,77])await f.locator('#library button').nth(k).click()
 await f.locator('#send').click();await f.locator('#save').waitFor();await p.waitForTimeout(2000);console.log('selection',await p.textContent('#where'),await f.locator('#stageNote').textContent());await shot('letter')
 let letter=p.waitForEvent('download');await f.locator('#save').click();await (await letter).saveAs('/tmp/fc/saved.png')
 await click('#myEnd');await p.waitForTimeout(700);await click('#play')
 for(let t of [67.9,79.8,87.4]){
  await p.evaluate(t=>{let s=document.querySelector('#timeline');s.value=t;s.dispatchEvent(new Event('input'))},t)
  await shot('ending'+t)
 }
 await go('atlas');await click('#routeLab');await shot('chosen');await click('#solve');await p.waitForFunction(()=>!document.querySelector('#solve').disabled)
 assert.ok((await p.textContent('#movelist')).length);console.log('chosen solver',await p.textContent('#results'))
 await p.setViewportSize({width:390,height:844});await shot('mobile');await go('story');await shot('phone')
 await go('cam');await shot('phone-cam');await go('atlas');await shot('phone-map')
 console.log('errors',errors.length);assert.equal(errors.length,0)
}finally{await b.close()}
