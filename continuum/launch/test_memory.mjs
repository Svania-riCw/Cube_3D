import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const d='.cube-local/vlm-exhibit/memory/'
const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage']})
const p=await browser.newPage({viewport:{width:1366,height:850},offline:true})
const errors=[]
p.setDefaultTimeout(9000)
p.on('pageerror',e=>{console.log(e);errors.push(e.message)})
const shot=name=>p.screenshot({path:d+name+'.jpg',quality:91})
const get=id=>p.innerText('#'+id)
const click=id=>p.click('#'+id)
try{
 await p.goto(pathToFileURL(resolve('demo/CUBE_Spatial_Memory.html')).href)
 await p.evaluate(()=>document.fonts.ready)
 await shot('front')
 for(const c of '橙黄红白'){await click('turn');assert((await get('axes')).includes('朝上　'+c))}
 await click('autoMatch');assert.match(await get('resultAngle'),/270/)
 await click('changeRef');await click('autoMatch');assert.match(await get('resultAngle'),/90°/)
 await click('uniform');assert.equal((await get('scores')).match(/9 \/ 9/g).length,4)
 for(const [i,n] of [0,0,9,18,27,36,45,54,54].entries()){
  await p.locator('#ticks button').nth(i).click()
  assert.equal(await get('known'),n+' / 54')
  if(i>=2)assert(!/融合 0 份/.test(await get('counts')))
 }
 assert.match(await get('bars'),/87.26%/)
 await p.evaluate(async()=>{await document.querySelector('#frame').decode();document.querySelector('#memory').scrollIntoView()})
 await shot('trace')
 await p.locator('#board button').nth(4).click()
 assert.match(await get('bars'),/100.00%/)
 assert.match(await get('verdict'),/不成立/)
 await click('fix');assert.match(await get('verdict'),/唯一合法/)
 await p.locator('#auditNet button').first().click();assert.match(await get('verdict'),/不成立/)
 await click('raw');await click('fix')
 await p.evaluate(()=>document.querySelector('#global').scrollIntoView())
 await shot('orient')
 await click('compare');assert.equal(await get('same'),'54 / 54 格相同')
 await click('compare');assert.notEqual(await get('same'),'54 / 54 格相同')
 await click('play');await p.waitForFunction(()=>document.querySelector('#stage').textContent.includes('再次确认通过'))
 for(const width of [390,320,768,1024,1440]){
  await p.setViewportSize({width,height:844})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow '+width)
  if(width===390){await p.evaluate(()=>scrollTo(0,0));await shot('mobile')}
 }
 assert.deepEqual(errors,[])
 console.log('PASS offline lab, both anchors, 9 snapshots, 54/54, counterexample, 5 layouts')
}finally{await browser.close()}
