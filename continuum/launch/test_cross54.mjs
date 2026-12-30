import {chromium} from 'playwright'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
const dir='.cube-local/cross54/'
const b=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage']})
try{
 const p=await b.newPage({viewport:{width:1440,height:900},offline:true})
 const errors=[]
 p.on('pageerror',e=>{console.error(e);errors.push(e.message)})
 await p.goto(pathToFileURL(resolve('demo/CUBE_Cross54.html')).href)
 const diff=await p.evaluate(expected=>{
  let maxW=0,maxU=0,n=0,hits=0
  for(const [k,v] of Object.entries(expected)){
   const r=D.rows[k.split('_')[0]][k.slice(3)],o=infer(r.p)
   for(const [i,y] of o.pred.entries())hits+=+(y===v.pred[i])
   for(const [i,row] of o.u.entries())for(const [j,x] of row.entries())maxU=Math.max(maxU,Math.abs(x-v.u[i][j]))
   for(const [i,row] of o.w.entries())for(const [j,x] of row.entries())maxW=Math.max(maxW,Math.abs(x-v.w[i][j]))
   n++
  }
  return {n,hits,maxU,maxW,byKey}
 },JSON.parse(readFileSync(dir+'expect.json')))
 console.log(diff);assert.equal(diff.hits,54*39)
 assert(diff.maxU<.001&&diff.maxW<.001)
 await p.screenshot({path:dir+'home.jpg',quality:91})
 await p.click('#fail');assert.match(await p.innerText('#score'),/52 /)
 await p.click('#last');assert.match(await p.innerText('#score'),/54 /)
 await p.selectOption('#method','learned')
 await p.locator('#cases button').last().click()
 await p.click('#first');assert(await p.locator('#none').isVisible())
 await p.click('#good');await p.click('#mix');await p.click('#reset')
 await p.locator('#source button').first().click()
 await p.locator('#dest button').last().click()
 for(const width of [1440,768,390,320]){
  await p.setViewportSize({width,height:860})
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow '+width)
 }
 assert.deepEqual(errors,[])
 console.log('PASS')
}finally{await b.close()}
