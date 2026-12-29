import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {mkdirSync} from 'node:fs'
const dir=process.env.PROOF||'.cube-local/premiere-test'
mkdirSync(dir,{recursive:true})
const file=x=>pathToFileURL(resolve('demo/'+x)).href
const b=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--no-sandbox']})
const errors=[]
const captureErrors=page=>page.on('pageerror',e=>{console.error(e);errors.push(e.message)})
try{
 const p=await b.newPage({viewport:{width:1366,height:768},reducedMotion:'reduce'})
 captureErrors(p)
 p.setDefaultTimeout(120000)
 const shot=k=>p.screenshot({path:dir+'/'+k+'.jpg',quality:88})
 await p.goto(file('CUBE_CV_Guide.html'))
 await p.evaluate(()=>document.fonts.ready)
 await shot('guide-front')
 assert.equal(await p.locator('nav a').count(),13)
 assert(await p.evaluate(()=>Array.from(document.images).length===13&&Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)))
 await p.locator('#board').evaluate(el=>el.scrollIntoView({block:'center'}))
 for(const [i,k] of [0,9,18,27,36,45,54,54].entries()){
  await p.locator('#markers button').nth(i).click()
  assert.equal(await p.innerText('#known'),k+' / 54')
  if(i===3)await shot('guide-trace')
 }
 assert.equal(await p.innerText('#memStatus'),'重复确认通过')
 await p.locator('#gain').fill('100')
 assert.match(await p.innerText('#rgb'),/40000/)
 await p.click('#toggle')
 assert.equal(await p.locator('details[open]').count(),10)
 await p.click('#toggle')
 await p.pdf({format:'A4',printBackground:true,path:dir+'/CUBE_CV_Guide.pdf',margin:{left:'16mm',right:'16mm',top:'15mm',bottom:'16mm'}})
 await p.setViewportSize({width:390,height:844})
 await p.goto(file('CUBE_CV_Guide.html')+'#memory')
 await shot('guide-mobile')
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
 console.log('PASS guide')
 await p.setViewportSize({width:1440,height:900})
 await p.goto(process.env.CUBE_URL||file('CUBE.html'),{timeout:180000})
 await p.waitForSelector('#vlmDemo')
 const skin=()=>p.evaluate(()=>document.documentElement.dataset.theme)
 assert.equal(await skin(),'cinema')
 const [guide]=await Promise.all([p.context().waitForEvent('page'),p.click('#guideBtn')])
 await guide.waitForSelector('#board i',{state:'attached'})
 assert.equal(await guide.locator('#board i').count(),54)
 await guide.close()
 await p.click('#themeToggle');assert.equal(await skin(),'pixel')
 await p.click('#themeToggle');assert.equal(await skin(),'cinema')
 await p.click('#more summary');await p.click('#vaultBtn')
 await p.waitForSelector('#vaultPanel');await shot('prem-vault');await p.keyboard.press('Escape')
 for(const n of [1,2,3,4,5]){
  await p.locator('#chapters button').nth(n).click()
  await p.waitForTimeout(450);await shot('prem-ch'+(n+1))
 }
 await p.click('#brand')
 await p.setViewportSize({width:390,height:844})
 for(const mode of ['cinema','pixel']){
  assert.equal(await skin(),mode)
  await shot('prem-'+mode)
  assert(await p.evaluate(()=>document.querySelector('.tools').getBoundingClientRect().right<=innerWidth+1))
  await p.click('#themeToggle')
 }
 assert.deepEqual(errors,[])
 console.log('PASS themes and embedded guide')
}finally{await b.close()}
