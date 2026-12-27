import {chromium} from 'playwright'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const browser=await chromium.launch({executablePath:process.env.CUBE_CHROME,args:['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-zygote']})
try{
 const page=await browser.newPage({viewport:{width:1440,height:900}})
 const errors=[]
 page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('remote fetch')})
 page.on('pageerror',e=>{errors.push(e.message);console.error(e)})
 page.setDefaultTimeout(300000)
 const start=Date.now()
 await page.goto('file://'+resolve('demo/Cube_3D_Heritage.html'))
 await page.waitForFunction(()=>!!window.atlas?.state)
 const state=()=>page.evaluate(()=>atlas.state())
 const click=id=>page.locator(id).click()
 console.log('loaded',Date.now()-start,await page.evaluate(()=>atlas.checked))
 assert.equal(await page.evaluate(()=>atlas.checked),16)
 await page.screenshot({path:'/tmp/heritage-desktop.jpg',quality:96})
 await click('#tabs button:nth-child(3)');await click('#split')
 await page.mouse.move(810,473);await page.mouse.down();await page.mouse.move(430,396);await page.mouse.up()
 await page.waitForTimeout(800)
 let s=await state()
 assert.equal(s.f,1);assert.ok(s.split);assert.ok(Math.abs(s.az)>.6)
 await page.screenshot({path:'/tmp/heritage-detail.jpg',quality:96})
 await click('#flat');assert.ok((await state()).flat)
 await click('#grow');assert.ok(!(await state()).flat)
 await click('#cloud');assert.ok((await state()).cloud)
 await click('#cloud');assert.ok(!(await state()).cloud)
 for(let i=0;i<6;i++){
   await click('#tabs button:nth-child('+(i+2)+')');assert.equal((await state()).f,i)
 }
 await click('#fresh')
 await page.keyboard.press('Shift+F');await page.waitForFunction(()=>atlas.state().moves.length===1)
 assert.equal((await state()).moves[0],"F'")
 await click('#reset');assert.equal((await state()).moves.length,0)
 await page.selectOption('#trials','1')
 await page.selectOption('#trials','0')
 assert.equal((await state()).moves.length,await page.evaluate(()=>atlas.duration[0]))
 await click('#play');await click('#play')
 assert.ok((await state()).paused)
 await click('#play')
 await page.waitForFunction(()=>!atlas.state().playing)
 assert.equal((await state()).moves.length,await page.evaluate(()=>atlas.duration[0]+atlas.duration[1]))
 console.log('replayed',await page.locator('#steps').textContent())
 await click('#film');await click('#pause')
 await page.locator('#scrub').evaluate(el=>{el.value=31.2;el.dispatchEvent(new Event('input'))})
 assert.equal((await state()).elapsed,31.2);await page.keyboard.press('Escape')
 assert.ok(!(await state()).show)
 await page.setViewportSize({width:390,height:844})
 await page.waitForTimeout(700);await page.screenshot({path:'/tmp/heritage-phone.jpg',quality:94})
 const pinch=await page.evaluate(()=>{
   const screen=document.querySelector('#screen')
   const old=screen.setPointerCapture
   screen.setPointerCapture=()=>{}
   const pointer=(id,x)=>({pointerId:id,clientX:x,clientY:260})
   screen.onpointerdown(pointer(1,100));screen.onpointerdown(pointer(2,200))
   screen.onpointermove(pointer(2,240));screen.onpointerup(pointer(1,100));screen.onpointerup(pointer(2,240))
   screen.setPointerCapture=old
   return atlas.state().zoom
 })
 assert.ok(pinch>1.39&&pinch<1.41)
 assert.deepEqual(errors,[])
 console.log('UI passed',Date.now()-start)
}finally{await browser.close()}
