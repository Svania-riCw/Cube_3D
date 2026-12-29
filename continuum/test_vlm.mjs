import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {readFileSync,mkdirSync} from 'node:fs'
import assert from 'node:assert/strict'
const folder=process.env.PROOF||'.cube-local/vlm-exhibit'
mkdirSync(folder,{recursive:true})
const fake=process.env.CAMERA_FIXTURE
const b=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',...(fake?['--use-file-for-fake-video-capture='+resolve(fake)]:[])]})
try{
 const p=await b.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'})
 p.setDefaultTimeout(120000)
 const errors=[],online=!!process.env.CUBE_URL,mode=online?'web':'offline'
 const shot=label=>p.screenshot({path:folder+'/'+mode+'-'+label+'.jpg',quality:92})
 p.on('pageerror',e=>{console.log('error',e.message);errors.push(e.message)})
 let windows=0,solution=null
 p.on('response',async r=>{
  if(r.url().endsWith('/api/vlm/frame')){
   const data=await r.json().catch(()=>null)
   if(data){
    windows=Math.max(windows,data.spatial.windows)
    if(data.solution)solution=data.solution
   }
  }
 })
 await p.goto(process.env.CUBE_URL||pathToFileURL(resolve('demo/CUBE.html')).href,{timeout:180000})
 await p.waitForSelector('#vlmDemo');await p.evaluate(()=>document.fonts.ready)
 await shot('home');console.log(mode,'home')
 await p.click('#vlmDemo')
 await p.waitForFunction(()=>vlmNote.textContent.includes('轮'))
 await p.click('#vlmAsk')
 assert.equal(await p.inputValue('#vlmSeek'),'75')
 assert.match(await p.innerText('#vlmNote'),/蓝/)
 await shot('memory')
 await p.click('#vlmSummary')
 assert.match(await p.innerText('#vlmNote'),/7 段直接读对/)
 assert.equal(await p.isVisible('#vlmControls'),false)
 await shot('results')
 await p.click('#vlmSummary');await p.click('#vlmAsk')
 await p.click('#vlmNext');assert.equal(await p.inputValue('#vlmSeek'),'76')
 await p.click('#vlmPrev');assert.equal(await p.inputValue('#vlmSeek'),'75')
 await p.click('#vlmPlay')
 await p.waitForSelector('#vlmBring:enabled')
 await p.click('#vlmBring')
 await p.waitForSelector('#realCapture');console.log('replay --> solve',await p.innerText('#status'))
 await p.click('#vlmDemo')
 await p.waitForSelector('#vlmNote')
 if(online&&fake){
  let dropped=false,oldSession=''
  if(process.env.DROP_FRAME)await p.route('**/api/vlm/frame',async route=>{
   const key=route.request().headers()['x-session']
   if(!dropped){
    oldSession=key
    await route.fetch()
    dropped=true
    return route.abort('connectionfailed')
   }
   assert(key&&key===oldSession)
   return route.continue()
  })
  await p.click('#vlmCam')
  await p.waitForFunction(()=>vlmNote.textContent.includes('个窗口')||vlmNote.textContent.includes('步。可带入'))
  await p.waitForFunction(()=>!vlmBring.disabled,null,{timeout:85000}).catch(()=>{})
  console.log('real engine windows',windows,'confirmed',solution?.source,solution?.moves.length)
  if(process.env.DROP_FRAME)assert(dropped)
  assert(windows>0)
  if(process.env.REFERENCE){
   assert.equal(solution?.state,JSON.parse(readFileSync(process.env.REFERENCE)).state)
  }
  await p.click('#vlmCam')
 }
 await p.setViewportSize({width:390,height:844})
 await p.click('#vlmAsk')
 await shot('mobile')
 assert(await p.evaluate(()=>vlmLab.scrollWidth<=vlmLab.clientWidth+1))
 await p.click('#yoloFootage')
 await p.waitForFunction(()=>!movie.paused&&movie.currentTime>=6.2&&movie.currentTime<13)
 await p.click('#pauseFilm')
 await p.waitForFunction(()=>movie.paused&&pauseFilm.textContent==='Play',null,{timeout:12000})
 assert(await p.evaluate(()=>player.scrollWidth<=player.clientWidth+1))
 await shot('camera-yolo')
 await p.click('#exitFilm')
 await p.click('#vlmDemo')
 await p.click('#vlmFootage')
 await p.waitForSelector('#vlmLab',{state:'hidden'})
 await p.waitForFunction(()=>!movie.paused&&movie.currentTime>=13.2&&movie.currentTime<20)
 await p.click('#pauseFilm')
 await shot('camera-film')
 await p.click('#exitFilm')
 await p.setViewportSize({width:1400,height:900})
 await p.click('#filmBtn')
 await p.waitForFunction(()=>movie.currentTime>0)
 await p.click('#pauseFilm')
 const duration=await p.evaluate(()=>movie.duration)
 console.log('duration',duration)
 assert(Math.abs(duration-102)<.1)
 await p.selectOption('#filmSection','6')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=6&&movie.currentTime<7)
 await shot('film-yolo')
 await p.selectOption('#filmSection','13')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=13&&movie.currentTime<14)
 await shot('film')
 await p.selectOption('#filmSection','20')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=20&&movie.currentTime<21)
 await p.evaluate(()=>movie.currentTime=22)
 await p.waitForFunction(()=>!movie.seeking)
 await shot('film-results')
 await p.selectOption('#filmSection','52')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=52&&movie.currentTime<53)
 await p.selectOption('#filmSection','38')
 await p.evaluate(()=>movie.currentTime=43.2)
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=43)
 await shot('film-light')
 await p.selectOption('#filmSection','57')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=57&&movie.currentTime<58)
 await shot('film-cloud')
 await p.selectOption('#filmSection','65')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=65&&movie.currentTime<66)
 await shot('film-spires')
 await p.click('#exitFilm')
 assert.deepEqual(errors,[])
 console.log('PASS',mode)
}finally{await b.close()}
