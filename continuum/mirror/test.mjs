import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import assert from 'node:assert/strict'
import {mkdirSync} from 'node:fs'
const out=process.env.MIRROR_WORK||'/tmp/cubepass/worlds'
mkdirSync(out+'/proof',{recursive:true})
const b=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-accelerated-2d-canvas','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
const p=await b.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'}),errors=[]
const js=s=>p.evaluate(s=>document.querySelector(s).click(),s)
const capture=async name=>{await p.waitForTimeout(550);await p.screenshot({path:out+'/proof/'+name+'.jpg',quality:94});console.log(name)}
p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)})
p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,160))})
p.setDefaultTimeout(180000)
try{
 if(process.env.PREVIEW&&!process.env.CUBE_URL){
  await p.route('http://cube.local/cube',r=>r.fulfill({path:resolve('demo/CUBE_Live.html'),contentType:'text/html; charset=utf-8'}))
  for(const format of ['mp4','webm']){
   await p.route('http://cube.local/cube/CUBE.'+format+'*',r=>r.fulfill({path:resolve('demo/CUBE.'+format),contentType:'video/'+format}))
  }
  await p.route('http://cube.local/cube/3d/*',r=>r.fulfill({path:resolve('demo/CUBE_3D/'+r.request().url().split('/').at(-1))}))
 }
 await p.goto(process.env.PREVIEW&&!process.env.CUBE_URL?'http://cube.local/cube':process.env.CUBE_URL||pathToFileURL(resolve('demo/CUBE.html')).href)
 await p.waitForSelector('#enter');await p.evaluate(()=>document.fonts.ready)
 await capture('studio')
 await p.click('#work button:has-text("观看短片")')
 await p.waitForFunction(()=>document.getElementById('movie').currentTime>0)
 const duration=await p.evaluate(()=>document.getElementById('movie').duration)
 console.log('duration',duration)
 assert(Math.abs(duration-102)<.1)
 await js('#pauseFilm')
 for(const [time,name] of [[1.6,'opening'],[18.3,'memory'],[46.2,'depth'],[56,'matches'],[73.5,'clay'],[85.6,'profiles'],[97.8,'reveal']]){
  await p.evaluate(t=>document.getElementById('movie').currentTime=t,time)
  await p.waitForFunction(()=>!document.getElementById('movie').seeking)
  await capture(name)
 }
 await p.selectOption('#filmSection','52')
 await p.waitForFunction(()=>!movie.seeking&&movie.currentTime>=52&&movie.currentTime<53&&movie.paused)
 await js('#exitFilm')
 await p.click('#filmBtn')
 await p.waitForFunction(()=>{const v=document.getElementById('movie');return !v.paused&&v.currentTime>0&&v.currentTime<6})
 await js('#exitFilm')
 await js('#campusHome')
 await p.waitForSelector('#campusTour')
 await p.waitForTimeout(1300)
 await capture('campus')
 await js('#roamFold')
 await p.waitForSelector('#cityBtn:enabled')
 await js('#cityBtn');await p.waitForSelector('#mirrorRoom[open]');await capture('city')
 await js('#spinCity')
 await p.evaluate(()=>{let e=document.getElementById('bendCity');e.value=73;e.dispatchEvent(new Event('input'))})
 await p.keyboard.press('Escape');await p.waitForSelector('#mirrorRoom',{state:'hidden'})
 await js('#chapters button:last-child');await js('#shanghaiPreset')
 await p.waitForFunction(()=>document.querySelector('#mCube').width>300)
 await capture('stations')
 await js('#send');await p.waitForSelector('#reuse:enabled');await capture('custom')
 await js('#cityBtn')
 await p.waitForSelector('#mirrorRoom[open]')
 assert((await p.innerText('#cityNames')).includes('东方明珠'))
 await capture('customCity')
 await js('#exitCity')
 await p.waitForSelector('#mirrorRoom',{state:'hidden'})
 await p.evaluate(()=>{document.querySelector('#speed').value=4;document.querySelector('#reuse').click()})
 await p.waitForFunction(()=>document.querySelector('#status').textContent.includes('均已复原'))
 console.log(await p.innerText('#status'))
 await js('#brand')
 await p.setViewportSize({width:390,height:844});await capture('mobile')
 assert.deepEqual(errors,[])
 console.log('PASS')
}finally{await b.close()}
