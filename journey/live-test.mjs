import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync} from 'node:fs'
const b=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 let p=await b.newPage({viewport:{width:1280,height:820}});p.setDefaultTimeout(100000)
 p.on('pageerror',e=>console.log('ERROR',e.message.slice(0,120)))
 p.on('console',m=>{if(m.type()==='error')console.log('ERROR',m.text().slice(0,180))})
 await p.goto('file://'+resolve('demo/World_in_a_Cube.html'));await p.waitForSelector('#loading',{state:'hidden'})
 let click=s=>p.locator(s).first().click()
 await click('nav [data-go=cam]')
 await p.evaluate(async data=>{
  let image=new Image();image.src='data:image/jpeg;base64,'+data;await image.decode()
  let c=document.createElement('canvas');c.width=image.width;c.height=image.height
  let ctx=c.getContext('2d');window.imageTest=image;window.fake=c
  navigator.mediaDevices.getUserMedia=async()=>{
   clearInterval(window.timer);window.timer=setInterval(()=>ctx.drawImage(image,0,0),60)
   return window.stream=c.captureStream(14)
  }
 },readFileSync('datasets/cube_triface/images/val/tri_00000.jpg').toString('base64'))
 const until=t=>p.waitForFunction(t=>document.querySelector('#readout').textContent.includes(t),t)
 const inspect=async()=>console.log(await p.textContent('#readout'),await p.evaluate(()=>stream.getVideoTracks()[0].readyState))
 await click('#live');await until('本机镜头 · 自动定位');await inspect()
 await p.evaluate(()=>{clearInterval(timer);let g=fake.getContext('2d');window.timer=setInterval(()=>g.fillRect(0,0,fake.width,fake.height),50)})
 await until('等待识别');await inspect();await click('#freeze');await inspect();await click('#adjust')
 await click('#live');await until('本机镜头 · 自动定位');await inspect();await click('nav [data-go=story]')
 console.log('left',await p.evaluate(()=>stream.getVideoTracks()[0].readyState))
}finally{await b.close()}
