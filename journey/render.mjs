import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {mkdirSync,writeFileSync,existsSync,renameSync} from 'node:fs'
let {W=1280,RANK=0,JOBS=1,MODE='sample',OUT='/tmp/fc/sample',BOOK='/tmp/fc/film.html',TIMES='1,5,10,14,17,19,22,27,29,34.5,39,43,48,50.7,53.5,54,56,58,59,60,61,62,64,69,71,74,79.6,83,86.2,88.5'}=process.env
let browser=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
const p=await browser.newPage({viewport:{width:+W,height:+W*9/16}});p.setDefaultTimeout(240000)
p.on('pageerror',e=>console.error(e));p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,160))})
mkdirSync(OUT,{recursive:true});await p.goto('file://'+resolve(BOOK));await p.waitForFunction(()=>!!window.expose)
const times=MODE==='film'?Array.from({length:2160},(_,i)=>i/24):TIMES.split(',').map(Number)
let start=Date.now()
for(let i=+RANK;i<times.length;i+=+JOBS){
 let t=times[i],name=OUT+'/'+(MODE==='film'?String(i).padStart(4,0):t)+'.jpg'
 if(existsSync(name)&&MODE==='film')continue
 const data=Buffer.from(await p.evaluate(t=>expose(t),t),'base64')
 if(data.length<5000)throw Error('Empty render')
 writeFileSync(name+'.partial',data);renameSync(name+'.partial',name)
 if(i%48<JOBS||MODE!=='film')console.log(t,(Date.now()-start)/1000)
}
}finally{await browser.close()}
