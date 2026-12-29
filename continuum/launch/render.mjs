import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {mkdirSync,writeFileSync,statSync,renameSync} from 'node:fs'
const {W=1920,RANK=0,JOBS=1,TIMES='',START=0,END=102,PART="",MIRROR_WORK='/tmp/cubepass/worlds'}=process.env
const out=MIRROR_WORK+(TIMES?'/proof':'/frames')
const built=statSync(MIRROR_WORK+'/film.html').mtimeMs
mkdirSync(out,{recursive:true})
const browser=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-accelerated-2d-canvas','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 let p=await browser.newPage({viewport:{width:+W,height:+W*9/16}})
 p.on('pageerror',e=>console.error(e));p.on('console',m=>{if(m.type()==='error'||m.text().startsWith('CV audit'))console.error(m.text().slice(0,500))})
 await p.goto('file://'+resolve(MIRROR_WORK+'/film.html'),{timeout:180000})
 await p.waitForFunction(()=>!!window.expose,null,{timeout:120000})
 let t0=Date.now()
 const isCG=t=>t<6||(t>=25&&t<38)||(t>=48&&t<52)||(t>=57&&t<80.5)||t>=90
 const jobs=TIMES?TIMES.split(',').map(Number):Array.from({length:(END-START)*24},(_,i)=>+START+i/24).filter(t=>!PART||isCG(t)===(PART==="cgi"))
 for(let i=+RANK;i<jobs.length;i+=+JOBS){
  let t=jobs[i],name=out+'/'+(TIMES?t:('0000'+Math.round(t*24)).slice(-4))+'.jpg'
  // Only resume a partial render of the current film build.
  if(!TIMES&&statSync(name,{throwIfNoEntry:false})?.mtimeMs>=built)continue
  const data=Buffer.from(await p.evaluate(t=>window.expose(t),t),'base64')
  if(data.length<1500)throw Error('Blank '+t)
  writeFileSync(name+'.part',data);renameSync(name+'.part',name)
  if(TIMES||i%48<JOBS)console.log(t,Math.round((Date.now()-t0)/10)/100)
 }
}finally{await browser.close()}
