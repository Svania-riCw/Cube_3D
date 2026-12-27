import {chromium} from 'playwright'
import {writeFileSync,mkdirSync,existsSync} from 'node:fs'
import {resolve} from 'node:path'
const {WIDTH=1440,RANK=0,JOBS=1,DIR='/tmp/heritage-frames',MODE='sample',TIMES='0,2,5,7.8,9.5,12.9,15,17.1,20.5,25.8,27,30,33,36,39,42,45'}=process.env
const browser=await chromium.launch({executablePath:process.env.CUBE_CHROME,args:['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-zygote']})
try{
 const page=await browser.newPage({viewport:{width:+WIDTH,height:+WIDTH*9/16}})
 page.on('pageerror',e=>console.error(e));page.on('console',m=>{if(m.type()==='error') console.error(m.text().slice(0,300))})
 await page.setDefaultTimeout(300000);await page.goto('file://'+resolve('demo/Cube_3D_Heritage.html')+(MODE==='ui'?'':'?film'))
 await page.waitForFunction(()=>!!window.atlas?.frame,null,{timeout:300000})
 console.log(await page.evaluate(()=>atlas.stats))
 const save=(path,data)=>writeFileSync(path,Buffer.from(data.split(',')[1],'base64'))
 if(MODE==='bounds'){console.log(await page.evaluate(()=>atlas.bounds()))}else if(MODE==='ui'){
   await page.screenshot({path:'/tmp/heritage--ui.png'})
 }else{
   mkdirSync(DIR,{recursive:true})
   await page.evaluate(()=>document.fonts.ready)
   let start=Date.now(),count=await page.evaluate(()=>atlas.end*24)
   let times=MODE==='film'?Array.from({length:count},(_,i)=>i/24):TIMES.split(',').map(Number)
   for(let i=+RANK;i<times.length;i+=+JOBS){
     let path=DIR+'/'+(MODE==='film'?String(i).padStart(4,'0'):times[i])+'.jpg'
     if(MODE==='film'&&existsSync(path))continue
     save(path,await page.evaluate(t=>atlas.frame(t),times[i]))
     if(i%24<+JOBS)console.log(i,(Date.now()-start)/1000)
   }
   console.log('done',(Date.now()-start)/1000)
 }
}finally{await browser.close()}
