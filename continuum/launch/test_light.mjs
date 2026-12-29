// Extract the same camera-only boundaries as the film. Keep ground truth in the driver.
import {chromium} from 'playwright'
import {buildSync} from 'esbuild'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const d=process.env.MIRROR_WORK
const bundle=(entry,globalName)=>buildSync({entryPoints:[entry],format:'iife',globalName,bundle:true,write:false}).outputFiles[0].text
const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage','--disable-accelerated-2d-canvas']})
const trials=JSON.parse(readFileSync('journey/data/audit.json')).trials
const rules=JSON.parse(readFileSync('journey/data/rules.json'))
const move=(a,m)=>{
 const [dst,rot]=rules.m[m],b=[]
 for(let i=0;i<54;i++)b[dst[i]]=(a[i]&~3)+((a[i]+rot[i])&3)
 return b
}
const start=Array.from({length:54},(_,i)=>4*i)
try{
 const page=await browser.newPage()
 await page.addScriptTag({content:bundle('journey/observe.js','observer')})
 await page.evaluate(js=>window.worker=new Worker(URL.createObjectURL(new Blob([js],{type:'text/javascript'}))),bundle('continuum/solver.js','solver'))
 for(const source of [d+'/spire','journey/data']){
  const images=[0,1,3,2,4,5].map(i=>'data:image/jpeg;base64,'+readFileSync(source+'/view'+i+'.jpg').toString('base64'))
  await page.evaluate(async urls=>{
   window.pics=await Promise.all(urls.map(async src=>{
    const v=new Image();v.src=src;await v.decode()
    const c=document.createElement('canvas');c.width=c.height=1152
    const h=v.height;c.getContext('2d').drawImage(v,(v.width-h)/2,0,h,h,0,0,1152,1152)
    return c
   }))
  },images)
  for(const {scramble} of trials.slice(0,Number(process.env.CASES||1))){
   const r=await page.evaluate(steps=>new Promise((resolve,reject)=>{
    const {rawEdges,inEdges,deepEdges}=observer.observeDegraded(pics,steps,{bezel:true,lighting:true})
    worker.onmessage=e=>resolve(e.data);worker.onerror=e=>reject(Error(e.message))
    worker.postMessage({mode:'li_mgc_ecc',rawEdges,inEdges,deepEdges,bezel:true,lighting:true})
   }),scramble)
   const truth=scramble.reduce(move,start)
   const score=r.res?.filter((x,i)=>x===truth[i]).length
   console.log(source,scramble.join(' '),score,r.moves?.length,r.error||'',r.res?.flatMap((x,i)=>x===truth[i]?[]:[i]).join(','))
   if(scramble===trials[0].scramble||process.env.STRICT==='1'){
    assert.equal(score,54)
    assert.deepEqual(r.moves.reduce(move,truth),start)
   }
  }
 }
}finally{await browser.close()}
