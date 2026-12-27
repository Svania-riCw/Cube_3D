import {chromium} from 'playwright'
import {writeFileSync,mkdirSync} from 'node:fs'
import {resolve} from 'node:path'
let b=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader','--ignore-gpu-blocklist','--no-sandbox','--disable-dev-shm-usage']})
try{
const p=await b.newPage({viewport:{width:1600,height:900}})
p.setDefaultTimeout(90000);p.on('pageerror',e=>console.log('ERROR',e.message.slice(0,180)));p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,120))})
await p.goto('file://'+resolve('demo/CV_Bridge.html'))
await p.waitForFunction(()=>window.slide&&document.querySelector('#loading').hidden)
mkdirSync('/tmp/fc/cv',{recursive:true})
for(let [i,v,id] of [[0,0,1],[1,0,2],[2,0,3],[2,1,4],[3,0,5],[4,1,6],[5,0,7],[6,0,8],[7,0,9],[8,0,10],[9,.35,11],[10,1,12],[7,1,13],[9,.85,14]]){
 let data=await p.evaluate(([i,v])=>window.slide(i,v),[i,v])
 writeFileSync('/tmp/fc/cv/'+String(id).padStart(2,'0')+'.jpg',Buffer.from(data,'base64'));console.log(id)
}
await p.keyboard.press('Home');await p.keyboard.press('ArrowRight');await p.keyboard.press('n');console.log('notes',await p.textContent('#heading'));await p.keyboard.press('Escape');await p.keyboard.press('Space');console.log('page',await p.textContent('#num'))
if(process.env.CLIP){
 const page=+process.env.CLIP,frames=page===9?132:72
 const out='/tmp/fc/clip'+page
 mkdirSync(out,{recursive:true})
 for(let a=0;a<frames;a++){
  let data=await p.evaluate(([i,v])=>window.slide(i,v),[page,Math.min(1,Math.max(0,(a-4)/(frames-9)))])
  writeFileSync(out+'/'+('000'+a).slice(-3)+'.jpg',Buffer.from(data,'base64'))
  if(a%30===0)console.log('clip',page,a)
 }
}
}finally{await b.close()}
