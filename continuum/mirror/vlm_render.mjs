import {build} from 'esbuild'
import {chromium} from 'playwright'
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import {resolve} from 'node:path'
const dir=process.argv[2]
mkdirSync(dir,{recursive:true})
const trace=JSON.parse(readFileSync(resolve(dir,'../trace.json')))
const camera=Array.from({length:123},(_,k)=>'data:image/jpeg;base64,'+
 readFileSync(resolve(dir,'../camera',String(k).padStart(4,'0')+'.jpg')).toString('base64'))
const js=(await build({stdin:{contents:`import {drawScene,names} from './continuum/vlm_scene.js'
import {drawResults} from './continuum/vlm_results.js'
const c=document.querySelector('canvas')
window.setup=async({events,moves},camera)=>{
 const frames=await Promise.all(camera.map(async url=>{const im=new Image();im.src=url;await im.decode();return im}))
 window.render=t=>{
  if(t<7){
   const sec=Math.min(.875+t,6)
   const e=events.findLast(a=>a.sec<=sec)
   const focus=e.face<0?'翻转中':names[e.face]+'色中心面'
   const guide=e.done?'54 格与参考状态一致，'+moves+' 步解法回放通过。':
     t<2.55?'翻动整颗魔方，模型逐面读取九格颜色。':'同一面再次出现时，模型先对齐方向，再合并观测。'
   drawScene(c,frames[Math.min(122,Math.round(t*24))],Math.round(t*24),{
     ...e,face:e.done?-1:e.face,label:e.done?'六面已对齐':focus,stage:e.done?'本局核验通过':'已读出格数',
     guide,recording:true,stamp:sec.toFixed(2)
   })
   const g=c.getContext('2d')
   const fade=Math.max(0,1-Math.min(t,7-t)/.18)
   if(fade>0){g.fillStyle='rgba(3,13,25,'+(fade*.65)+')';g.fillRect(0,0,1920,1080)}
  }else drawResults(c,t-7)
  return c.toDataURL('image/jpeg',.96).split(',')[1]
 }
}`,resolveDir:process.cwd()},bundle:true,write:false,format:'esm'})).outputFiles[0].text
const browser=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--disable-dev-shm-usage','--disable-accelerated-2d-canvas']})
try{
 const page=await browser.newPage()
 await page.setContent('<canvas width="1920" height="1080"></canvas>')
 await page.addScriptTag({type:'module',content:js})
 await page.waitForFunction(()=>window.setup!==undefined)
 await page.evaluate(([trace,camera])=>window.setup(trace,camera),[trace,camera])
 for(let i=0;i<288;i++){
  const buf=await page.evaluate(i=>window.render(i/24),i)
  writeFileSync(dir+'/'+String(i).padStart(4,'0')+'.jpg',Buffer.from(buf,'base64'))
 }
}finally{await browser.close()}
