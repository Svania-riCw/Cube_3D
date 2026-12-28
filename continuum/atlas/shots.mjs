// Render the map cards through the same GLB loader and camera as the exhibit.
import {chromium} from 'playwright'
import {build} from 'esbuild'
import {readFileSync,writeFileSync} from 'node:fs'
import {gzipSync} from 'node:zlib'
import {resolve} from 'node:path'

const sites=JSON.parse(readFileSync('continuum/atlas/catalog.json'))
const source=`
 import {render,resize,ensureSites,setJourney} from './continuum/core.js'
 window.card=async id=>{
  await ensureSites([id])
  setJourney([id])
  resize(960,720)
  const campus=id===146
  const high=id>=140&&id<=143
  const output=document.createElement('canvas')
  output.width=960;output.height=720
  const ctx=output.getContext('2d')
  const sky=ctx.createLinearGradient(0,0,0,720)
  sky.addColorStop(0,'#76b3d6');sky.addColorStop(1,'#fff4ce')
  ctx.fillStyle=sky;ctx.fillRect(0,0,960,720)
  ctx.drawImage(render({kind:'custom',f:3,az:id===145?1.41:.29,el:campus?.89:high?.42:.62,pan:high?1:.12,span:high?4.8:4.42}),0,0)
  return output.toDataURL('image/jpeg',.94).split(',')[1]
 }
`
const js=await build({stdin:{contents:source,resolveDir:process.cwd()},bundle:true,format:'esm',write:false,alias:{three:resolve('web/vendor/three.module.min.js')}})
const browser=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']})
try{
 const page=await browser.newPage()
 page.on('pageerror',console.error)
 const root=process.env.MIRROR_WORK||'/tmp/cubepass/worlds'
 let html=readFileSync(root+'/film.html','utf8').split('<script type=module>')[0]
 for(const site of sites.filter(s=>s.kind==='designed')){
  const packed=gzipSync(readFileSync('demo/CUBE_3D/'+site.model+'.glb')).toString('base64')
  html+='<script type="application/octet-stream" id="packed'+site.id+'">'+packed+'</script>'
 }
 writeFileSync(root+'/shots.html',html+'<script type=module>'+js.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>')
 await page.goto('file://'+resolve(root+'/shots.html'),{timeout:180000})
 await page.waitForFunction(()=>!!window.card,null,{timeout:180000})
 for(const s of sites.filter(s=>s.kind==='designed')){
  const jpg=await page.evaluate(id=>window.card(id),s.id)
  writeFileSync('continuum/atlas/shots/'+s.shot+'.jpg',Buffer.from(jpg,'base64'))
  console.log(s.n)
 }
}finally{await browser.close()}
