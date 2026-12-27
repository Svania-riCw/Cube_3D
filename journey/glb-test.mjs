import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import validator from 'gltf-validator'
let b=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 let p=await b.newPage({viewport:{width:1440,height:900}});p.setDefaultTimeout(150000)
 p.on('pageerror',e=>console.log('ERROR',e.message.slice(0,100)))
 await p.goto('file://'+resolve('demo/World_in_a_Cube.html'));await p.waitForSelector('#loading',{state:'hidden'})
 let click=s=>p.locator(s).first().click()
 await click('nav [data-go=lab]')
 for(let mode of [8,7,1,2,3,4,5,6]){
  if(mode===7)await p.evaluate(()=>receive([0,2,7,21,28,77]))
  await click('#modes button:nth-child('+mode+')')
  if(mode===8)await p.screenshot({path:'/tmp/fc/volume.jpg',type:'jpeg',quality:95})
  let pending=p.waitForEvent('download')
  await click('#saveGlb')
  let dl=await pending,name=mode===8?'demo/World_in_a_Cube.glb':'/tmp/fc/'+mode+'.glb'
  await dl.saveAs(name)
  let raw=readFileSync(name)
  let doc=JSON.parse(raw.slice(20,20+raw.readUInt32LE(12)))
  assert.equal(doc.nodes[0].children.length,27)
  assert.equal(doc.nodes.filter(n=>/^[URFDLB]-[1-9]$/.test(n.name)).length,54)
  let {issues,info}=await validator.validateBytes(new Uint8Array(raw))
  console.log(mode,info.totalTriangleCount,issues.numErrors,issues.numWarnings,issues.messages.filter(x=>x.severity<2).slice(0,1))
  if(issues.numErrors||issues.numWarnings)process.exitCode=1
 }
}finally{await b.close()}
