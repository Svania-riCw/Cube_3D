import {chromium} from 'playwright'
import {resolve} from 'node:path'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const b=await chromium.launch({executablePath:process.env.CUBE_CHROME||resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 let p=await b.newPage({viewport:{width:1280,height:820}});p.setDefaultTimeout(100000)
 p.on('pageerror',e=>console.log('ERROR',e.message.slice(0,120)))
 await p.goto('file://'+resolve('demo/World_in_a_Cube.html'));await p.waitForSelector('#loading',{state:'hidden'})
 let click=s=>p.locator(s).first().click()
 await click('nav [data-go=cam]');await click('#scanMode')
 const faces='URFDLB',rules=JSON.parse(readFileSync('journey/data/rules.json'))
 let state=Array.from({length:54},(_,i)=>i/9|0)
 for(let m of "R2 U D2 B L2 F2 D'".split(' ')){let after=[];rules.m[m][0].forEach((j,i)=>after[j]=state[i]);state=after}
 for(let f=0;f<6;f++){
  let png=await p.evaluate(v=>{
   let c=document.createElement('canvas');c.width=c.height=600
   let g=c.getContext('2d');g.fillStyle='#96999c';g.fillRect(0,0,600,600)
   g.fillStyle='#101517';g.fillRect(141,141,318,318)
   for(let i=0;i<9;i++){g.fillStyle=['#efefef','#be2030','#18874b','#ebce18','#f0741c','#2044c3'][v[i]];g.fillRect(148+i%3*104,148+(i/3|0)*104,96,96)}
   return c.toDataURL().split(',')[1]
  },state.slice(f*9,f*9+9))
  await p.setInputFiles('#upload',{name:f+'.png',mimeType:'image/png',buffer:Buffer.from(png,'base64')})
  await p.waitForTimeout(200)
  await p.waitForFunction(()=>document.querySelector('#readout').textContent.includes('4 个角点')&&!document.querySelector('#capture').disabled)
  console.log(f,await p.textContent('#readout'));await click('#capture')
 }
 let raw=''
 for(let i=1;i<=6;i++){await click('#facescan button:nth-child('+i+')');raw+=await p.textContent('#grid9')}
 console.log('matches',[...raw].filter((c,i)=>faces[state[i]]===c).length)
 assert.equal(raw,state.map(i=>faces[i]).join(''))
 await click('#solveScan');await p.waitForFunction(()=>!document.querySelector('#solveScan').disabled)
 console.log('guide',await p.textContent('#notice'));assert.ok(await p.isVisible('#guideLab'))
 await click('#guideLab');await p.waitForFunction(()=>document.querySelector('#results').textContent.includes('已复原'))
 console.log('solved',await p.textContent('#results'))
}finally{await b.close()}
