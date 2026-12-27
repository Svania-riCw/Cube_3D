import {chromium} from 'playwright'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const b=await chromium.launch({executablePath:resolve('.cube-local/browser/chromium'),args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-sandbox','--no-zygote']})
try{
 const p=await b.newPage({viewport:{width:1000,height:680}}),errors=[]
 p.on('pageerror',e=>{console.log('ERROR',e.message);errors.push(e.message)})
 p.on('console',m=>{if(m.type()==='log')console.log(m.text().slice(0,180))})
 p.setDefaultTimeout(180000)
 await p.goto('file://'+resolve('demo/CUBE.html'))
 await p.waitForSelector('#enter')
 const data=await p.evaluate(async catalog=>{
  const $=id=>document.getElementById(id),click=s=>document.querySelector(s).click()
  const frame=()=>new Promise(r=>requestAnimationFrame(r))
  const ready=async f=>{for(let n=0;n<1200;n++){if(f())return;await frame()}throw Error('render timeout')}
  const atlas=()=>click('#chapters button:last-child')
  atlas();await frame()
  if($('library').children.length!==catalog.length)throw Error('catalog length')
  const images=Array.from($('library').querySelectorAll('img'))
  await Promise.all(images.map(im=>{im.loading='eager';return im.decode()}))
  const models=catalog.filter(a=>a.model)
  $('real').click()
  if($('library').children.length!==50)throw Error('3D filter')
  await document.fonts.ready
  const board=document.createElement('canvas'),w=416,h=350,margin=28
  board.width=5*w+2*margin;board.height=10*h+margin+134
  const g=board.getContext('2d')
  g.fillStyle='#fff1cb';g.fillRect(0,0,board.width,board.height)
  g.fillStyle='#60310e';g.fillRect(0,0,board.width,115)
  g.fillStyle='#ffdd84';g.font='54px Pixel';g.fillText('方寸世界   /   50 处三维重建',46,77)
  g.fillStyle='#fff3cf';g.font='27px Pixel';g.textAlign='right';g.fillText('15 处多视角实拍    +    35 处激光点云     /     每面 9 块',board.width-48,72)
  g.textAlign='left'
  for(let i=0;i<models.length;i+=6){
   $('clear').click();$('real').click()
   const group=models.slice(i,i+6)
   for(const site of [...group,...models.slice(0,6-group.length)])click('#library [data-id="'+site.id+'"]')
   $('send').click();await ready(()=>$('map').hidden&&$('faces').children.length===7)
   for(const [j,site] of group.entries()){
    const idx=i+j
    const btn=$('faces').children[j+1]
    if(btn.textContent!==site.n)throw Error(site.n)
    btn.click();await frame();await frame()
    const c=$('orbit'),x=idx%5*w+margin,y=Math.floor(idx/5)*h+134
    g.fillStyle='#efdaac';g.fillRect(x+5,y+5,w-10,h-10)
    g.fillStyle='#fff8de';g.fillRect(x+8,y+8,w-16,h-16)
    g.drawImage(c,x+12,y+12,w-24,(w-24)*c.height/c.width)
    const pixels=g.getImageData(x+w/2-75,y+95,150,120).data
    if(pixels.filter((v,k)=>k%4===0&&v<238).length<800)throw Error('blank '+site.n)
    g.fillStyle=site.kind==='mvs'?'#ad531e':'#266457';g.fillRect(x+21,y+h-54,49,36)
    g.font='24px Pixel';g.fillStyle='#fff9dd';g.fillText(String(idx+1).padStart(2,'0'),x+30,y+h-28)
    g.fillStyle='#4d250b';g.fillText(site.n,x+83,y+h-28,w-99)
    console.log(idx+1,site.n)
   }
   atlas();await frame()
  }
  return board.toDataURL('image/jpeg',.94).split(',')[1]
 },JSON.parse(readFileSync('continuum/atlas/catalog.json')))
 assert.deepEqual(errors,[])
 writeFileSync('demo/CUBE_50.jpg',Buffer.from(data,'base64'))
}finally{await b.close()}
