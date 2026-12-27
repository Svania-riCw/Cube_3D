import {gzipSync} from 'node:zlib'
import {scannerPage} from './embed.mjs'
import {build} from 'esbuild'
import {readFileSync as read,writeFileSync as write} from 'node:fs'
import {resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
const service=process.argv.includes('service')
const deps=dirname(fileURLToPath(import.meta.url))+'/node_modules',movie=process.argv.includes('film')
const pack=async entry=>(await build({entryPoints:['continuum/'+entry+'.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')},nodePaths:[deps]})).outputFiles[0].text.replaceAll('</script','<\\/script')
let scripts=''
const put=(id,buf)=>scripts+='<script type="application/octet-stream" id="'+id+'">'+buf.toString('base64')+'</script>'
const asset=(id,path)=>put(id,read(path))
for(let [i,n] of ['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman'].entries()){
 asset('site'+i,'demo/Heritage_3D/'+n+'.glb');asset('view'+i,'journey/data/view'+i+'.jpg')
 for(let name of (movie?['edo','bridge']:['edo','art','photo','bridge'])){
  if(name!=='bridge')asset(name+i,'web/assets/picture_cube/'+(name==='edo'?'exhibit':name)+'/'+'URFDLB'[i]+'.jpg')
  asset('h'+name+i,'continuum/assets/'+name+i+'.png')
 }
}
for(let [id,f] of Object.entries({arch:'journey/data/bridge.bin',cloud:'heritage/data/cend.bin',sample:'journey/cv/input.jpg',front:'journey/cv/rectified.png'}))asset(id,f)
if(!movie){
 const places=JSON.parse(read('continuum/atlas/catalog.json'))
 for(const s of places){
  asset('shot'+s.id,'continuum/atlas/shots/'+s.shot+'.jpg')
  if(!service&&s.id>=6&&s.model)put('packed'+s.id,gzipSync(read('demo/CUBE_3D/'+s.model+'.glb'),{level:4}))
 }
 for(let [id,f] of Object.entries({pose:'journey/data/pose.onnx',score:'journey/data/score.m4a',opus:'journey/data/score.opus'}))asset(id,f)
 for(let [id,f] of [['ort','ort.wasm.min.mjs'],['ortMod','ort-wasm-simd-threaded.mjs'],['ortWasm','ort-wasm-simd-threaded.wasm']])asset(id,deps+'/onnxruntime-web/dist/'+f)
 put('worker',Buffer.from(await pack('solver')))
 put('originalScanner',Buffer.from(await scannerPage()))
}
let page=movie?'<!doctype html><meta charset="utf-8"><canvas id="movie"></canvas><!--BODY-->':read('continuum/index.html','utf8')
if(!movie)page=page.replace('</style>',()=>read('web/themes/pixel.css','utf8')+'\n@font-face{font-family:Pixel;src:url(data:font/woff2;base64,'+read('continuum/fonts/fusion-pixel-12px-proportional-zh_hans.otf.woff2').toString('base64')+')}\n'+read('continuum/pixel.css','utf8')+'</style>')
const js=await pack(movie?'export':'app')
write(movie?'/tmp/cubepass/film.html':service?'demo/CUBE_Live.html':'demo/CUBE.html',page.replace('<!--BODY-->',()=>scripts+'<script type="module">'+js+'</script>')+'<!--'+['demo/THIRD_PARTY.txt','journey/CUBEJS_LICENSE.txt','journey/ORT_LICENSE.txt'].map(x=>read(x,'utf8')).join('\n')+'-->')
