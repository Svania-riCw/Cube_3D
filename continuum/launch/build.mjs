import {build} from 'esbuild'
import {resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
import {readFileSync as read,writeFileSync as write,mkdirSync} from 'node:fs'
import {gzipSync} from 'node:zlib'
const deps=resolve(dirname(fileURLToPath(import.meta.url)),'node_modules')
const out=process.env.MIRROR_WORK||'/tmp/cubepass/worlds'
mkdirSync(out,{recursive:true})
let html='<!DOCTYPE html><meta charset="utf-8"><canvas id="movie"></canvas>'
function put(id,path,zip=false){
 let b=Buffer.isBuffer(path)?path:read(path)
 html+='<script type="application/octet-stream" id="'+id+'">'+(zip?gzipSync(b,{level:1}):b).toString('base64')+'</script>'
}
for(const variant of ['scratch','distill'])put('depth_'+variant,(variant==='distill'?out+'/spire/':'continuum/depth/')+variant+'.bin')
let sites=JSON.parse(read('continuum/atlas/catalog.json'))
for(let s of sites.slice(0,6)){
 put('site'+s.id,'demo/Heritage_3D/'+s.model+'.glb')
 put('view'+s.id,out+'/spire/view'+s.id+'.jpg')
 put('edo'+s.id,'web/assets/picture_cube/exhibit/'+'URFDLB'[s.id]+'.jpg')
 put('art'+s.id,'web/assets/picture_cube/art/'+'URFDLB'[s.id]+'.jpg')
 for(let n of ['edo','bridge','art'])put('h'+n+s.id,(n==='bridge'?out+'/spire/depth':'continuum/assets/'+n)+s.id+'.png')
}
for(let [id,path] of Object.entries({arch:out+'/spire/spire.bin',atlas:'.cube-local/heritage/baked/seliatlas.jpg',pair:out+'/spire/correspondences.json',cloud:'heritage/data/seli.bin',sample:'journey/cv/input.jpg',front:'journey/cv/rectified.png'}))put(id,path)
put('sequence',out+'/sequence.json')
put('yolo',out+'/shots/photos.json')
for(let i=0;i<6;i++)for(const id of ['shot','patch'])put(id+i,out+'/shots/'+id+i+'.jpg')
for(let i=0;i<144;i++)put('cam'+i,out+'/camera/'+String(i).padStart(4,'0')+'.jpg')
const matcher=await build({entryPoints:['continuum/solver.js'],bundle:true,write:false,minify:true,nodePaths:[deps]})
put('matcher',Buffer.from(matcher.outputFiles[0].contents))
const js=(await build({entryPoints:['continuum/launch/film.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')},nodePaths:[deps]})).outputFiles[0].text
write(out+'/film.html',html+'<script type=module>'+js.replaceAll('</script','<\\/script')+'</script>')
