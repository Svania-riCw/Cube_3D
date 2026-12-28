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
let sites=JSON.parse(read('continuum/atlas/catalog.json'))
for(let s of sites.slice(0,6)){
 put('site'+s.id,'demo/Heritage_3D/'+s.model+'.glb')
 put('view'+s.id,'journey/data/view'+s.id+'.jpg')
 put('edo'+s.id,'web/assets/picture_cube/exhibit/'+'URFDLB'[s.id]+'.jpg')
 put('art'+s.id,'web/assets/picture_cube/art/'+'URFDLB'[s.id]+'.jpg')
 for(let n of ['edo','bridge','art'])put('h'+n+s.id,'continuum/assets/'+n+s.id+'.png')
}
for(let [id,path] of Object.entries({arch:'journey/data/bridge.bin',cloud:'heritage/data/cend.bin',sample:'journey/cv/input.jpg',front:'journey/cv/rectified.png'}))put(id,path)
for(let id of [136,135,77,139,137,138,...sites.filter(s=>s.kind==="designed").map(s=>s.id)])put('packed'+id,'demo/CUBE_3D/'+sites[id].model+'.glb',true)
const forest=[...read('web/themes/pixel.css','utf8').matchAll(/url\("(data:image\/svg[^"]+)"\)/g)]
for(const [i,id] of ['clouds','woods'].entries())put(id,Buffer.from(decodeURIComponent(forest[i][1].split(',').slice(1).join(','))))
put('pixel','continuum/fonts/fusion-pixel-12px-proportional-zh_hans.otf.woff2')
const js=(await build({entryPoints:['continuum/mirror/film.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')},nodePaths:[deps]})).outputFiles[0].text
write(out+'/film.html',html+'<script type=module>'+js.replaceAll('</script','<\\/script')+'</script>')
