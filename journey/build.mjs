import {build} from 'esbuild'
import {readFileSync as read,writeFileSync as write,mkdirSync} from 'node:fs'
import {resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
mkdirSync('/tmp/fc',{recursive:true})
const deps=dirname(fileURLToPath(import.meta.url))+'/node_modules'
const b64=f=>read(f).toString('base64'),asText=f=>read(f,'utf8')
const snap=JSON.parse(read('web/assets/picture_cube/exhibit/result.json'))
const bundle=async entry=>(await build({entryPoints:['journey/'+entry+'.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')},nodePaths:[deps]})).outputFiles[0].text.replaceAll('</script','<\\/script')
let scripts=''
function asset(id,path){scripts+='<script type="application/octet-stream" id="'+id+'">'+b64(path)+'</script>'}
for(let [i,n] of ['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman'].entries()){
 const f='URFDLB'[i]
 asset('site'+i,'demo/Heritage_3D/'+n+'.glb')
 asset('view'+i,'journey/data/view'+i+'.jpg')
 asset('painting'+i,'web/assets/picture_cube/exhibit/'+f+'.jpg')
 asset('height'+i,'web'+snap.height_maps[f])
}
for(let [k,p] of Object.entries({hand:'journey/data/hand.jpg',arch:'journey/data/bridge.bin',cloud:'heritage/data/cend.bin'}))asset(k,p)
const output=(page,js)=>page.replace('<!--BODY-->',()=>scripts+'<script type="module">'+js+'</script>')
if(process.argv.includes('film'))write(process.env.BOOK||'/tmp/fc/film.html',output('<!doctype html><meta charset="utf-8"><canvas id="movie"></canvas><!--BODY-->',await bundle('export')))
else{
 for(let id of ['pose','triface'])asset(id,'journey/data/'+id+'.onnx')
 asset('score','journey/data/score.m4a')
 for(let [id,f] of [['ort','ort.wasm.min.mjs'],['ortMod','ort-wasm-simd-threaded.mjs'],['ortWasm','ort-wasm-simd-threaded.wasm']])asset(id,deps+'/onnxruntime-web/dist/'+f)
 const js=await bundle('solver')
 const ledger=JSON.parse(asText('heritage/data/trials.json')).trials.filter(x=>x.verified).sort((a,b)=>a.moves.length-b.moves.length)[0]
 const app=asText('postmark/app.js').replace('let run=++loadId;', 'parent.receive(ids.slice());let run=++loadId;')
 const inner=await build({stdin:{contents:app,resolveDir:resolve('postmark')},bundle:true,write:false,format:'esm',minify:true,
  plugins:[{name:'shared-glb',setup(b){b.onLoad({filter:/viewer\.js$/},arg=>({contents:asText(arg.path).replace("$('asset'+id)","parent.document.getElementById('site'+id)")}))}}],
  alias:{three:resolve('web/vendor/three.module.min.js')}})
 const page=asText('postmark/index.html').replace('<!--DATA-->',()=>'<script type="application/json" id="trail">'+JSON.stringify(ledger)+'</script><script type="module">'+inner.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>')
 for(let [id,content] of [['worker',js],['mapFile',page]])scripts+='<script type="application/octet-stream" id="'+id+'">'+Buffer.from(content).toString('base64')+'</script>'
 asset('opus','journey/data/score.opus')
 write('demo/World_in_a_Cube.html',output(asText('journey/index.html'),await bundle('app'))+'<!--'+asText('demo/THIRD_PARTY.txt')+asText(deps+'/cubejs/LICENSE')+asText('journey/ORT_LICENSE.txt')+'-->')
}
