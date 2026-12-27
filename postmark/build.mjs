import {build} from 'esbuild'
import fs from 'node:fs'
import {resolve} from 'node:path'
const read=x=>fs.readFileSync(x,'utf8'),names=['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman']
let trial=JSON.parse(read('heritage/data/trials.json')).trials.filter(t=>t.verified).sort((a,b)=>a.moves.length-b.moves.length)[0]
const {outputFiles}=await build({entryPoints:['postmark/app.js'],bundle:true,format:'esm',write:false,minify:true,alias:{three:resolve('web/vendor/three.module.min.js')}})
const blobs=names.map((n,i)=>'<script type="application/octet-stream" id="asset'+i+'">'+fs.readFileSync('demo/Heritage_3D/'+n+'.glb').toString('base64')+'</script>').join('')
fs.writeFileSync('demo/Six_Postmarks.html',read('postmark/index.html').replace('<!--DATA-->',()=>'<script type="application/json" id="trail">'+JSON.stringify(trial)+'</script><script type="module">'+outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>'+blobs+'<!--'+read('demo/THIRD_PARTY.txt')+'-->'))
