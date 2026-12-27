import {build} from 'esbuild'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
const names=['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman'],ids=['yuh','seli','cend','fulle','det','sri']
const load=f=>readFileSync(f).toString('base64')
const pack={records:JSON.parse(readFileSync('heritage/data/trials.json')),glb:names.map(n=>load('demo/Heritage_3D/'+n+'.glb')),
  meta:ids.map(n=>JSON.parse(readFileSync('heritage/data/'+n+'.json'))),
  maps:[...'URFDLB'].map(n=>load('heritage/data/'+n+'.png')),photos:ids.map((_,i)=>load('heritage/data/view'+i+'.jpg')),
  clouds:ids.map(n=>load('heritage/data/'+n+'.bin'))}
const js=await build({entryPoints:['heritage/app.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')}})
const html=readFileSync('heritage/index.html','utf8').replace('<!--APP-->',()=>'<script type="application/json" id="capture">'+JSON.stringify(pack)+'</script><script type="module">'+js.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>')
writeFileSync('demo/Cube_3D_Heritage.html',html)
