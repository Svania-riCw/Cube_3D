import {build} from 'esbuild'
import {readFileSync,writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
const plans=process.env.MODE==='maps'?[]:[...'URFDLB'].map(f=>'data:image/png;base64,'+readFileSync('diorama/data/'+f+'.png').toString('base64'))
const js=await build({define:{PLANS:JSON.stringify(plans)},entryPoints:['diorama/app.js'],bundle:true,write:false,minify:true,format:'esm',alias:{three:resolve('web/vendor/three.module.min.js')}})
writeFileSync('demo/Cube_3D_Worlds.html',readFileSync('diorama/index.html','utf8').replace('<!--APP-->',()=>'<script type="module">'+js.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>'))
