import {build} from 'esbuild'
import {readFileSync as read,writeFileSync as save} from 'node:fs'
import {resolve} from 'node:path'
const code=(await build({entryPoints:['journey/cv/talk.js'],write:false,bundle:true,format:'esm',minify:true,alias:{three:resolve('web/vendor/three.module.min.js')},plugins:[{name:'presentation',setup(b){
 b.onLoad({filter:/journey\/core\.js$/},({path})=>{
 let contents=read(path,'utf8')
 contents=contents.slice(0,contents.indexOf('export const hand='))+`
 export const photos=await Promise.all(list(6,i=>pic('view'+i)))
 export const paint=[0,1,3,2,4,5].map(i=>{
  const c=document.createElement('canvas');c.width=c.height=1152
  const v=photos[i],h=v.height;c.getContext('2d').drawImage(v,(v.width-h)/2,0,h,h,0,0,1152,1152);return c
 })
 `+contents.slice(contents.indexOf('let ab=bytes'))
 contents=contents.replace("bytes('height'+i)","bytes('depth')")
 contents=contents.slice(0,contents.indexOf('const microMat='))+contents.slice(contents.indexOf("graph.set('color'"))
 return {contents}
 })
}}]})).outputFiles[0].text
const assets={depth:'journey/cv/bridge-depth.png',arch:'journey/data/bridge.bin',cloud:'heritage/data/cend.bin',raw:'journey/cv/input.jpg',front:'journey/cv/rectified.png',evidence:'demo/Heritage_Evidence/Cendere.jpg'}
;['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman'].forEach((n,i)=>{assets['site'+i]='demo/Heritage_3D/'+n+'.glb';assets['view'+i]='journey/data/view'+i+'.jpg'})
const embedded=Object.entries(assets).map(([id,path])=>'<script type="application/octet-stream" id="'+id+'">'+read(path).toString('base64')+'</script>').join('')
save('demo/CV_Bridge.html',read('journey/cv/index.html','utf8').replace('<!--app-->',()=>embedded+'<script type=module>'+code.replaceAll('</script','<\\/script')+'</script><!--'+read('demo/THIRD_PARTY.txt','utf8')+'-->'))
