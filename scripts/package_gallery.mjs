// Bundle the verified exhibit for offline playback, including all six height fields.
import {build} from 'esbuild';
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {resolve} from 'node:path';

const folder='web/assets/picture_cube/exhibit';
const result=JSON.parse(readFileSync(folder+'/result.json','utf8'));
function url(path, type) {
  return 'data:image/'+type+';base64,'+readFileSync(path).toString('base64');
}
const art={};
for(const [face,path] of Object.entries(result.height_maps)){
  art[face]=url(folder+'/'+face+'.jpg','jpeg');
  result.height_maps[face]=url('web'+path,'png');
}
const entry=readFileSync('web/gallery.js','utf8')
  .replace("await fetch(folder+'result.json').then(r => r.json())",()=>JSON.stringify(result))
  .replace("Object.fromEntries(faces.map(f=>[f,folder+f+'.jpg']))",()=>JSON.stringify(art));
const js=await build({
  stdin:{contents:entry,resolveDir:resolve('web')},bundle:true,write:false,minify:true,format:'esm',
  alias:{three:resolve('web/vendor/three.module.min.js'),
         'three/addons/controls/OrbitControls.js':resolve('web/vendor/OrbitControls.js')}
});
const html=readFileSync('web/gallery.html','utf8')
  .replace(/<script type="importmap">.*?<\/script>/,'')
  .replace('href="./"','href="#"')
  .replace('<script type="module" src="./gallery.js"></script>',
    ()=>'<script type="module">'+js.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>');
mkdirSync('demo',{recursive:true});
writeFileSync('demo/Cube_3D_Shanhai.html',html);
