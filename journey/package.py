"""Package the exhibition. The audio is embedded only in the film and player."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import json
demo=Path('demo')
name='World_in_a_Cube'
audit=json.loads(Path('journey/data/audit.json').read_text())
assert len(audit['trials'])==24 and all(t['verified'] and t['metrics']['exact_stickers']==54 for t in audit['trials'])
assert len(json.loads(Path('postmark/sites.json').read_text()))==100
output=demo/(name+'.zip')
with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=3) as z:
 def add(path,arc):
  f=Path(path)
  assert f.stat().st_size>0
  z.write(path,name+'/'+arc,compress_type=ZIP_STORED if f.suffix in {'.png','.jpg','.mp4'} else ZIP_DEFLATED)
 for suffix in ['.html','.mp4','.md','.jpg','.glb','_Studio.jpg']:
  add(demo/(name+suffix),name+suffix)
 for file in ['Heritage_README.md','Worlds_README.md','THIRD_PARTY.txt']:
  add(demo/file,file)
 for folder in ['Heritage_3D','Heritage_Evidence','Worlds_3D']:
  for f in sorted((demo/folder).glob('*')):
   if f.suffix in ['.glb','.jpg']:add(f,folder+'/'+f.name)
 for s,t in [('journey/data/audit.json','audit.json'),('postmark/sites.json','sites.json'),('journey/data/photos.json','bridge-views.json'),('web/assets/picture_cube/edo/sources.json','art-sources.json'),('journey/qa.json','qa.json')]:
  add(s,'Evidence/'+t)
 for s,t in [('journey/ORT_LICENSE.txt','ORT.txt'),('journey/CUBEJS_LICENSE.txt','cubejs.txt'),('.cube-local/journey/ultralytics-8.3.170.dist-info/licenses/LICENSE','Ultralytics.txt'),('.cube-local/journey/onnxruntime/ThirdPartyNotices.txt','ORT-ThirdPartyNotices.txt')]:
  add(s,'Licenses/'+t)
with ZipFile(output) as z:
 assert z.testzip() is None
 assert len([f for f in z.namelist() if f.endswith('.glb')])==15
 print('Archive verified:',len(z.infolist()),'entries',output.stat().st_size,'bytes')
