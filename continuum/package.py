"""Check the unpacked demo. Only write an archive if explicitly requested."""
import argparse
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from pathlib import Path
import base64, hashlib, json, mmap
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--zip',action='store_true',help='Also export demo/CUBE.zip')
args=parser.parse_args()
demo=Path('demo')
version=hashlib.sha256()
for filename in ['CUBE.mp4','CUBE.webm']:
 version.update((demo/filename).read_bytes())
with (demo/'CUBE_Live.html').open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as live:
 assert live.find(f'data-version="{version.hexdigest()[:16]}"'.encode())>=0,'Rebuild with node continuum/build.mjs service'
with (demo/'CUBE.html').open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as offline:
 marker=b'id="filmData">'
 pos=offline.find(marker)
 embedded=base64.b64encode((demo/'CUBE.webm').read_bytes())+b'</script>'
 start=pos+len(marker)
 assert pos>=0 and offline[start:start+len(embedded)]==embedded,'Rebuild with node continuum/build.mjs'
 del embedded
places=json.loads(Path('continuum/atlas/catalog.json').read_text())
verified=json.loads(Path('continuum/atlas/validation.json').read_text())
assert len(places)==len(verified)
assert set(verified)=={x['model'] for x in places if 'model' in x}
assert all(x['errors']==x['warnings']==0 and len(x['blocks'])==9 and min(x['blocks'])>0 for x in verified.values())
audit=json.loads(Path('journey/data/audit.json').read_text())
assert len(audit['trials'])==24 and all(t['verified'] and t['metrics']['exact_stickers']==54 for t in audit['trials'])
for model in verified.values():
 path=Path(model['path'])
 assert path.is_file() and path.stat().st_size>0,path
print('Demo verified:',len(verified),'sites, video version',version.hexdigest()[:16])
if not args.zip:
 raise SystemExit(0)
target=demo/'CUBE.zip.part'
with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
 def put(f,inside=None):
  p=Path(f)
  assert p.is_file() and p.stat().st_size>0,p
  z.write(p,'CUBE/'+(inside or p.as_posix()),compress_type=ZIP_STORED if p.suffix in {'.pt','.mp4','.webm','.jpg','.png'} else ZIP_DEFLATED)
 for f in ['run_web.py','run_cube.sh','requirements.txt','LICENSE','demo/THIRD_PARTY.txt']:
  put(f)
 for f in ['CUBE.html','CUBE_CV_Guide.html','CUBE.en.srt','CUBE.md','CUBE.jpg','CUBE.mp4','CUBE.webm','CUBE.glb','CUBE_Studio.jpg','CUBE_CV.jpg','CUBE_YOLO.mp4','CUBE_Selimiye.mp4','CUBE_VLM.jpg','CUBE_VLM.mp4','CUBE_ShanghaiTech.jpg','CUBE_Scan.jpg','CUBE_Map.jpg','CUBE_Live.html','CUBE_Original.glb','CUBE_Taj.jpg','CUBE_Atlas.csv','CUBE_World.jpg']:
  put(demo/f)
 for p in sorted(Path('src').glob('*.py')):put(p)
 for p in sorted(Path('src/translations').glob('*.json')):put(p)
 for p in sorted(Path('web').rglob('*')):
  if p.is_file() and p.suffix in {'.js','.html','.css','.jpg','.png','.json'}:put(p)
 for n in ['cube_pose_best','cube_triface_best','cube_color_roi_best']:put('models/'+n+'.pt')
 for folder in ['Heritage_3D','Heritage_Evidence']:
  for p in sorted((demo/folder).glob('*')):
   if p.suffix in ['.jpg','.glb'] and p.name!='HeritageCube.glb':put(p)
 for f,n in [('journey/data/audit.json','audit.json'),('heritage/data/trials.json','buildings.json'),('journey/data/photos.json','bridge-views.json'),('journey/cv/trial.json','bridge-solve.json'),('web/assets/picture_cube/edo/sources.json','art-sources.json')]:
  put(f,'Evidence/'+n)
 put('continuum/atlas/validation.json','Evidence/validation.json')
 put('continuum/atlas/credits.json','Evidence/photo-credits.json')
 for p in Path('continuum/fonts').rglob('*.txt'):put(p,'Licenses/FusionPixel/'+str(p.relative_to('continuum/fonts')))
 for a in places:
  if not a.get('model'):continue
  if a['id']>=6:put(verified[a['model']]['path'])
  k=a['shot'] if a['kind']=='mvs' else a['model']
  src=Path('heritage/data' if a['id']<6 else 'continuum/atlas/records')/(k+'.json')
  put(src,'Evidence/reconstruction/'+a['model']+'.json')
 z.writestr('CUBE/Evidence/sites.json',json.dumps(places,ensure_ascii=False,indent=2))
 for f,n in [('journey/ORT_LICENSE.txt','ORT.txt'),('journey/CUBEJS_LICENSE.txt','cubejs.txt'),('.cube-local/journey/ultralytics-8.3.170.dist-info/licenses/LICENSE','Ultralytics.txt'),('.cube-local/journey/onnxruntime/ThirdPartyNotices.txt','ORT-ThirdPartyNotices.txt')]:
  put(f,'Licenses/'+n)
 put('demo/CUBE_100.jpg')
 put('demo/CUBE_140.jpg')
 z.writestr('CUBE/README.md','''# CUBE · 方寸世界

双击 [demo/CUBE.html](demo/CUBE.html) 即可离线演示。要使用原相机服务，请在本目录运行 `python run_web.py --cube`。详见 [演示与安装说明](demo/CUBE.md)。短片在 [demo/CUBE.mp4](demo/CUBE.mp4)。
''')
with ZipFile(target) as z:
 assert z.testzip() is None
 expected={'CUBE/'+model['path'] for model in verified.values()}|{'CUBE/demo/CUBE.glb','CUBE/demo/CUBE_Original.glb'}
 assert {n for n in z.namelist() if n.endswith('.glb')}==expected
 for name in ['CUBE.mp4','CUBE.webm','CUBE.html','CUBE_Live.html']:
  assert z.getinfo('CUBE/demo/'+name).file_size==(demo/name).stat().st_size,name
 target.replace(demo/'CUBE.zip')
 target=demo/'CUBE.zip'
 print('Archive verified:',len(z.namelist()),target.stat().st_size)
