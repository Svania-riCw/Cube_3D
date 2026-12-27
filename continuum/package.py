"""Create a standalone player and a runnable companion scanner in a single archive."""
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from pathlib import Path
import json
demo=Path('demo')
assert len(json.loads(Path('postmark/sites.json').read_text()) )==100
audit=json.loads(Path('journey/data/audit.json').read_text())
assert len(audit['trials'])==24 and all(t['verified'] and t['metrics']['exact_stickers']==54 for t in audit['trials'])
target=demo/'CUBE.zip'
with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=2) as z:
 def put(f,inside=None):
  p=Path(f)
  assert p.is_file() and p.stat().st_size>0,p
  z.write(p,'CUBE/'+(inside or p.as_posix()),compress_type=ZIP_STORED if p.suffix in {'.pt','.mp4','.jpg','.png'} else ZIP_DEFLATED)
 for f in ['run_web.py','run_cube.sh','requirements.txt','LICENSE','demo/THIRD_PARTY.txt']:
  put(f)
 for f in ['CUBE.html','CUBE.md','CUBE.jpg','CUBE.mp4','CUBE.glb','CUBE_Studio.jpg','CUBE_Scan.jpg']:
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
 places=json.loads(Path('postmark/sites.json').read_text())
 for a in places:a.pop('t',None)
 z.writestr('CUBE/Evidence/sites.json',json.dumps(places,ensure_ascii=False,indent=2))
 for f,n in [('journey/ORT_LICENSE.txt','ORT.txt'),('journey/CUBEJS_LICENSE.txt','cubejs.txt'),('.cube-local/journey/ultralytics-8.3.170.dist-info/licenses/LICENSE','Ultralytics.txt'),('.cube-local/journey/onnxruntime/ThirdPartyNotices.txt','ORT-ThirdPartyNotices.txt')]:
  put(f,'Licenses/'+n)
 z.writestr('CUBE/README.md','''# CUBE · 方寸世界

双击 [demo/CUBE.html](demo/CUBE.html) 即可离线演示。要使用原相机服务，请在本目录运行 `python run_web.py --cube`。详见 [演示与安装说明](demo/CUBE.md)。短片在 [demo/CUBE.mp4](demo/CUBE.mp4)。
''')
with ZipFile(target) as z:
 assert z.testzip() is None
 assert len([n for n in z.namelist() if n.endswith('.glb')])==7
 print('Archive verified:',len(z.namelist()),target.stat().st_size)
