"""Create a portable, checked exhibit archive without cluster paths or raw captures."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import re
root=Path(__file__).resolve().parents[1]
d=root/'demo'
data=root/'heritage/data'
files={p.name:p for p in [d/'Heritage_README.md',d/'THIRD_PARTY.txt',*(d/('Cube_3D_Heritage.'+ext) for ext in ('jpg','html','mp4'))]}
for folder,pattern,count in [('Heritage_3D','*.glb',7),('Heritage_Evidence','*.jpg',6)]:
 found=sorted((d/folder).glob(pattern))
 assert len(found)==count
 files.update({str(p.relative_to(d)):p for p in found})
for tag,pattern in [('records','*.json'),('plans','?.png')]:
 files.update({tag+'/'+p.name:p for p in sorted(data.glob(pattern))})
for path in re.findall(r'\]\(([^)]+)\)',(d/'Heritage_README.md').read_text()):
 assert path.startswith('https://') or path in files,path
assert len([x for x in files if x.startswith('plans/')])==6
tmp=d/'Heritage_Package.partial'
with ZipFile(tmp,'w') as z:
 for name,path in files.items():
  assert path.stat().st_size>0
  z.write(path,name,compress_type=ZIP_STORED if path.suffix in ('.jpg','.mp4','.png') else ZIP_DEFLATED)
with ZipFile(tmp) as z:
 assert z.testzip() is None and set(z.namelist())==set(files)
 print('Checked',len(files),'entries,',tmp.stat().st_size,'bytes')
tmp.replace(d/'Heritage_Package.zip')
