"""Apply the reviewed 90-site reconstruction set without renumbering the original atlas."""
from pathlib import Path
import json,os
from PIL import Image
from collections import Counter
base=Path('continuum/atlas')
here=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
write=lambda p,data:p.write_text(json.dumps(data,ensure_ascii=False,indent=1))
sites=read(here/'original.json');auth=read(base/'credits.json');extra=read(here/'credits.json')
raw=Path('.cube-local/atlas140/input');photos=base/'shots'
orig=read(Path('postmark/sites.json'))
assert len(orig)==100 and [(i['id'],i['n']) for i in sites[:100]]==[(i['id'],i['n']) for i in orig]
scans={53:'surveymont',54:'surveygard',69:'surveymaison'}
for a in sites:
 i=a['id']
 if a.get('model'):continue
 k=scans.get(i,f'view{i:03d}');f=read(base/'records'/(k+'.json'))
 assert (Path('demo/CUBE_3D')/(k+'.glb')).stat().st_size>1000
 a.update(kind='laser' if i in scans else 'inferred',model=k,points=f['points'])
 if i in scans:continue
 a.update(views=len(f['files']),fused=f['fused'],refs=[str(i) if j=='0' else str(i)+'_'+j for j in f['files']])
 for j,ref in enumerate(a['refs']):
  if ref not in auth:auth[ref]=extra[ref]
  auth[ref]['thumbnail']=f['urls'][j]
 a['shot']=a['refs'][0]
 im=Image.open(raw/str(i)/(f['files'][0]+'.jpg'));im.thumbnail((560,435));im.convert('RGB').save(photos/(a['shot']+'.jpg'),quality=92)
assert len({a['model'] for a in sites})==140
assert all((photos/(a['shot']+'.jpg')).is_file()for a in sites)
print(Counter(a['kind']for a in sites),Counter(a['kind']for a in sites[:100]))
inferred=[s for s in sites if s['kind']=='inferred']
print('photo inputs',sum(a['views']for a in inferred),'multiple',sum(a['views']>1 for a in inferred),'fused',sum(a['fused']>0 for a in inferred))
write(base/'catalog.json',sites);write(base/'credits.json',auth)
