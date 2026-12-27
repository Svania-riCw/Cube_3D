"""Cook scene geometry and finite rigid slot transitions for the standalone exhibit."""
from pathlib import Path
import sys, json, zipfile
import numpy as np
sys.path.insert(0,'src')
import supercube_model as s
from cube_model import _IDX_TO_COORD
D=Path('journey/data')
def place(slots):
 # Explore the orbit of each physical piece under all 18 turns.
 out=[]
 for group in slots:
  start=tuple((k,0) for k in group)
  seen={start};todo=[start]
  while todo:
   state=todo.pop()
   for dst,ang in s._MOVE_TABLES.values():
    child=tuple((dst[k],(a+ang[k])%4) for k,a in state)
    if child not in seen:seen.add(child);todo.append(child)
  assert len(seen)==24
  out.append([[j,[list(t) for t in st]] for st in sorted(seen) for j,g in enumerate(slots) if sorted(g)==sorted(t[0] for t in st)])
 return out
(D/'rules.json').write_text(json.dumps(dict(m=s._MOVE_TABLES,edges=s.EDGE_SLOTS,corners=s.CORNER_SLOTS,opts=[place(s.EDGE_SLOTS),place(s.CORNER_SLOTS)],single=s.SINGLE_CENTER_180,pair={a+b:v for (a,b),v in s.PAIR_CENTER_90.items()}),separators=(',',':')))
b=Path('.cube-local/heritage/baked')
a=np.load(b/'cenduv.npz')
with (D/'bridge.bin').open('wb') as o:
 for t,dtype in [([len(a['v']),len(a['f'])],'<u4'),(a['v'],'<f4'),(a['uv'],'<f4'),(a['f'],'<u2')]:
  o.write(np.array(t,dtype).tobytes())
# The camera flies under the intact arch, before any exhibit cut.
v=a['v'];f=a['f'];p=v[f]
start=np.array([-.07,-1.85,.294]);end=np.array([.06,.37,.294])
# Segment / triangle intersection, Möller-Trumbore.
edge1=p[:,1]-p[:,0];edge2=p[:,2]-p[:,0]
d=end-start;h=np.cross(d,edge2)
dot=lambda x,y:np.sum(x*y,axis=1)
det=dot(edge1,h);det[abs(det)<1e-12]=np.nan
t=start-p[:,0];u=dot(t,h)/det
q=np.cross(t,edge1);v=dot(q,d)/det;dist=dot(q,edge2)/det
hits=(u>=0)&(v>=0)&(u+v<=1)&(dist>0)&(dist<1)
print('camera path hits',hits.sum());assert not hits.any()
with zipfile.ZipFile('.cube-local/heritage/raw/cendere-bridge.zip') as z:
 names=json.loads(Path('heritage/data/cend_views.json').read_text())
 import cv2
 numbers=[46,59,91,112,37,129]
 (D/'photos.json').write_text(json.dumps([names[i] for i in numbers]))
 for j,i in enumerate(numbers):
  (D/f'view{j}.jpg').write_bytes(z.read('cendere-bridge/images/'+names[i]))
