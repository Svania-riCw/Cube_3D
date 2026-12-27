"""Round-trip the published binaries and replay recorded predictions without inference."""
import base64, json, sys, struct, zipfile
from pathlib import Path
import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from supercube_model import SupercubeState, render_supercube_patches
from picture_cube_solver import reconstruct_solved_face_images

data=root/'heritage/data'
demo=root/'demo'
ids='yuh seli cend fulle det sri'.split()
titles='Yuhuang Selimiye Cendere Fullerton Detroit Mariamman'.split()
faces='URFDLB'
def read(path):
 b=path.read_bytes()
 magic,ver,size,n=struct.unpack_from('<IIII',b)
 assert magic==0x46546c67 and ver==2 and size==len(b)
 doc=json.loads(b[20:20+n])
 def attr(k):
  a=doc['accessors'][k]
  v=doc['bufferViews'][a['bufferView']]
  return np.frombuffer(b,dtype={5126:'<f4',5123:'<u2'}[a['componentType']],offset=28+n+v['byteOffset'],count=v['byteLength']//(4 if a['componentType']==5126 else 2)).reshape(-1,3)
 tiles={}
 for node in doc['nodes']:
  if 'mesh' not in node or node['name'].startswith('Cubie '):continue
  tris=[attr(p['attributes']['POSITION'])[attr(p['indices'])] for p in doc['meshes'][node['mesh']]['primitives']]
  tiles[node['name']]=np.concatenate(tris)
 return doc,tiles

def audit():
 h=(demo/'Cube_3D_Heritage.html').read_text().split('id="capture">',1)[1].split('</script>',1)[0]
 bundle=json.loads(h)
 cube,all_tiles=read(demo/'Heritage_3D/HeritageCube.glb')
 parents=[n for n in cube['nodes'] if n['name'].startswith('Cubie ')]
 assert len(parents)==27 and len(all_tiles)==54
 for n in parents:
  parent=np.array(n['translation'])
  assert len(n.get('children',[]))==np.abs(parent).sum()
  for k in n.get('children',[]):
   t=cube['nodes'][k]
   rot=Rotation.from_quat(t['rotation'])
   i=int(t['name'][-1])-1
   assert np.allclose(rot.apply([i%3-1,1-i//3,1]),parent)
   assert np.allclose(rot.apply([0,0,.494]),t['translation'])
 total=dict(fused_points=0,train_views=0,held_views=0,triangles=0,tiles=0)
 for i,(s,name) in enumerate(zip(ids,titles)):
  glb=demo/('Heritage_3D/'+name+'.glb')
  assert base64.b64decode(bundle['glb'][i])==glb.read_bytes()
  for field,filename in [('clouds',s+'.bin'),('maps',faces[i]+'.png'),('photos','view'+str(i)+'.jpg')]:
   assert base64.b64decode(bundle[field][i])==(data/filename).read_bytes()
  _,tiles=read(glb)
  meta=json.loads((data/(s+'.json')).read_text())
  assert len(tiles)==9 and bundle['meta'][i]==meta
  selected=json.loads((data/(s+'_views.json')).read_text())
  held=json.loads((data/(s+'_held.json')).read_text())
  assert len(set(selected))==len(selected)==meta['cameras']
  assert not (set(selected)&{v['view'] for v in held})
  raw=root/'.cube-local/heritage/raw'/(meta['name']+'.zip')
  if raw.exists():
   with zipfile.ZipFile(raw) as z:
    def split(tag):return set(z.read(meta['name']+'/splits/'+tag+'.txt').decode().splitlines())
    assert set(selected)<=split('train') and {v['view'] for v in held}<=split('test')
  total['fused_points']+=meta['points']
  total['train_views']+=len(selected)
  total['held_views']+=len(held)
  assert abs(sum(c[1] for c in meta['cells'])-meta['volume'])<1e-5
  for j,(count,vol) in enumerate(meta['cells']):
   key=faces[i]+'-'+str(j+1)
   t=tiles[key]
   assert np.array_equal(t,all_tiles[key]) and len(t)==count
   v,f=np.unique(t.reshape(-1,3),axis=0,return_inverse=True)
   mesh=trimesh.Trimesh(v,f.reshape(-1,3),process=False)
   assert mesh.is_watertight and mesh.is_winding_consistent,key
   assert abs(mesh.volume/.991**2-vol)<1e-5 and mesh.volume>0,key
   total['tiles']+=1
   total['triangles']+=count
  print(name,'OK',meta['triangles'],flush=True)
 images={k:cv2.imread(str(data/(k+'.png')))[:,:,::-1].copy() for k in faces}
 trials=json.loads((data/'trials.json').read_text())
 assert bundle['records']==trials
 for tr in trials['trials']:
  actual=SupercubeState().apply_moves(tr['scramble'])
  assert tr['verified'] and actual.tile_ids==tr['ids'] and actual.oris==tr['rot']
  assert actual.apply_moves(tr['moves']).is_solved()
  patches=render_supercube_patches(images,actual,384,0)
  restored=reconstruct_solved_face_images(patches,SupercubeState(tr['ids'],tr['rot']))
  assert all(np.array_equal(images[k],restored[k]) for k in faces)
 total['exact_replays']=len(trials['trials'])
 print(total)
 assert total['exact_replays']==16
if __name__=='__main__':audit()
