"""Embed the calibrated textured cuts in glTF with local origins at each cubie."""
from cut import *
from stone import section
from struct import pack
class File:
 def __init__(self):
  self.b=bytearray()
  self.obj=dict(asset=dict(version="2.0",generator="Heritage Atlas",copyright="Photo textures derived from FUNES Open 3D Architecture Dataset, CC BY-NC 4.0"),scene=0,scenes=[dict(nodes=[0])],nodes=[],meshes=[],materials=[],accessors=[],bufferViews=[],images=[],textures=[])
  self.base=self.mat('Graphite',[.034,.041,.044,1])
  self.side=self.mat('Section',None,'stone')
 def push(self,k,item):
  self.obj[k].append(item);return len(self.obj[k])-1
 def buf(self,b,target=0):
  entry=dict(buffer=0,byteOffset=len(self.b),byteLength=len(b))
  self.b.extend(b);self.b.extend(bytes((-len(b))%4))
  if target:entry['target']=target
  return self.push('bufferViews',entry)
 def attr(self,a,indices=False):
  a=np.ascontiguousarray(a,dtype='<u2' if indices else '<f4')
  assert np.isfinite(a).all()
  k=dict(bufferView=self.buf(a.tobytes(),34963 if indices else 34962),count=a.size if indices else len(a),
     componentType=5123 if indices else 5126,type='SCALAR' if indices else ('VEC3' if a.shape[1]==3 else 'VEC2'))
  if not indices:
   k.update(min=a.min(0).tolist(),max=a.max(0).tolist())
  return self.push('accessors',k)
 def mat(self,label,color=None,src=None):
  p=dict(metallicFactor=0.,roughnessFactor=.84)
  if color:p['baseColorFactor']=color
  else:
   i=self.push('images',dict(mimeType='image/jpeg',bufferView=self.buf(section() if src=='stone' else (D/(src+'atlas.jpg')).read_bytes())))
   p['baseColorTexture']=dict(index=self.push('textures',dict(source=i)))
  return self.push('materials',dict(name=label,pbrMetallicRoughness=p,doubleSided=False))
 def prim(self,v,f,n,mat):
  assert len(v)<65536
  at=dict(POSITION=self.attr(v[:,:3]),NORMAL=self.attr(n))
  if v.shape[1]>3:at['TEXCOORD_0']=self.attr(v[:,3:])
  return dict(attributes=at,indices=self.attr(f,True),material=mat)
 def node(self,parent,name,q=None,pos=None,mesh=None):
  o=dict(name=name)
  if pos is not None:o.update(translation=[float(a) for a in pos])
  if q is not None:o.update(rotation=q.as_quat().tolist())
  if mesh is not None:o.update(mesh=mesh)
  idx=self.push('nodes',o)
  if parent is not None:self.obj['nodes'][parent].setdefault('children',[]).append(idx)
  return idx
 def save(self,name):
  self.obj['buffers']=[dict(byteLength=len(self.b))]
  j=json.dumps(self.obj,separators=(',',':'),allow_nan=False).encode()
  j+=b' '*((-len(j))%4)
  (out/(name+'.glb')).write_bytes(pack('<III',0x46546c67,2,len(j)+len(self.b)+28)+pack('<II',len(j),0x4e4f534a)+j+pack('<II',len(self.b),0x004e4942)+self.b)
def build(sites,name,cube,credit=None):
 a=File()
 if credit:a.obj['asset']['copyright']=credit
 rot=[Rotation.from_euler('xy',d,degrees=True) for d in [[-90,0],[0,90],[0,0],[90,0],[0,-90],[0,180]]]
 root=a.node(None,name,None if cube else rot[0])
 holders={}
 if cube:
  box=tr.creation.box([.985]*3)
  v=box.triangles.reshape(-1,3)
  core=a.push('meshes',dict(primitives=[a.prim(v,np.arange(len(v)).reshape(-1,3),np.repeat(box.face_normals,3,axis=0),a.base)]))
  for xyz in np.ndindex(3,3,3):
   pos=tuple(np.array(xyz)-1)
   holders[pos]=a.node(root,'Cubie '+','.join(map(str,pos)),pos=pos,mesh=core)
 for s in sites:
  asset=np.load(D/(s+'tiles.npz'))
  mat=a.mat(s,None,s)
  f=SCENES.index(s)
  for i in range(9):
   x,y=i%3-1,1-i//3
   prim=[]
   for j in [0,3]:
    pos,faces,nor=[asset['arr_'+str(i*6+j+k)] for k in range(3)]
    if not len(faces):continue
    if j==3:pos=np.column_stack((pos,(pos[:,0]+pos[:,1])/.991,pos[:,2]*.5))
    material=mat if j==0 else a.side
    if len(pos)<65536:prim.append(a.prim(pos,faces,nor,material))
    else:
     # Partition into 16-bit primitives without dropping geometry.
     for off in range(0,len(faces),20000):
      ids,idx=np.unique(faces[off:off+20000],return_inverse=True)
      prim.append(a.prim(pos[ids],idx.reshape(-1,3),nor[ids],material))
   idx=a.push('meshes',dict(primitives=prim))
   if cube:
    parent=holders[tuple(np.rint(rot[f].apply([x,y,1])).astype(int))]
    a.node(parent,FACE[f]+'-'+str(i+1),rot[f],rot[f].apply([0,0,.494]),idx)
   else:a.node(root,FACE[f]+'-'+str(i+1),None,[x,y,0],idx)
 a.save(name)
if __name__=='__main__':
 for s in sys.argv[1:] or SCENES:
  build([s],TITLES[SCENES.index(s)],False)
 if not sys.argv[1:]:build(SCENES,'HeritageCube',True)
