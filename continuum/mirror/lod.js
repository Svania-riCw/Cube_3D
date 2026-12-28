import * as T from 'three'
// Cluster vertices in site space for the distant, repeated street blocks only.
// Keep original UVs per corner so cuts between texture charts stay sharp.
export function streetModel(source,buffers){
 const byMaterial=new Map()
 source.updateMatrixWorld()
 source.traverse(m=>{
  if(!m.isMesh)return
  let d=byMaterial.get(m.material)
  if(!d){d={bins:new Map(),triangles:[]};byMaterial.set(m.material,d)}
  let {position:p,normal:n,uv}=m.geometry.attributes
  const v=new T.Vector3(),verts=[]
  for(let i=0;i<p.count;i++){
   v.fromBufferAttribute(p,i).applyMatrix4(m.matrixWorld)
   let key=Math.round(v.x*14)+Math.round(v.y*14)*256+Math.round(v.z*14)*65536
   let a=d.bins.get(key)
   if(!a){a=[0,0,0,0];d.bins.set(key,a)}
   a[0]+=v.x;a[1]+=v.y;a[2]+=v.z;a[3]++
   verts.push([a,n.getX(i),n.getY(i),n.getZ(i),uv.getX(i),uv.getY(i)])
  }
  const idx=m.geometry.index.array
  for(let i=0;i<idx.length;i+=3){
   const a=verts[idx[i]],b=verts[idx[i+1]],c=verts[idx[i+2]]
   if(a[0]!==b[0]&&b[0]!==c[0]&&a[0]!==c[0])d.triangles.push(a,b,c)
  }
 })
 const out=new T.Group()
 for(let [mat,{triangles}] of byMaterial){
  const geo=new T.BufferGeometry(),pos=[],normal=[],uv=[]
  for(let [[x,y,z,k],a,b,c,u,v] of triangles){pos.push(x/k,y/k,z/k);normal.push(a,b,c);uv.push(u,v)}
  if(!pos.length)continue
  for(let [name,values,n] of [['position',pos,3],['normal',normal,3],['uv',uv,2]])geo.setAttribute(name,new T.Float32BufferAttribute(values,n))
  buffers.push(geo);out.add(new T.Mesh(geo,mat))
 }
 return out
}
