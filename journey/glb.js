// Export rigid groups with local pivots and embedded terrain maps, no external URIs.
export function glb(root,name,plane){
 const doc={asset:{version:'2.0',generator:'World in a Cube',copyright:'FUNES.WORLD Research Team, Open 3D Architecture Dataset (CC BY-NC 4.0), IGN LiDAR HD & BD ORTHO (Licence Ouverte 2.0), USGS 3DEP, NYS Orthoimagery, Wikimedia Commons contributors (see Evidence/photo-credits.json), DA3-LARGE inference, Natural Earth, UNESCO, Art Institute of Chicago. See accompanying credits.'},scene:0,scenes:[{name,nodes:[0]}],nodes:[],meshes:[],accessors:[],materials:[],images:[],textures:[],buffers:[],bufferViews:[]}
 const blocks=[],matIds=new Map(),meshIds=new Map()
 let length=0
 function store(array,target){
   let id=doc.bufferViews.length
   doc.bufferViews.push({buffer:0,byteOffset:length,byteLength:array.byteLength,target})
   let bytes=new Uint8Array((array.byteLength+3)&~3)
   bytes.set(new Uint8Array(array.buffer,array.byteOffset,array.byteLength))
   blocks.push(bytes);length+=bytes.length;return id
 }
 function accessor(array,n,bounds=false){
   let a={bufferView:store(array,n===1?34963:34962),componentType:array instanceof Float32Array?5126:array instanceof Uint32Array?5125:5123,
      count:array.length/n,type:['','SCALAR','VEC2','VEC3'][n]}
   if(bounds){
     a.min=[Infinity,Infinity,Infinity];a.max=[-Infinity,-Infinity,-Infinity]
     for(let i=0;i<array.length;i++){
       let j=i%3;a.min[j]=Math.min(a.min[j],array[i]);a.max[j]=Math.max(a.max[j],array[i])
     }
   }
   return doc.accessors.push(a)-1
 }
 function material(m){
   if(matIds.has(m))return matIds.get(m)
   let pbr={baseColorFactor:[...m.color.toArray(),1],metallicFactor:0,roughnessFactor:.83}
   if(m.map){
     let imageSource=m.map.image
     if(!imageSource.toDataURL){
       let c=document.createElement('canvas');c.width=imageSource.width;c.height=imageSource.height
       c.getContext('2d').drawImage(imageSource,0,0);imageSource=c
     }
     let raw=atob(imageSource.toDataURL('image/jpeg',.97).split(',')[1])
     let image=doc.images.push({bufferView:store(Uint8Array.from(raw,s=>s.charCodeAt(0))),mimeType:'image/jpeg'})-1
     pbr.baseColorTexture={index:doc.textures.push({source:image})-1}
   }
   let id=doc.materials.push({pbrMetallicRoughness:pbr})-1;matIds.set(m,id);return id
 }
 function geometry(obj){
   let geo=obj.geometry,mat=material(obj.material),key=geo.uuid+mat
   if(meshIds.has(key))return meshIds.get(key)
   let a=geo.attributes
   const attr={POSITION:accessor(a.position.array,3,true)}
   let normal=a.normal.array.slice()
   for(let j=0;j<normal.length;j+=3)if(!normal[j]&&!normal[j+1]&&!normal[j+2])normal[j+2]=1
   attr.NORMAL=accessor(normal,3)
   if(a.color)attr.COLOR_0=accessor(a.color.array,3)
   if(obj.material.map)attr.TEXCOORD_0=accessor(a.uv.array.map((x,i)=>i%2&&obj.material.map.flipY?1-x:x),2)
   const prim={attributes:attr,material:mat}
   if(geo.index)prim.indices=accessor(geo.index.array,1)
   let id=doc.meshes.push({primitives:[prim]})-1;meshIds.set(key,id);return id
 }
 function visit(o,label){
   let node={name:label,translation:o.position.toArray(),rotation:o.quaternion.clone().normalize().toArray(),scale:o.scale.toArray()},index=doc.nodes.push(node)-1
   if(plane&&o===root)node.rotation=[-Math.SQRT1_2,0,0,Math.SQRT1_2]
   if(o.geometry)node.mesh=geometry(o)
   let children=o.children.filter(c=>c.visible).map((c,i)=>visit(c,c.name||label+'-'+(i+1)))
   if(children.length)node.children=children
   return index
 }
 visit(root,name)
 if(!doc.images.length){delete doc.images;delete doc.textures}
 doc.buffers.push({byteLength:length})
 let json=new TextEncoder().encode(JSON.stringify(doc)),n=(json.length+3)&~3
 let data=new Uint8Array(28+n+length),view=new DataView(data.buffer)
 const word=(i,x)=>view.setUint32(i,x,true)
 word(0,0x46546c67);word(4,2);word(8,data.length);word(12,n);word(16,0x4e4f534a)
 data.fill(32,20,20+n);data.set(json,20)
 word(20+n,length);word(24+n,0x004e4942)
 let offset=28+n
 for(let b of blocks){data.set(b,offset);offset+=b.length}
 return data
}
