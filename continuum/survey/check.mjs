// Run from the project root after generating the reviewed atlas.
import {readFileSync as read,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import validator from 'gltf-validator'
const places=JSON.parse(read('continuum/atlas/catalog.json'))
const out={}
for(const a of places){
 assert.equal(places[a.id],a)
 assert.ok(read('continuum/atlas/shots/'+a.shot+'.jpg').length>500)
 assert.ok(a.model,a.n)
 const path='demo/'+(a.id<6?'Heritage_3D/':'CUBE_3D/')+a.model+'.glb'
 const raw=read(path),doc=JSON.parse(raw.slice(20,20+raw.readUInt32LE(12)))
 const {issues,info}=await validator.validateBytes(new Uint8Array(raw))
 const blocks=doc.nodes[0].children
 for(const i of blocks){
  const attrs=doc.meshes[doc.nodes[i].mesh].primitives.map(p=>doc.accessors[p.attributes.POSITION])
  for(const d of [0,1]){
   const edge=Math.max(...attrs.map(v=>v.max[d]))-Math.min(...attrs.map(v=>v.min[d]))
   assert.ok(edge>.94&&edge<1.01,a.n+' / '+i+' / '+edge)
  }
  assert.ok(Math.min(...attrs.map(v=>v.min[2]))<.025,a.n+' base')
 }
 const sums=blocks.map(i=>doc.meshes[doc.nodes[i].mesh].primitives.reduce((n,p)=>n+doc.accessors[p.indices].count/3,0))
 assert.ok(sums.length===9&&sums.every(n=>n>0),a.n)
 out[a.model]={name:a.n,path,errors:issues.numErrors,warnings:issues.numWarnings,triangles:info.totalTriangleCount,blocks:sums}
 assert.equal(issues.numErrors+issues.numWarnings,0,a.n)
}
assert.equal(Object.keys(out).length,places.length)
writeFileSync('continuum/atlas/validation.json',JSON.stringify(out,null,1))
console.log(places.length,'photos,',Object.keys(out).length,'scenes,',Object.values(out).reduce((x,a)=>x+a.triangles,0),'triangles')
