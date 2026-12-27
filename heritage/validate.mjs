import {readFileSync,readdirSync} from 'node:fs'
import validator from 'gltf-validator'
import assert from 'node:assert/strict'
const path='demo/Heritage_3D/'
for(const name of readdirSync(path).filter(n=>n.endsWith('.glb'))){
 const raw=readFileSync(path+name)
 const data=JSON.parse(raw.slice(20,20+raw.readUInt32LE(12)).toString())
 const cube=name==='HeritageCube.glb'
 assert.equal(data.nodes[0].children.length,cube?27:9)
 assert.equal(data.images.length,cube?7:2)
 assert.equal(data.nodes.filter(o=>/^[URFDLB]-[1-9]$/.test(o.name)).length,cube?54:9)
 const {issues,info}=await validator.validateBytes(new Uint8Array(raw),{uri:name})
 console.log(name,info.totalTriangleCount,issues.numErrors,issues.numWarnings,issues.messages.filter(m=>m.severity<2).slice(0,2))
 if(issues.numErrors||issues.numWarnings)process.exitCode=1
}
