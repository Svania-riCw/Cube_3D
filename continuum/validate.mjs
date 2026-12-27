import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import validator from 'gltf-validator'
const raw=read('demo/CUBE.glb')
const doc=JSON.parse(raw.slice(20,20+raw.readUInt32LE(12)))
assert.equal(doc.nodes[0].children.length,27)
assert.equal(doc.nodes.filter(n=>/^[URFDLB]-[1-9]$/.test(n.name)).length,54)
const {issues,info}=await validator.validateBytes(new Uint8Array(raw))
console.log('Triangles',info.totalTriangleCount,'errors',issues.numErrors,'warnings',issues.numWarnings,issues.messages.filter(x=>x.severity<2).slice(0,2))
assert.equal(issues.numErrors+issues.numWarnings,0)
