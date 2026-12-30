import {readFileSync,writeFileSync} from 'node:fs'
const doc=readFileSync('continuum/launch/cross54.html','utf8')
const params=readFileSync('.cube-local/cross54/demo.json','utf8')
writeFileSync('demo/CUBE_Cross54.html',doc.replace('/*NETWORK*/null',()=>params))
