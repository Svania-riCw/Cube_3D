// Run only after the two clips have been decoded independently.
const Cube=require('../continuum/node_modules/cubejs')
const fs=require('node:fs'),assert=require('node:assert/strict')
const [a,b,out]=process.argv.slice(2)
const clips=[a,b].map(file=>JSON.parse(fs.readFileSync(file)))
const {state,moves}=clips[0].result
assert.equal(state?.length,54)
for(const {result,split_checks} of clips){
 assert.equal(result.ok,true)
 assert.equal(result.state,state)
 assert(Cube.fromString(state).move(result.moves.join(' ')).isSolved())
 for (const split of Object.values(split_checks))assert.equal(split.state,state)
}
const stats=clips.map(c=>({detectedFrames:c.detected_frames,candidates:c.detections,
 mirror:c.result.mirror,corrections:c.result.corrected.length}))
fs.writeFileSync(out,JSON.stringify({state,moves,stats},null,2)+'\n')
console.log('Both videos and their four splits agree. Solved in',moves.length,'moves.')
