// Independent of Python, Kociemba, labels.npy and the fitted models.
const {readFileSync,writeFileSync}=require('node:fs')
const assert=require('node:assert/strict')
const path=require('node:path')
const Cube=require('../continuum/node_modules/cubejs')
const lines=f=>readFileSync(f,'utf8').trim().split('\n').map(line=>JSON.parse(line))
const output=path.resolve(__dirname,'../reports/cube_vlm/temporal')
const archive=path.join(output,'replays.json')
const groups={
  baseline:Array.from({length:8},(_,i)=>'base'+i),
  fixed_dev:['devscan'],fixed_repeat:['blindscan'],
  variable_dev:['speed'],variable_repeat:['speedblind'],
  multiview_dev:['review'],multiview_repeat:['reviewblind'],
  persistent_dev:['newstress'],persistent_holdout:['stressfinal'],
  variable_extended:['varfinal'],persistent_extended:['stressdev']
}
function collect(root){
 const result={}
 for(const [name,dirs] of Object.entries(groups)){
  const data=lines(path.join(root,name.startsWith('persistent')?'iter2/fresh':'high','test.jsonl'))
  const rows=[],extended=[]
  let frames=0,additional=0
  for(const d of dirs){
   const folder=path.join(root,'iter2',d)
   const summary=JSON.parse(readFileSync(path.join(folder,'metrics.json')))
   const trials=lines(path.join(folder,'trials.jsonl'))
   assert.equal(trials.length,summary.cubes)
   frames+=summary.frames
   additional+=summary.additional_frames||0
   extended.push(...(summary.extended_indices||[]))
   for(const {index,result:r,verified} of trials){
    const {scramble,seed}=data[index]
    rows.push({index,seed,scramble:scramble.join(' '),state:r.state||null,
               moves:r.ok?r.moves.join(' '):null,reason:r.ok?undefined:r.reason||'rescan',verified})
   }
  }
  result[name]={frames,extended,additional,rows}
 }
 return result
}
const db=process.argv[2]?collect(process.argv[2]):JSON.parse(readFileSync(archive))
const metrics={}
for(const [name,{frames,extended,additional,rows}] of Object.entries(db)){
 const first=/repeat|holdout|variable_extended/.test(name)?128:0
 assert.equal(rows.length,128)
 let success=0,rescan=0,wrong=0
 rows.forEach(({index,scramble,state,moves,verified},n)=>{
  assert.equal(index,first+n)
  if(moves===null){assert.equal(verified,false);rescan++;return}
  const cube=new Cube().move(scramble)
  const exact=cube.asString()===state
  const solved=cube.move(moves).isSolved()
  assert.equal(exact,solved,name+' '+index)
  assert.equal(solved,verified,name+' '+index)
  if(solved)success++
  else wrong++
 })
 metrics[name]={clips:rows.length,frames,success,rescan,wrong,extended,additional}
 console.log(name,success,rescan,wrong,extended,additional)
}
const sample=require('../continuum/spin_replay.json')
const row=db.multiview_dev.rows[sample.index]
assert.equal(sample.result.state,row.state)
assert.equal(sample.result.moves.join(' '),row.moves)
assert.equal(sample.history.at(-1).state.length,54)
if(process.argv[2]){
 writeFileSync(archive,JSON.stringify(db)+'\n')
 writeFileSync(path.join(output,'results.json'),JSON.stringify(metrics,null,2)+'\n')
}else assert.deepEqual(metrics,JSON.parse(readFileSync(path.join(output,'results.json'))))
