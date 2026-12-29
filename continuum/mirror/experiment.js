// Use the same observations and Web Worker as chapters 3 and 6. Ground truth
// stays in this evaluation harness. The worker receives only measured borders.
import {bytes,blob,sets,captureGeoFaces,setJourney,captureClayFaces,preset} from '../core.js'
import {observe,observeDegraded,observeGeometry} from '../../journey/observe.js'
import {state} from '../sequence.js'
import trial from '../../journey/cv/trial.json'

export async function experiment(ids=preset){
 const scramble=trial.scramble.slice(0,8)
 const truth=state(scramble)
 const url=blob(bytes('matcher'),'text/javascript'),worker=new Worker(url)
 function run(input){
  return new Promise((resolve,reject)=>{
   worker.onerror=e=>reject(Error(e.message))
   worker.onmessage=({data})=>{
    if(data.error){reject(Error(data.error));return}
    const slots=Array.from(data.res,n=>[n>>2,n&3])
    const correct=slots.map(([k,r],i)=>k===truth[i][0]&&r===truth[i][1])
    const solved=data.valid&&correct.every(Boolean)&&state(scramble.concat(data.moves)).every(([k,r],i)=>i===k&&!r)
    resolve({exposure:data.exposure,slots,correct,count:correct.filter(Boolean).length,moves:data.moves,solved})
   }
   worker.postMessage(input)
  })
 }
 try{
  const {tiles,rawEdges,inEdges,deepEdges}=observeDegraded(sets.bridge,scramble,{bezel:true,lighting:true})
  const rgb=await run({mode:'baseline_l2',borders:rawEdges})
  const robust=await run({mode:'li_mgc_ecc',showExposure:true,rawEdges,inEdges,deepEdges,bezel:true,lighting:true})
  setJourney(ids)
  const {visCanvases,facesData}=captureGeoFaces()
  const clay=await run({mode:'baseline_l2',borders:observe(captureClayFaces(),scramble)})
  const geo=await run({mode:'geo_only',geoBorders:observeGeometry(facesData,scramble)})
  const audit={scramble,rgb:rgb.count,robust:robust.count,clay:clay.count,geometry:geo.count,verified:[robust.solved,geo.solved],moves:geo.moves}
  console.log('CV audit '+JSON.stringify(audit))
  if(!robust.solved||!geo.solved)throw Error('Blind replay failed '+JSON.stringify(audit))
  return {scramble,tiles,rgb,robust,clay,geo,plates:visCanvases,fields:facesData,profiles:observeGeometry(facesData,[])}
 }finally{worker.terminate();URL.revokeObjectURL(url)}
}
