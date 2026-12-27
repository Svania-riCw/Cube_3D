import {film} from './sequence.js'
const c=document.getElementById('movie');c.width=innerWidth;c.height=innerHeight
const draw=film(c)
await document.fonts.ready
window.expose=t=>{draw(t);return c.toDataURL('image/jpeg',.957).split(',')[1]}
