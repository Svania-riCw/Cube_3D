import {book} from './film.js'
const c=document.querySelector('#movie');c.width=innerWidth;c.height=innerHeight
const draw=book(c)
await document.fonts.ready
window.expose=t=>{draw(t);return c.toDataURL('image/jpeg',.962).split(',')[1]}
