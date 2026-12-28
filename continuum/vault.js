import sites from './atlas/catalog.json'
import {bytes,blob} from './core.js'

const STORAGE_KEY='cube_world_vault_v1'

export const SHANGHAI={
 id:'shanghai',name:'上海 · 浦江两岸',tag:'SHANGHAI · 地图建模',
 sub:'东方明珠 · 上海中心 · 金茂 · 环球金融中心 · 中华艺术宫 · 外滩',
 ids:[140,141,142,143,144,145],custom:false
}

export const PRESET_CUBES=[
 {
  id:'silk-road',
  name:'古桥与丝路',
  tag:'MVS · 实景重建',
  sub:'真德雷古桥 · 玉皇阁 · 塞利米耶等 6 处实拍三维重建',
  ids:[3,2,1,4,5,0],
  custom:false
 },
 {
  id:'nyc-mirror',
  name:'纽约 · 镜像空间',
  tag:'NYC · 激光点云',
  sub:'帝国大厦 · 熨斗大厦 · 自由女神 · 古根海姆等 6 处曼哈顿地标',
  ids:[136,135,77,139,137,138],
  custom:false
 },
 SHANGHAI,
 {
  id:'paris-lidar',
  name:'巴黎测绘',
  tag:'PARIS · 激光点云',
  sub:'巴黎圣母院 · 卢浮宫 · 凯旋门 · 圣心大教堂 · 蓬皮杜 · 歌剧院',
  ids:[109,116,110,114,119,112],
  custom:false
 },
 {
  id:'wonders',
  name:'世界奇观精选',
  tag:'ATLAS · 五大洲',
  sub:'天坛 · 泰姬陵 · 悉尼歌剧院 · 严岛神社 · 奇琴伊察 · 姬路城',
  ids:[7,21,95,14,81,13],
  custom:false
 },
 {
  id:'eurasia-mvs',
  name:'欧亚古迹巡礼',
  tag:'MVS · 多视角',
  sub:'庆州塔 · 真德雷古桥 · 佛国寺 · 西大神堡 · 釜山 · 海恩斯鞋屋',
  ids:[104,2,105,103,107,100],
  custom:false
 }
]

const shotUrls=new Map()
export function siteShot(id){
 if(!shotUrls.has(id))shotUrls.set(id,blob(bytes('shot'+id),'image/jpeg'))
 return shotUrls.get(id)
}

const thumbCache=new Map()
export function getCubeThumb(id){return thumbCache.get(id)||null}
export function setCubeThumb(id,canvas){
 try{thumbCache.set(id,canvas.toDataURL('image/png'))}catch{}
}

function readCustom(){
 try{
  const raw=localStorage.getItem(STORAGE_KEY)
  if(!raw)return []
  const arr=JSON.parse(raw)
  if(!Array.isArray(arr))return []
  return arr.filter(c=>c&&typeof c.name==='string'&&Array.isArray(c.ids)&&c.ids.length===6&&c.ids.every(i=>Number.isInteger(i)&&i>=0&&i<sites.length))
 }catch{return []}
}

function writeCustom(list){
 localStorage.setItem(STORAGE_KEY,JSON.stringify(list))
}

export function getVault(){
 return [...PRESET_CUBES,...readCustom()]
}

export function addCustomCube(name,ids){
 const custom=readCustom()
 const clean=(name||'').trim()||('记忆宫殿 #'+(custom.length+1))
 const names=ids.map(i=>sites[i]?.n||'').filter(Boolean)
 const item={
  id:'custom-'+Date.now(),
  name:clean,
  tag:'专属记忆宫殿',
  sub:names.slice(0,4).join(' · ')+(names.length>4?' 等 6 处':''),
  ids:ids.slice(0,6),
  custom:true
 }
 custom.push(item)
 writeCustom(custom)
 return item
}

export function removeCustomCube(id){
 const custom=readCustom().filter(c=>c.id!==id)
 writeCustom(custom)
 thumbCache.delete(id)
}

export function findVaultCube(ids){
 if(!ids||ids.length!==6)return null
 const key=ids.join(',')
 return getVault().find(c=>c.ids.join(',')===key)||null
}

export function renameCustomCube(id,name){
 const list=readCustom()
 const entry=list.find(c=>c.id===id)
 if(!entry||!name.trim())return
 entry.name=name.trim().slice(0,20)
 writeCustom(list)
 return entry.name
}
