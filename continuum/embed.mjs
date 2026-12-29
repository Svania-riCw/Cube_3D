import {build} from 'esbuild'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
const read=p=>readFileSync(p,'utf8')
// Compile the original scanner, including its 3D view, brush, two solver methods and calibration controls.
export async function scannerPage(){
 const html=read('web/index.html')
 const body=html.split('<body>')[1].split('<script type="module" src="./app.js"')[0]
 .replace('<div class="card camera-card">',read('continuum/scan.html')+'<div id="onlineCam" class="card camera-card">')
 .replace('<h1>Cube 3D</h1>','<h1>Cube 3D　/　识别工作台</h1>')
 .replace('<div class="topbar-actions">','<div class="topbar-actions"><button class="btn btn-secondary" id="switchScan"></button>')
 .replace(/<button id="btn-ar-coach"[\s\S]*?<\/button>/,'').replaceAll('最短解','两阶段')
 let src=read('web/app.js')
 src=src.slice(0,src.indexOf('if (_isPreviewMode) {'))
 .replace('async function apiPost(url, body = {}) {',`async function apiPost(url, body = {}) {
  if(!engine || localActive) return parent.cubeBridge.post(url,body)
 `)
 .replace('if (document.hidden) return;', 'if (document.hidden || !hostActive) return;')
 .replace('latestCamStatus = status;', 'if(!hostActive)return;latestCamStatus = status;if(status.camera_running && status.camera_ok&&!el.videoFeed.getAttribute("src"))el.videoFeed.src="/api/video_feed?t="+Date.now();')
 .replaceAll('最短解','两阶段')
 .replace('const _urlParams =', 'const _urlParams =')
 .replace("if (e.code === 'Space') {","if(localActive && e.code==='Space' && !solutionSteps.length){e.preventDefault();$('collect').click();return} if (e.code === 'Space') {")
 .replace("if (e.key === 'c' || e.key === 'C') {","if (!localActive && (e.key === 'c' || e.key === 'C')) {")
 // The module adapter shares the original lexical state; there is no colour re-entry step.
 src=src.replace('initLivePreviewGrid();\ninitBrushPalette();\ninitManualTurnButtons();\nclearSolutionUI();\nsyncCubeViews();','')
 const adapter=read('continuum/scanner.js').replace('on(\'switchScan\'', 'initLivePreviewGrid();initBrushPalette();initManualTurnButtons();clearSolutionUI();syncCubeViews();\non(\'switchScan\'')
 const code=(await build({stdin:{contents:src+'\n'+adapter,resolveDir:resolve('web')},write:false,bundle:true,format:'esm',minify:true,
   alias:{'three/addons/controls/OrbitControls.js':resolve('web/vendor/OrbitControls.js'),three:resolve('web/vendor/three.module.min.js')}})).outputFiles[0].text
 return '<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>'+read('web/style.css')+'\n'+read('web/themes/relief.css')+'\n'+read('web/themes/pixel.css')+'\n'+read('continuum/scan.css')+'</style><style>'+read('continuum/scan-cinema.css')+'</style><body><script>document.documentElement.dataset.theme=parent.document.documentElement.dataset.theme</script>'+body+'<script type=module>'+code.replaceAll('</script','<\\/script')+'</script></body>'
}
