import sys,json,random
from pathlib import Path
sys.path[:0]=['scripts','src']
sys.argv.append('--holdout')
from benchmark_relief import cases,blind_solve_picture_cube
files=sorted(Path('.cube-local/flowers_holdout').glob('*.jpg'))
random.Random(97102).shuffle(files)
errors=[]
for group,i,gt,obs in cases():
 if i not in (34,39): continue
 p=blind_solve_picture_cube(obs,mode='li_mgc_dino')['inferred_state']
 for k in range(54):
  if (gt.tile_ids[k],gt.oris[k])!=(p.tile_ids[k],p.oris[k]):
   print(i,k,gt.tile_ids[k],p.tile_ids[k],gt.oris[k],p.oris[k],flush=True)
   errors.append([i,k,(gt.oris[k]-p.oris[k])%4,files[6*i+k//9].name])
Path('journey/cv/errors.json').write_text(json.dumps(errors))
