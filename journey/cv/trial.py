from pathlib import Path
import cv2, json, random, sys
import numpy as np
sys.path.insert(0,'src')
import supercube_model as sm
from picture_cube_solver import blind_solve_picture_cube,evaluate_prediction
from picture_relief import predict_depth,height_field
order='URFDLB'
def read(i):
 a=cv2.imread('journey/data/view%d.jpg'%i);h,w=a.shape[:2];x=(w-h)//2
 return cv2.resize(a[:,x:x+h,::-1],(1152,1152),interpolation=cv2.INTER_AREA)
faces={f:read(i) for f,i in zip(order,[0,1,3,2,4,5])}
out=Path('journey/cv')
rgb=faces['F']
cv2.imwrite(str(out/'bridge-depth.png'),height_field(rgb,predict_depth([rgb])[0]))
print('relief ready',flush=True)
r=random.Random(3407)
ref,scr=sm.generate_supercube_scramble(10,r)
patches=sm.render_supercube_patches(faces,ref,384,0)
tiny=[cv2.resize(x,(96,96),interpolation=cv2.INTER_AREA) for x in patches]
result={'scramble':scr,'views':[0,1,3,2,4,5]}
for mode in ('li_mgc','li_mgc_dino'):
 t=blind_solve_picture_cube(tiny,mode=mode)
 m=t['solve_result'].get('moves',[])
 result[mode]=dict(metrics=evaluate_prediction(ref,t['inferred_state']),moves=m,verified=bool(ref.apply_moves(m).is_solved()),tile_ids=list(map(int,t['tile_ids'])),oris=list(map(int,t['oris'])))
 print(mode,result[mode]['metrics'],len(m),result[mode]['verified'],flush=True)
 (out/'trial.json').write_text(json.dumps(result,indent=2))
