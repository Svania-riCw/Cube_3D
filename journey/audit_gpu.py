"""Rerun recognition without a reference over three independently produced visual media."""
from pathlib import Path
import sys, json, torch, cv2, random
sys.path.insert(0,'src')
import supercube_model as sm
from picture_cube_solver import blind_solve_picture_cube,evaluate_prediction
dest=Path(sys.argv[1]);rng=random.Random(3407);dirs=['web/assets/picture_cube/exhibit/','diorama/data/','heritage/data/']
order='URFDLB'
imgs=[[cv2.resize(cv2.imread(d+f+('.jpg' if i==0 else '.png')),(1152,1152),interpolation=cv2.INTER_AREA)[:,:,::-1].copy() for f in order] for i,d in enumerate(dirs)]
rows=[]
for test in range(24):
 mode=test%4
 sel=[mode if mode<3 else (test//4+i)%3 for i in range(6)]
 faces={f:imgs[sel[i]][i] for i,f in enumerate(order)}
 ref,scr=sm.generate_supercube_scramble(8+test//4,rng)
 obs=sm.render_supercube_patches(faces,ref,384,0)
 tiny=[cv2.resize(x,(96,96),interpolation=cv2.INTER_AREA) for x in obs]
 r=blind_solve_picture_cube(tiny,mode='li_mgc_dino')
 metrics=evaluate_prediction(ref,r['inferred_state'])
 m=r['solve_result'].get('moves',[])
 rows.append(dict(selection=sel,scramble=scr,moves=m,metrics=metrics,verified=bool(metrics['exact_54'] and ref.apply_moves(m).is_solved())))
 print(test,metrics['exact_stickers'],len(m),rows[-1]['verified'],flush=True)
 dest.write_text(json.dumps(dict(device=torch.cuda.get_device_name(),seed=3407,trials=rows),indent=1))
