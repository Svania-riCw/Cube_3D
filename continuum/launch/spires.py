"""Recompute view correspondences and the six film-only depth maps for Selimiye."""
import os,json,zipfile,glob
from itertools import combinations
from pathlib import Path
from PIL import Image
import numpy as np,cv2,onnxruntime as ort
cv2.setNumThreads(2)
out=Path(os.environ['MIRROR_WORK'])/'spire'
out.mkdir(exist_ok=True)
z=zipfile.ZipFile(glob.glob('.cube-local/heritage/raw/seli*')[0])
names=json.load(open('heritage/data/seli_views.json'))
rgb=[]
for i,v in enumerate([96,72,114,24,30,132]):
    path=next(x for x in z.namelist() if x.endswith('/images/'+names[v]))
    dest=out/f'view{i}.jpg'
    dest.write_bytes(z.read(path))
    im=Image.open(dest).convert('RGB')
    w,h=im.size
    rgb.append(np.asarray(im.crop(((w-h)//2,0,(w+h)//2,h)).resize((192,192),Image.Resampling.LANCZOS),np.float32).transpose(2,0,1)/255)
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
session=ort.InferenceSession('models/depth_v3/distill.onnx',opts,providers=['CPUExecutionProvider'])
maps=np.stack([session.run(None,{'rgb':rgb[i][None]})[0][0,0] for i in [0,1,3,2,4,5]])
lo,hi=np.quantile(maps,[.02,.98],axis=(1,2),keepdims=True)
depth=np.rint(np.clip((maps-lo)/(hi-lo).clip(1e-6),0,1)*255).astype('uint8')
(out/'distill.bin').write_bytes(depth.tobytes()+Path('continuum/depth/distill.bin').read_bytes()[depth.size:])
for j,im in enumerate(depth):Image.fromarray(im).save(out/f'depth{j}.png')
cv2.setRNGSeed(26)
sift = cv2.SIFT_create(nfeatures=4800)
matcher = cv2.BFMatcher()
images = []
for i in range(6):
    im = cv2.imread(str(out) + f'/view{i}.jpg', cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    im = cv2.resize(im, (1200, round(h*1200/w)), interpolation=cv2.INTER_AREA)
    pts, desc = sift.detectAndCompute(im, None)
    images.append((np.float32([p.pt for p in pts]), desc, im.shape[::-1]))

best = None
for i, j in combinations(range(6), 2):
    left, right = images[i], images[j]
    pairs = [(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(left[1],right[1],k=2) if m.distance<.72*n.distance]
    if len(pairs)<10: continue
    a,b = [side[0][idx] for side,idx in zip((left,right), np.array(pairs).T)]
    F, mask = cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,1.5,.999,6000)
    if F is None or F.shape!=(3,3): continue
    valid = mask.ravel().astype(bool)
    candidates = np.column_stack((a[valid]/left[2], b[valid]/right[2]))
    selected = []
    for v in candidates:
        if np.min(v)<.03 or np.max(v)>.97: continue
        if all(min(np.linalg.norm(v[:2]-q[:2]),np.linalg.norm(v[2:]-q[2:]))>.034 for q in selected):
            selected.append(v)
        if len(selected)==22: break
    score = len(candidates),len(selected)
    print(i,j,len(pairs),score)
    if best is None or best[0]<score:
        best = score,dict(views=[i,j],matches=len(pairs),inliers=len(candidates),points=np.round(selected,6).tolist())
assert best and best[0][1]>=8
(out/'correspondences.json').write_text(json.dumps(best[1],indent=1)+'\n')
a=np.load('.cube-local/heritage/baked/seliuv.npz')
with (out/'spire.bin').open('wb') as f:
    assert len(a['v'])<65536
    for arr,dtype in [([len(a['v']),len(a['f'])],'<u4'),(a['v']+[0,0,.088],'<f4'),(a['uv'],'<f4'),(a['f'],'<u2')]:
        f.write(np.asarray(arr,dtype).tobytes())
