"""Camera poses and dense perspective depth from DA3-LARGE. Input photos stay in a local cache."""
import sys,os,time,json
from pathlib import Path
base=Path('.cube-local/atlas140')
sys.path.insert(0,str(base))
import torch,numpy as np,cv2
from safetensors.torch import load_file
from depth_anything_3.cfg import create_object
from omegaconf import OmegaConf
torch.set_num_threads(3);cv2.setNumThreads(1)
torch.set_grad_enabled(False)
torch.manual_seed(0)
device='cuda:'+os.getenv('DA_DEVICE','0');torch.cuda.set_device(device)
weights=base/'weights'
config=json.loads((weights/'config.json').read_text())
model=create_object(OmegaConf.create(config['config']))
print('ready for weights',flush=True)
while not (weights/'model.safetensors').exists():time.sleep(2)
data=load_file(weights/'model.safetensors',device='cpu')
incompat=model.load_state_dict({k.removeprefix('model.'):v for k,v in data.items()},strict=False,assign=True)
assert not incompat.unexpected_keys and all(k.startswith("head.scratch.output_conv2_aux.") for k in incompat.missing_keys)
model=model.to(device).eval()
print(torch.cuda.get_device_name(),flush=True)
dst=Path.home()/'cube_relief_runs/atlas140-geometric';dst.mkdir(exist_ok=True)
def infer(i):
 q=base/'input'/i
 info=json.loads((q/'index.json').read_text())
 images=[cv2.imread(str(q/(k+'.jpg')))[:,:,::-1] for k in info['files']]
 h,w=images[0].shape[:2];r=672/max(h,w)
 W,H=[14*max(16,round(v*r/14)) for v in (w,h)]
 x=np.stack([cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC) for a in images])
 t=torch.from_numpy(x).to(device).float()/255
 t=(t-t.new_tensor([.485,.456,.406]))/t.new_tensor([.229,.224,.225])
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  result=model(t.permute(0,3,1,2)[None],ref_view_strategy='first')
 attrs={k:v[0].float().cpu().numpy() for k,v in result.items() if torch.is_tensor(v) and k in ['depth','depth_conf','intrinsics','extrinsics','sky']}
 print(i,{k:a.shape for k,a in attrs.items()},np.round(np.percentile(attrs['depth'][0],[2,50,93]),3),flush=True)
 np.savez_compressed(dst/(i+'.tmp.npz'),**attrs);(dst/(i+'.tmp.npz')).replace(dst/(i+'.npz'))
names=sys.argv[1:] or sorted((q.name for q in (base/'input').iterdir()),key=int)
for i in names[int(os.getenv('SPLIT_ID','0'))::int(os.getenv('SPLITS','1'))]:infer(i)
