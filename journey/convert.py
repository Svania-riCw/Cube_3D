import torch
from ultralytics import YOLO
import onnxruntime as ort
from pathlib import Path
for label in ('triface','pose'):
 model=YOLO('models/cube_'+label+'_best.pt').model.float().eval()
 model.fuse()
 h=model.model[-1];h.export=True;h.format='onnx'
 img=torch.zeros(1,3,320,320)
 with torch.no_grad():
  print(label,model(img).shape)
  path=Path('journey/data')/(label+'.onnx')
  torch.onnx.export(model,img,str(path),opset_version=17,do_constant_folding=True,input_names=['rgb'],output_names=['pred'])
  opts=ort.SessionOptions();opts.intra_op_num_threads=3
  print(ort.InferenceSession(str(path),opts).run(None,{'rgb':img.numpy()})[0].shape)
