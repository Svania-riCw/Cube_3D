"""Score learned face alignment after freezing selection on a synthetic validation set."""
import os,json,torch
from cross54_faces import FaceQueries,make,boards,permutations,root
from score_cross54_real import reference
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
def model(d):
    net=FaceQueries(d['rounds'],d['triples'])
    net.load_state_dict(d['weights'])
    return net.eval().cuda()
def summary(pred,truth):
    h=(pred==truth)
    return dict(total=len(h),exact=int(h.all(-1).sum()),correct=int(h.sum()),accuracy=float(h.float().mean()))
@torch.no_grad()
def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.set_num_threads(1)
    torch.manual_seed(647322)
    candidates=[read(root/'faces'/f'{i}.pt') for i in range(4)]
    win=max(range(4),key=lambda i:tuple(a+b for a,b in zip(candidates[i]['clean'],candidates[i]['noisy'])))
    print('validation winner',win)
    net=model(candidates[win])
    inp=read(root/'real_inputs.pt')
    ids=sorted(i for i in inp if i!=14)
    p=torch.stack([inp[i]['board'] for i in ids]).cuda()
    # Freeze predictions before reading a single reference.
    output,u,att,_=net(p)
    pred=output.argmax(-1)
    roll=u.argmax(-1)
    local=p.argmax(-1)
    hard=local.gather(-1,net.roll[roll]).flatten(1)
    torch.save(dict(ids=ids,p=output.cpu(),u=u.cpu(),att=att.cpu(),hard=hard.cpu()),root/'face_predictions.pt')
    truth=torch.stack([reference(i) for i in ids]).cuda()
    opt=(local[:,:,net.roll]==truth.view(-1,6,1,9)).sum(-1).amax(-1).sum(-1)
    result=dict(chosen=win,real=summary(pred,truth),hard_roll=summary(hard,truth),groups=[],synthetic={})
    print('real',result['real'],result['hard_roll'])
    for i,g in enumerate(ids):
        row=dict(group=g,local_oracle=int(opt[i]),correct=int((pred[i]==truth[i]).sum()),roll=roll[i].tolist(),
                 hard=int((hard[i]==truth[i]).sum()),mean_conf=float(output[i].amax(-1).mean()))
        result['groups'].append(row)
        print(row)
    # Test synthetic roll independently of visual classification quality.
    y=boards(permutations(),4096)
    clean,r=make(y,net,False)
    noisy,_=make(y,net,True)
    for label,n in [('full',net),('pairs_only',model(candidates[3]))]:
        metrics={}
        for task,x in [('clean',clean),('noise',noisy)]:
            pred=[];hard=[]
            for chunk in x.split(256):
                z,pose,_,_=n(chunk)
                pred.append(z.argmax(-1))
                hard.append(chunk.argmax(-1).gather(-1,net.roll[pose.argmax(-1)]).flatten(1))
            metrics[task]=summary(torch.cat(pred),y)
            metrics[task]['hard_roll_exact']=summary(torch.cat(hard),y)['exact']
        result['synthetic'][label]=metrics
        print(label,metrics)
    from orientation_solver import _EDGES,_CORNERS
    for label,ref,learned in [('edges',_EDGES,net.pairs),('corners',_CORNERS,net.triplets)]:
        gt={tuple(sorted('URFDLB'.index(f)*9+j for f,j in zip(row[::2],row[1::2]))) for row in ref}
        result[label]=len(gt & set(map(tuple,learned.tolist())))
        assert result[label]==len(gt)
    (root/'face_results.json').write_text(json.dumps(result,indent=2))
    print('DONE')
if __name__=='__main__':run()
