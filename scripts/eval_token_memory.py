"""Sequence inference from Qwen tokens only. Test references are opened after first acceptance."""
import argparse, json, os
import numpy as np
import torch
from train_token_memory import TokenMemory, load
from spatial_tokens import OUT, TEST, VAL, ROOT
from temporal_reconstruction import ORDER
from dense_camera import reconcile
from stream_cube import exact
from face_recovery import two_step
from cube_model import apply_moves, SOLVED_STATE

def heads(root=OUT,n=4):
    if (root/'selection.json').exists():
        ranks=json.loads((root/'selection.json').read_text())[:n]
    else:ranks=sorted(range(8),key=lambda j:json.loads((root/f'head{j}.json').read_text())['selected']['val_loss'])[:n]
    models=[]
    for i in ranks:
        data=load(root/f'head{i}.pt')
        model=TokenMemory(data['branch'])
        model.load_state_dict(data['weights'])
        models.append(model.eval())
    return models,ranks

class SpatialVotes:
    def __init__(self,models,mode='learned',*,solve=True):
        self.solve=solve
        self.models=models
        self.mode=mode
        self.bank=[[] for _ in range(6)]
        self.board=np.zeros((6,9,6),'f')
        self.counts=[0]*6
        self.candidate=self.solution=None
        self.rot=models[0].rotate.numpy()

    def merge(self,f):
        rows=self.bank[f]
        if len(rows)<2:return
        q,p,z=map(np.stack,zip(*[(r[0],r[1],r[2]) for r in rows]))
        variants=p[:,self.rot]
        # Score the four relative rolls. The appearance keys were trained on real
        # cross-view correspondences; color evidence guards against false matches.
        agree=np.einsum('isc,jrsc->ijr',p,variants)
        if self.mode=='learned':
            agree+=.2*np.einsum('isc,jrsc->ijr',z,z[:,self.rot])
        weights=np.clip((agree.max(2)-2.4)/3.,0,1)**2*q[None]
        anchor=weights.sum(1).argmax()
        keep=np.flatnonzero(weights[anchor]>.012)
        if len(keep)<2:return
        idx=self.rot[agree[anchor,keep].argmax(1)]
        pool=variants[keep,agree[anchor,keep].argmax(1)]
        prior=weights[anchor,keep,None]*pool.max(-1)**2
        if self.mode=='learned':
            fused=[]
            for j,m in enumerate(self.models):
                h,logit=[torch.stack([rows[u][3][j][k] for u in keep]) for k in (0,1)]
                order=torch.from_numpy(idx)
                batch=torch.arange(len(keep))[:,None]
                scores=m.fuse(h[batch,order][None],logit[batch,order][None],
                              torch.from_numpy(prior).float()[None])
                fused.append(scores[0].softmax(-1).numpy())
            vote=np.mean(fused,axis=0)
        else:
            vote=(pool*prior[...,None]).sum(0)
            vote/=np.maximum(vote.sum(-1,keepdims=True),1e-8)
        self.board[f]=vote
        self.board[f,4]=np.eye(6)[f]
        self.counts[f]=len(keep)
        if not self.solve or not min(self.counts):return
        scores=self.board.reshape(54,6)
        text=''.join(ORDER[c] for c in scores.argmax(1))
        result=exact(text)
        edits=0
        if not result:
            result=reconcile(scores)
            if not result:result=two_step(scores)
            if result:edits=len(result.get('inferred',[]))
        if result:
            if self.candidate==result['state']:
                self.solution=dict(**result,edits=edits)
            self.candidate=result['state']
        else:self.candidate=None

    @torch.inference_mode()
    def push(self,encoded,conf,ratio):
        p=torch.stack([l.softmax(-1)[:,:6] for h,l,k in encoded]).mean(0).numpy()
        z=torch.cat([k for h,l,k in encoded],-1).numpy()/np.sqrt(len(encoded))
        f=p[4].argmax()
        q=float(conf*ratio**.5*p.max(1).mean()**2)
        if p[4,f]<.36 or q<.10:return
        rows=self.bank[f]
        rows.append((q,p,z,encoded))
        if len(rows)>20:rows.pop(np.argmin([a[0] for a in rows[:-3]]))
        self.merge(f)

@torch.inference_mode()
def select_views(models,data):
    features=[m.encode(data['tokens']) for m in models]
    p=torch.stack([l.softmax(-1)[...,:6] for h,l,k in features]).mean(0)
    score=(data['conf']*data['ratio'].sqrt()*p.amax(-1).mean(-1).square()*p[:,4].amax(-1).sqrt())
    best={}
    for j,f in enumerate(data['frame'].tolist()):
        if f not in best or score[j]>score[best[f]]:best[f]=j
    for f,j in sorted(best.items()):
        yield j,[(h[j],l[j],k[j]) for h,l,k in features]

@torch.inference_mode()
def replay(i,models,mode,root=OUT,augment=False,stride=1):
    data=load(root/f'real{i}.pt')
    voter=SpatialVotes(models,mode)
    if augment:
        extra=load(root/f'alt{i}.pt')
        assert extra['n']==data['n'] and extra['rate']==data['rate']
        data={k:torch.cat([data[k],extra[k]]) for k in ('tokens','frame','conf','ratio','sec')}
    if stride>1:
        mask=data['frame'].remainder(stride)==0
        data={k:data[k][mask] for k in ('tokens','frame','conf','ratio','sec')}
    history=[]
    views=0
    for views,(j,encoded) in enumerate(select_views(models,data),1):
        voter.push(encoded,float(data['conf'][j]),float(data['ratio'][j]))
        seen=[int(n>0) for n in voter.counts]
        if not history or history[-1][1]!=seen:
            history.append([round(float(data['sec'][j]),3),seen])
        if voter.solution:break
    # No reference is available to the visual path or to candidate selection.
    from pre_baseline import source
    from real_sticker_data import reference
    truth=reference(source(i))
    solution=voter.solution
    match=None
    if solution:
        orig=''.join(ORDER[k] for k in truth.flat)
        match=solution['state']==orig and apply_moves(orig,solution['moves'])==SOLVED_STATE
    pattern=[max(int((np.rot90(face,k).flatten()==row.argmax(-1)).sum()) for k in range(4))
             if seen else 0 for row,face,seen in zip(voter.board,truth,voter.counts)]
    return dict(group=i,mode=mode,correct=match,faces=sum(c>0 for c in voter.counts),views=views,history=history,
                seconds=round(float(data['sec'][j]),3) if solution else None,
                edits=solution['edits'] if solution else None,pattern_matches=sum(pattern),face_matches=pattern)

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--groups',nargs='+',type=int,default=VAL)
    p.add_argument('--modes',nargs='+',default=['learned','mean'])
    p.add_argument('--augment',action='store_true')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--count',default=4,type=int)
    p.add_argument('--name',default='check')
    p.add_argument('--root',type=type(OUT),default=OUT)
    args=p.parse_args()
    torch.set_num_threads(1)
    models,ranks=heads(args.root,args.count)
    print('validation selection',ranks,flush=True)
    results=[]
    for i in args.groups:
        for mode in args.modes:
            row=replay(i,models,mode,args.root,args.augment,args.stride)
            results.append(row)
            print({k:v for k,v in row.items() if k not in ('history','face_matches')},flush=True)
            (args.root/(args.name+'.json')).write_text(json.dumps(dict(ranks=ranks,rows=results),indent=2)+'\n')
