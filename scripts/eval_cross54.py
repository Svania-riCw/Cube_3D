"""Direct evaluation. Predict before exposing the withheld poses or truth to metrics."""
import json,os,torch
from pathlib import Path
from train_cross54 import Cross54,load,features,metrics,targets,compact
root=Path('.cube-local/cross54')
cache=Path(os.environ['CROSS_CACHE'])
def restore(d):
    net=Cross54(d['mode'],d['hops'])
    net.load_state_dict(d['weights'])
    return net.eval().cuda()
def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def subset(b,i):
    return {k:v[i] for k,v in b.items()}
def join(b):
    # Two independent camera paths per test cube; keep their pose contexts separate.
    x={k:v.reshape(-1,2,16,*v.shape[2:]).flatten(1,2) for k,v in b.items() if k not in ('turns','action','truth','guide')}
    if 'truth' in b:
        assert torch.equal(b['truth'][0::2],b['truth'][1::2])
        x['truth']=b['truth'][0::2]
    return x
def pair_data(b):
    ids=torch.arange(len(b['truth']),device='cuda').view(-1,2,16).transpose(1,2).flatten()
    return subset(b,ids)
@torch.no_grad()
def score(net,b):
    x=features(b)
    pred=net(x)
    pose=pred[2].view(-1,2,16,24).flatten(1,2)
    out,s,w=net.attend(join(x),pose)
    # Scores below never feed into the model.
    result={}
    for group,sl in [('random',slice(0,None,2)),('guided',slice(1,None,2)),('all',slice(None))]:
        result[group]=metrics(*(p[sl] for p in pred),targets(subset(b,sl)))
    result['two']=metrics(out,s,pose,w,targets(join(b)))
    return result,pred[0].argmax(-1),out.argmax(-1)

if __name__=='__main__':
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.set_num_threads(1)
    weights={}
    for version in ('v1','v2'):
        for rank in range(4):
            weights[version+'_'+str(rank)]=read(root/version/(str(rank)+'.pt'))
    chosen=max(weights,key=lambda k:(weights[k]['metrics']['exact_covered'],weights[k]['metrics']['correct_seen']))
    print('winner by validation',chosen,flush=True)
    test=pair_data(load(cache,'test'))
    assert not test['guide'][::2].any() and test['guide'][1::2].all()
    training=set()
    for split in ['train','extra','val']:
        training.update(map(bytes,load(cache,split)['truth'].cpu().numpy()))
    boards=set(map(bytes,test['truth'].cpu().numpy()))
    assert len(boards)==512 and training.isdisjoint(boards)
    report=dict(chosen=chosen,unique_test_cubes=len(boards),versions={})
    saved={}
    for name,d in weights.items():
        net=restore(d)
        stats,pred,paired=score(net,test)
        report['versions'][name]={k:v for k,v in d.items() if k!='weights'}|dict(test=stats)
        print(name,*(compact(v) for v in stats.values()),flush=True)
        saved[name]=(pred.cpu(),paired.cpu())
    torch.save(dict(saved=saved,truth=test['truth'].cpu(),ref=test['ref'].cpu()),root/'test_output.pt')
    (root/'direct.json').write_text(json.dumps(report,indent=2))
    print('DONE')
