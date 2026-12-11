import torch
import pytest
from dataclasses import replace
from streamid.config import Config
from streamid.identity import Identity,teacher_labels,assign_words,ObjectMemory
from streamid.objects import Objects
from streamid.reconstruction import Reconstruction
from streamid.losses import frame_loss
from streamid.rendering import global_channels,add_void_background
from streamid.backbone import camera_cached
from streamid.vendor.streamvggt.models.aggregator import Aggregator
from streamid.vendor.streamvggt.heads.camera_head import CameraHead

torch.set_num_threads(2)


@pytest.fixture
def c():
    return Config(tokens_per_frame=8,object_queries=4,feature_dim=32,reconstruction_dim=32,
        reconstruction_layers=2,reconstruction_heads=4,object_dim=16,object_layers=2,
        object_heads=4,id_slots=8,id_dim=16,id_layers=3,id_head_dim=8,id_relative_time_length=8,
        checkpoint_blocks=False)


def test_official_aggregator_causal_cache():
    torch.manual_seed(1)
    model=Aggregator(img_size=28,patch_size=14,embed_dim=32,depth=2,num_heads=4,patch_embed='conv').eval()
    images=torch.rand(1,4,3,28,28)
    all_frames,_=model(images)
    changed=images.clone();changed[:,3]=torch.rand_like(changed[:,3])*3
    perturbed,_=model(changed)
    for x,y in zip(all_frames,perturbed): torch.testing.assert_close(x[:,:3],y[:,:3],atol=2e-6,rtol=2e-6)
    cache=[None]*model.depth;steps=[]
    for t in range(4):
        values,_,cache=model(images[:,t:t+1],past_key_values=cache,use_cache=True,past_frame_idx=t)
        steps.append(values)
        assert cache[0][0].shape[2]==t+1
    for layer in range(model.depth):
        torch.testing.assert_close(all_frames[layer],torch.cat([s[layer] for s in steps],1),atol=2e-6,rtol=2e-6)


def test_official_camera_refinement_cache():
    torch.manual_seed(3)
    model=CameraHead(dim_in=32,trunk_depth=2,num_heads=4).eval()
    tokens=[torch.randn(1,4,5,32)]
    full=model(tokens)
    cache=[[None]*2 for _ in range(4)];frames=[]
    for t in range(4):
        result,cache=camera_cached(model,[tokens[0][:,t:t+1]],cache)
        frames.append(result)
    for i in range(4):
        torch.testing.assert_close(full[i],torch.cat([f[i] for f in frames],1),atol=3e-6,rtol=3e-6)
    for iteration in cache:
        assert iteration[0][0].shape[2]==4
    changed=[tokens[0].clone()];changed[0][:,3]+=10
    for x,y in zip(full,model(changed)): torch.testing.assert_close(x[:,:3],y[:,:3])


def test_teacher_labels_query_permutation_and_new(c):
    ids=torch.tensor([[12,25,0,0],[25,0,12,31],[0,31,0,12]])
    valid=ids>0
    words,targets,mapping=teacher_labels(ids,valid,c.id_slots,torch.Generator().manual_seed(1))
    assert targets[0,0]==c.id_slots and targets[1,3]==c.id_slots
    assert targets[1,2]==mapping[12] and targets[2,1]==mapping[31]
    assert words[0,0]==words[1,2]
    assert mapping!=teacher_labels(ids,valid,c.id_slots,torch.Generator().manual_seed(2))[2]


def test_motip_parallel_strict_past_and_streaming(c):
    torch.manual_seed(7)
    model=Identity(c).eval()
    x=torch.randn(4,4,c.object_dim);ids=torch.tensor([[2,5,8,8],[5,2,7,8],[2,7,8,8],[2,7,5,8]])
    valid=ids<c.id_slots;times=torch.arange(4)[:,None].expand(4,4)
    logits=model(x,times,valid,x,times,ids,valid)
    for t in range(4):
        step=model(x[t:t+1],times[t:t+1],valid[t:t+1],x[:t],times[:t],ids[:t],valid[:t])
        torch.testing.assert_close(logits[t:t+1],step,atol=3e-6,rtol=3e-6)
    for t in range(1,4):
        poisoned=x.clone();poisoned[t:]+=100
        bad_ids=ids.clone();bad_ids[t:]=1
        changed=model(x,times,valid,poisoned,times,bad_ids,valid)
        torch.testing.assert_close(logits[:t+1],changed[:t+1],atol=3e-6,rtol=3e-6)


def test_same_frame_conflicts_and_exhaustion(c):
    logits=torch.full((3,9),-20.);logits[:,2]=10;logits[:,-1]=5
    ids=assign_words(logits,{2},8)
    assert ids.unique().numel()==3 and (ids==2).sum()==1
    with pytest.raises(OverflowError): assign_words(logits,set(range(8)),8,threshold=1.)
    assert assign_words(torch.empty(0,9),set(),8).numel()==0


def test_grouping_child_inheritance_void_and_gradients(c):
    model=Objects(c)
    tokens=torch.randn(1,4,8,32,requires_grad=True)
    result=model(tokens)
    child=result['gaussian_membership'].reshape(1,4,8,16,5)
    torch.testing.assert_close(child,result['token_membership'][:,:,:,None].expand_as(child))
    torch.testing.assert_close(child.sum(-1),torch.ones_like(child[...,0]))
    result['token_membership'][...,0].sum().backward()
    assert tokens.grad.abs().sum()>0
    with torch.no_grad():
        model.classifier.weight.zero_();model.classifier.bias.fill_(-100);model.classifier.bias[-1]=100
    suppressed=model(tokens.detach())['token_membership']
    assert suppressed[...,:-1].max()<1e-10
    alpha=torch.tensor([[[[[.01]]]]]);mass=torch.tensor([[[[[.005]],[[.005]]]]])
    composed=add_void_background(mass,alpha)
    assert composed[0,0,0,0,0]==.005
    torch.testing.assert_close(composed.sum(2),torch.ones_like(composed[:,:,0]))


def test_global_id_channels_are_shared():
    membership=torch.tensor([[.7,.2,.1],[.1,.8,.1]])
    a=global_channels(membership,torch.tensor([2,0]),torch.tensor([5,-1]),8)
    b=global_channels(membership[:,[1,0,2]],torch.tensor([0,2]),torch.tensor([-1,5]),8)
    torch.testing.assert_close(a[:,5],torch.tensor([.7,.1]))
    assert a.shape==(2,11)
    torch.testing.assert_close(a,b)


def test_hungarian_and_ignore(c):
    sem=torch.full((4,4),2);inst=torch.full((4,4),12)
    masks=torch.zeros(5,4,4);masks[2]=.99;masks[-1]=.01
    classes=torch.full((4,21),-5.);classes[:,20]=5;classes[2,20]=-5;classes[2,2]=5
    row=frame_loss(classes,masks,sem,inst,c)
    assert row['rows'].tolist()==[2] and row['matched_ids'][2]==12
    assert row['thing_valid'].sum()==1
    ignored=frame_loss(classes,masks,sem*0+255,inst,c)
    assert ignored['classification']==0 and ignored['mask_bce']==0
    unlabeled=frame_loss(classes,masks,sem,inst*0,c)
    assert unlabeled['classification']==0 and unlabeled['mask_bce']==0


def test_reconstruction_frame_batch_independence(c):
    torch.manual_seed(11)
    rec=Reconstruction(c).eval();obj=Objects(c).eval()
    yy,xx=torch.meshgrid(torch.arange(8),torch.arange(8),indexing='ij')
    points=torch.stack((xx/8,yy/8,torch.ones_like(xx)),-1).float()[None,None].repeat(1,4,1,1,1)
    g=dict(points=points,confidence=torch.ones(1,4,8,8),rgb=torch.rand(1,4,3,8,8),
        features=[torch.randn(1,4,4,32) for _ in range(4)],grid=(2,2),
        intrinsics=torch.eye(3)[None,None].repeat(1,4,1,1),c2w=torch.eye(4)[None,None].repeat(1,4,1,1))
    full=rec(g);objects=obj(full['tokens'])
    for t in range(4):
        step={k:([x[:,t:t+1] for x in v] if k=='features' else v[:,t:t+1] if torch.is_tensor(v) else v) for k,v in g.items()}
        predicted=rec(step);object_step=obj(predicted['tokens'])
        for key in ('tokens','gaussians','anchors'): torch.testing.assert_close(full[key][:,t:t+1],predicted[key],atol=3e-6,rtol=3e-6)
        for key in ('object_tokens','class_logits','mask_logits'):
            torch.testing.assert_close(objects[key][:,t:t+1],object_step[key],atol=1e-5,rtol=1e-5)


def test_id_backward_optimizer_and_empty(c):
    model=Identity(c).train();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    x=torch.randn(4,4,c.object_dim,requires_grad=True)
    ids=torch.tensor([[12,25,0,0],[25,0,12,31],[0,31,0,12],[12,0,25,31]])
    result=model.training_clip(x,ids,ids>0)
    assert torch.isfinite(result['loss'])
    before=model.decoder.word_to_embed.weight.detach().clone()
    result['loss'].backward();optimizer.step()
    assert x.grad.abs().sum()>0
    assert not torch.equal(before,model.decoder.word_to_embed.weight)
    empty=model.training_clip(x.detach(),ids*0,ids<0)
    assert empty['loss']==0
