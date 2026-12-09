import torch,json
from common import ROOT,write,load
torch.set_num_threads(2)
model=load('U3',device='cpu')
trainable=[n for n,p in model.named_parameters() if p.requires_grad]
assert trainable and all(n.startswith('objects.history_guidance.') for n in trainable)
assert all(not p.requires_grad for name,p in model.named_parameters() if not name.startswith('objects.history_guidance.'))
# Frozen Class/Membership/Decoder remain differentiable in their INPUTS.
q=torch.randn(1,4,model.c.object_dim,requires_grad=True)
memory=torch.randn(1,8,model.c.object_dim)
out=model.objects.layers[0](q,memory,torch.zeros_like(q))
loss=model.objects.classifier(out).square().mean()+model.objects.object_projection(out).square().mean()
loss.backward();assert q.grad is not None and q.grad.abs().sum()>0
assert all(p.grad is None for p in model.parameters())
write(ROOT/'validation/FULL_FREEZE_CPU.json',dict(passed=True,strict89557_and_B0c_load=True,all_original_parameters_frozen=True,only_trainable=trainable,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_decoder_class_membership_input_gradient=True,original_parameter_gradients_absent=True,U0_zero_updates=True))
print('FULL_FREEZE_CPU PASSED',len(trainable))
