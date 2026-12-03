"""Run: torchrun --standalone --nproc_per_node=2 tests/ddp_physics_check.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from physics_losses import global_mean

dist.init_process_group('gloo')
rank = dist.get_rank()
net = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad(): net.weight.fill_(2.)
ddp = DistributedDataParallel(net)
# Rank 0: one item; rank 1: three items. Global objective mean((2*x)^2).
x = torch.tensor([[1.]]) if rank == 0 else torch.tensor([[2.], [3.], [4.]])
y = ddp(x)
loss = global_mean((y.square().sum(), torch.tensor(float(len(x)))))
loss.backward()
torch.testing.assert_close(net.weight.grad, torch.tensor([[30.]]))
if rank == 0: print('PASS: unequal-count DDP gradient equals single-global-batch gradient 30.0')
dist.destroy_process_group()
