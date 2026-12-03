"""Selective validation preprocessing for the fast training entry point."""
import torch
from evaluate import Metrics
from micro_doppler import prepare_micro_inputs
from tensor_utils import tree_to


@torch.no_grad()
def evaluate_loader_fast(model,loader,device,max_batches=None):
    model.eval();metrics=Metrics(device)
    for i,batch in enumerate(loader):
        batch=tree_to(batch,device,non_blocking=True)
        if model.__class__.__name__ in ('CNNLSTMMicroDoppler','TraditionalBaseline'):
            batch['inputs']=prepare_micro_inputs(batch['inputs'])
        prediction=model(batch['inputs']);metrics.update(prediction,batch['targets'],batch['inputs'])
        if max_batches is not None and i+1>=max_batches:break
    return metrics
