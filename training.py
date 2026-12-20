"""Final model construction and single-domain full-network training helpers."""
from pathlib import Path
from types import SimpleNamespace
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / '_backbone'))
from optim import random_crop_batch


def build_final(parameters, device='cuda'):
    if parameters.get('wkv_backend', 'published') != 'published':
        raise ValueError('This final delivery supports the frozen published WKV backend only')
    if not (HOME / '_backbone/models/decoder.py').is_file():
        raise RuntimeError('Run prepare_backbone.py first')
    from models import build_model
    values = dict(parameters)
    values.update(device=device, BCELoss_ratio=parameters['bce_weight'],
                  DiceLoss_ratio=1 - parameters['bce_weight'],
                  tas=parameters['tas_weight'] > 0)
    return build_model(SimpleNamespace(**values))


def train_epoch(model,criterion,loader,optimizer,config,epoch):
    import torch
    from tqdm import tqdm
    model.train();criterion.train()
    if hasattr(criterion,'set_epoch'):criterion.set_epoch(epoch)
    accumulation=config['parameters']['accumulation_steps']
    total=0.;seen=0;terms={}
    optimizer.zero_grad(set_to_none=True)
    batches=len(loader)
    for index,batch in enumerate(tqdm(loader,desc='Train epoch '+str(epoch+1))):
        images=batch['image'].to('cuda');labels=batch['label'].to('cuda').float()
        images,labels=random_crop_batch(images,labels,config['parameters']['crop_aug_prob'])
        logits=model(images);loss=criterion(logits,labels)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite training loss')
        group_start=(index//accumulation)*accumulation
        divisor=min(accumulation,batches-group_start)
        (loss/divisor).backward()
        if (index+1)%accumulation==0 or index+1==batches:
            if config['parameters']['clip_grad_norm'] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(),config['parameters']['clip_grad_norm'],error_if_nonfinite=True)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
        count=len(images);seen+=count;total+=float(loss.detach())*count
        for key,value in getattr(criterion,'last_terms',{}).items():terms[key]=terms.get(key,0.)+float(value)*count
    return {'loss':total/seen,'images':seen,'components':{k:v/seen for k,v in terms.items()},
            'tas_ramp':float(getattr(criterion,'ramp',0.))}
