"""All-parameter optimization and a resumable fixed-horizon epoch schedule."""


def build_optimizer(model,config):
    import torch
    groups={}
    names={}
    for name,parameter in model.named_parameters():
        if not parameter.requires_grad:raise ValueError('Unexpected frozen parameter: '+name)
        backbone=name.startswith('backbone.')
        no_decay=config['exclude_norm_bias_decay'] and (parameter.ndim<=1 or name.endswith('.bias'))
        tag=('backbone' if backbone else 'decoder')+('_no_decay' if no_decay else '_decay')
        if tag not in groups:
            lr=config['lr']*(config['backbone_lr_ratio'] if backbone else 1.)
            groups[tag]={'params':[],'lr':lr,'initial_lr':lr,'weight_decay':0. if no_decay else config['weight_decay'],'group_name':tag}
            names[tag]=[]
        groups[tag]['params'].append(parameter);names[tag].append(name)
    ids=[id(p) for group in groups.values() for p in group['params']]
    if len(ids)!=len(set(ids)) or len(ids)!=len(list(model.parameters())):raise ValueError('Optimizer omitted or duplicated parameters')
    optimizer=torch.optim.AdamW(list(groups.values()))
    audit={tag:{'lr':g['lr'],'weight_decay':g['weight_decay'],'tensors':len(g['params']),
        'parameters':sum(p.numel() for p in g['params']),'names':names[tag]} for tag,g in groups.items()}
    return optimizer,audit


class EpochSchedule:
    def __init__(self,optimizer,config,horizon):
        self.optimizer=optimizer;self.kind=config['scheduler'];self.horizon=horizon
        self.warmup=config['lr_warmup_epochs'];self.power=config['poly_power']
        self.minimum=config['min_lr']/config['lr']
        self.base_lrs=[g.get('initial_lr',g['lr']) for g in optimizer.param_groups]
        self.last_epoch=-1
    def set_epoch(self,epoch):
        if self.warmup and epoch<self.warmup:factor=(epoch+1)/self.warmup
        else:
            progress=min(1.,max(0.,(epoch-self.warmup)/max(1,self.horizon-self.warmup-1)))
            decay=(1-progress)**self.power
            factor=self.minimum+(1-self.minimum)*decay
        for group,base in zip(self.optimizer.param_groups,self.base_lrs):group['lr']=base*factor
        self.last_epoch=epoch


def random_crop_batch(images,labels,probability):
    import torch
    import torch.nn.functional as F
    if probability<=0 or float(torch.rand(()))>=probability:return images,labels
    h,w=images.shape[-2:]
    fraction=.5+.5*float(torch.rand(()))
    ch,cw=max(1,round(h*fraction)),max(1,round(w*fraction))
    top=int(torch.randint(h-ch+1,()))
    left=int(torch.randint(w-cw+1,()))
    image=F.interpolate(images[...,top:top+ch,left:left+cw],size=(h,w),mode='bilinear',align_corners=False)
    label=F.interpolate(labels[...,top:top+ch,left:left+cw],size=(h,w),mode='nearest')
    return image,label
