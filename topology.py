"""Final differentiable TAS. Sparse structural responses are local surrogates."""
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F


def soft_erode(x):
    vertical = -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def soft_open(x):
    return F.max_pool2d(soft_erode(x), 3, stride=1, padding=1)


def soft_skeleton(x, iterations=20):
    """clDice-style morphological skeleton, piecewise differentiable; no threshold."""
    if iterations < 1:
        raise ValueError('Skeleton iterations must be positive')
    skeleton = F.relu(x - soft_open(x))
    for _ in range(iterations):
        x = soft_erode(x)
        residual = F.relu(x - soft_open(x))
        skeleton = skeleton + F.relu(residual - skeleton * residual)
    return skeleton


def ring_neighbors(x):
    padded = F.pad(x, (1, 1, 1, 1))
    height, width = x.shape[-2:]
    # Clockwise: N, NE, E, SE, S, SW, W, NW.
    return [padded[..., y:y + height, z:z + width] for y, z in
            ((0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0))]


def crossing_number(skeleton):
    ring = ring_neighbors(skeleton)
    return 0.5 * sum((ring[k] - ring[(k + 1) % 8]).abs() for k in range(8))


def critical_responses(skeleton, endpoint_sigma=0.35, junction_temperature=0.2, relative=False):
    """A.e. differentiable extension of CN=1 / CN>=3; used on BOTH soft maps."""
    number = crossing_number(skeleton)
    if relative:
        # CN is a geometric count for binary maps. Soft skeleton amplitude must
        # not by itself turn every low-confidence line pixel into an endpoint.
        local_amplitude = F.max_pool2d(skeleton, 3, stride=1, padding=1)
        number = number / local_amplitude.clamp_min(1e-6)
    endpoint = skeleton * torch.exp(-0.5 * ((number - 1) / endpoint_sigma).square())
    junction = skeleton * torch.sigmoid((number - 2.5) / junction_temperature)
    return endpoint, junction


def connectivity(skeleton):
    # Valid-neighbor normalization also handles border pixels.
    neighbor_sum = sum(ring_neighbors(skeleton))
    count = sum(ring_neighbors(torch.ones_like(skeleton)))
    return skeleton * neighbor_sum / count.clamp_min(1)


def interior_mask(x, border=2):
    valid = torch.ones_like(x)
    if min(x.shape[-2:]) > 2 * border:
        valid[..., :border, :] = valid[..., -border:, :] = 0
        valid[..., :, :border] = valid[..., :, -border:] = 0
    return valid


def per_image_mean(x, valid=None):
    if valid is None:
        return x.flatten(1).mean(1)
    return (x * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)


def sparse_response_error(prediction, target, valid=None):
    """Normalize by response mass, not canvas area; retain FP and FN penalties.

    A detached denominator prevents lowering the ratio by inflating predictions.
    The +1 limits gradients for nearly empty maps. No hard predicted threshold.
    """
    if valid is not None:
        prediction, target = prediction * valid, target * valid
    error = (prediction - target).abs().flatten(1).sum(1)
    mass = prediction.detach().flatten(1).sum(1) + target.flatten(1).sum(1)
    return (error / (mass + 1)).mean()


class TopologyLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.iterations = getattr(args, 'soft_skel_iters', 20)
        self.weights = {
            'skeleton': getattr(args, 'tas_skeleton_weight', 1.0),
            'connectivity': getattr(args, 'tas_connectivity_weight', 1.0),
            'junction': getattr(args, 'tas_junction_weight', 0.1),
            'endpoint': getattr(args, 'tas_endpoint_weight', 0.1),
        }

    def forward(self, logits, target):
        probability = logits.float().sigmoid()
        with torch.no_grad():
            target_skeleton = soft_skeleton(target.float(), self.iterations)
        predicted_skeleton = soft_skeleton(probability, self.iterations)
        eps = 1e-6
        intersection = (predicted_skeleton * target_skeleton).flatten(1).sum(1)
        sizes = predicted_skeleton.flatten(1).sum(1) + target_skeleton.flatten(1).sum(1)
        dice = 1 - (2 * intersection + eps) / (sizes + eps)
        # Empty labels remain supervised: skeleton Dice alone would saturate.
        nonempty = target_skeleton.flatten(1).sum(1) > 0
        dice = torch.where(nonempty, dice, per_image_mean(predicted_skeleton))
        pe, pj = critical_responses(predicted_skeleton, relative=True)
        te, tj = critical_responses(target_skeleton, relative=True)
        valid = interior_mask(target)
        terms = {
            'skeleton': dice.mean(),
            'connectivity': sparse_response_error(connectivity(predicted_skeleton),
                                                  connectivity(target_skeleton)),
            'endpoint': sparse_response_error(pe, te, valid),
            'junction': sparse_response_error(pj, tj, valid),
        }
        return sum(self.weights[key] * value for key, value in terms.items()), terms


class ExtendedSegmentationLoss(nn.Module):
    def __init__(self, base_loss, args):
        super().__init__()
        self.base_loss = base_loss
        self.tas = TopologyLoss(args) if getattr(args, 'tas', False) else None
        self.tas_weight = getattr(args, 'tas_weight', 0.1)
        self.warmup = getattr(args, 'topo_warmup_epochs', 5)
        self.start_epoch = getattr(args, 'topo_start_epoch', 0)
        self.ramp = 1.0
        self.last_terms = {}

    def set_epoch(self, epoch):
        elapsed = epoch - self.start_epoch + 1
        self.ramp = max(0.0, min(1.0, elapsed / self.warmup)) if self.warmup else float(elapsed > 0)

    def forward(self, logits, target):
        loss = self.base_loss(logits, target)
        self.last_terms = {'semantic': float(loss.detach())}
        scale = self.ramp if self.training else 1.0
        if self.tas is not None:
            with torch.no_grad() if scale == 0 else nullcontext():
                topology, terms = self.tas(logits, target)
            loss = loss + scale * self.tas_weight * topology
            self.last_terms.update({f'tas_{key}': float(value.detach()) for key, value in terms.items()})
            self.last_terms['tas_weighted'] = float((scale * self.tas_weight * topology).detach())
            self.last_terms['tas_ramp'] = scale
        self.last_terms['total'] = float(loss.detach())
        return loss
