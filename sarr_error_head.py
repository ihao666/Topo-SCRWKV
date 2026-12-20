"""Two-channel sparse local refinement for Topo-SCRWKV."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE, TILE, TILES, CONTEXT, SEED = 512, 8, 32, 3, 42


def image_input(rgb, device):
    image = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    pixels = np.ascontiguousarray(image.transpose(2, 0, 1))
    return ((torch.from_numpy(pixels).float() / 255 - .5) / .5)[None].to(device)


class ErrorHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.head = nn.Sequential(
            nn.Conv2d(29, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 2, 1),
        )
        self.register_buffer('offset', torch.arange(-CONTEXT, TILE + CONTEXT))

    @torch.no_grad()
    def encode(self, rgb):
        device = self.offset.device
        features = self.model.backbone(image_input(rgb, device))
        coarse = self.model.CSHF(features)[0, 0]
        p = coarse.sigmoid()[None, None]
        uncertainty = 4 * p * (1 - p)
        scores = .60 * F.max_pool2d(uncertainty, TILE) + .40 * F.avg_pool2d(uncertainty, TILE)
        selected = scores.flatten().topk(TILES).indices
        y = ((selected // (SIZE // TILE))[:, None, None] * TILE
             + self.offset[None, :, None]).clamp(0, SIZE - 1)
        x = ((selected % (SIZE // TILE))[:, None, None] * TILE
             + self.offset[None, None, :]).clamp(0, SIZE - 1)

        # Sample four subpixel positions from the original image over each coarse pixel.
        high = cv2.resize(rgb, (2 * SIZE, 2 * SIZE), interpolation=cv2.INTER_LINEAR)
        high = torch.from_numpy(high).to(device)
        high = high.reshape(SIZE, 2, SIZE, 2, 3).permute(1, 3, 4, 0, 2)
        high = high.reshape(12, SIZE, SIZE)[:, y, x].float() / 127.5 - 1
        context = torch.cat((high, features[-1][0, :, y, x], coarse[y, x][None].clamp(-8, 8) / 4))
        interior = slice(CONTEXT, CONTEXT + TILE)
        pixels = (y * SIZE + x)[:, interior, interior].flatten()
        patches = context.permute(1, 0, 2, 3).contiguous()
        return coarse, patches, pixels

    def scores(self, patches, positive):
        interior = slice(CONTEXT, CONTEXT + TILE)
        logits = self.head(patches)[:, :, interior, interior]
        add, remove = logits[:, 0].flatten(), logits[:, 1].flatten()
        return torch.where(positive, remove, add)


def training_cache(net, data, rows, load_pair):
    from geometry import binary_skeleton

    samples = []
    for index, row in enumerate(rows, 1):
        rgb, target = load_pair(data, row, 'train')
        coarse, patch, pixels = net.encode(rgb)
        coordinates = pixels.cpu().numpy()
        center = binary_skeleton(target).ravel()[coordinates].astype(bool)
        foreground = (coarse.flatten()[pixels] > 0).cpu()
        label = torch.from_numpy(target.ravel()[coordinates].astype(bool))
        samples.append((patch.to(dtype=torch.float16, device='cpu'), foreground, label,
                        torch.from_numpy(center)))
        if index % 200 == 0 or index == len(rows):
            print(f'CACHE TRAIN: {index}/{len(rows)}', flush=True)
    return samples


def train(net, samples, optimizer, epoch):
    net.head.train()
    order = np.random.default_rng(SEED + epoch).permutation(len(samples))
    total = 0.
    for indices in np.array_split(order, (len(order) + 7) // 8):
        patches, foreground, label, skeleton = (
            torch.cat(group).to(net.offset.device) for group in zip(*(samples[i] for i in indices)))
        scores = net.scores(patches.float(), foreground)
        wrong = foreground != label
        # Train both correction directions and prioritize centerline evidence.
        weight = 1. + wrong.float() + 2. * skeleton.float()
        loss = F.binary_cross_entropy_with_logits(scores, wrong.float(), weight=weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss)
    return total / ((len(order) + 7) // 8)


def correct(raw, pixels, scores, setting, strength):
    if setting == (None, None):
        return raw
    result = raw.copy()
    positive = raw.ravel()[pixels] > 0
    add, remove = setting
    if add is not None:
        result.ravel()[pixels[~positive & (scores > add)]] = strength
    if remove is not None:
        result.ravel()[pixels[positive & (scores > remove)]] = -strength
    return result


@torch.inference_mode()
def refine(net, rgb, recipe):
    """Return corrected coarse-grid logits with the recorded candidate budget."""
    net.eval()
    coarse, patches, pixels = net.encode(rgb)
    confidence = net.scores(patches, coarse.flatten()[pixels] > 0).sigmoid()
    count = int(recipe['max_tiles']) * TILE * TILE
    return correct(coarse.cpu().numpy(), pixels[:count].cpu().numpy(),
                   confidence[:count].cpu().numpy(),
                   (recipe['add_threshold'], recipe['remove_threshold']),
                   recipe['strength'])
