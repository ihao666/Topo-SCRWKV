"""Streaming replica of public main.py PNG + eval/evaluate.py metrics.

Diagnostic only: this is not evidence that the paper table used this script.
Never use these final-test thresholds to select a model or inference settings.
"""
import numpy as np

def divide(numerator, denominator, empty=0.0):
    return np.divide(numerator, denominator,
                     out=np.full_like(np.asarray(numerator), empty, dtype=float),
                     where=np.asarray(denominator) != 0)


def score_png(logits):
    maximum = logits.max()
    if maximum == 0:
        return np.zeros_like(logits, dtype=np.uint8)
    return np.clip(np.rint(255 * (logits / maximum)), 0, 255).astype(np.uint8)


class AuthorScriptMetrics:
    def __init__(self):
        self.thresholds = np.arange(0.0, 1.0, 0.01)
        self.counts = np.zeros((100, 4), dtype=np.int64)
        self.f1_sum = np.zeros(100)
        self.miou_sum = np.zeros(100)
        self.ois_sum = 0.0
        self.images = 0
        self.zero_max_images = 0
        self.negative_max_images = 0

    def update(self, logits, label):
        logits, label = np.asarray(logits), np.asarray(label)
        if logits.shape != label.shape or not np.isfinite(logits).all() or not np.isin(label, [0, 1]).all():
            raise ValueError('Invalid logits or labels')
        maximum = logits.max()
        self.zero_max_images += int(maximum == 0)
        self.negative_max_images += int(maximum < 0)
        png = score_png(logits)
        positive = label.astype(bool).ravel()
        pixels = png.ravel()
        ph = np.bincount(pixels[positive], minlength=256)
        nh = np.bincount(pixels[~positive], minlength=256)
        pc = np.r_[np.cumsum(ph[::-1])[::-1], 0]
        nc = np.r_[np.cumsum(nh[::-1])[::-1], 0]
        indices = np.searchsorted(np.arange(256) / 255, self.thresholds, side='right')
        tp, fp = pc[indices], nc[indices]
        fn, tn = positive.sum() - tp, (~positive).sum() - fp
        f1 = divide(2 * tp, 2 * tp + fp + fn)
        miou = (divide(tp, tp + fp + fn) + divide(tn, tn + fp + fn)) / 2
        # The public script assigns zero to both-class mIoU if foreground union is empty.
        miou[tp + fp + fn == 0] = 0
        self.counts += np.stack((tp, fp, fn, tn), axis=1)
        self.f1_sum += f1
        self.miou_sum += miou
        self.ois_sum += float(f1.max())
        self.images += 1

    def compute(self):
        if not self.images:
            raise ValueError('Empty evaluation')
        tp, fp, fn, _ = self.counts[0]
        ods, miou = self.f1_sum / self.images, self.miou_sum / self.images
        return {'images': self.images, 'Precision': float(divide(tp, tp + fp, empty=1)),
                'Recall': float(divide(tp, tp + fn)), 'F1': float(divide(2 * tp, 2 * tp + fp + fn)),
                'ODS': float(ods.max()), 'ODS_threshold': float(self.thresholds[ods.argmax()]),
                'OIS': self.ois_sum / self.images, 'mIoU': float(miou.max()),
                'mIoU_threshold': float(self.thresholds[miou.argmax()]),
                'protocol': 'Public-script replica: max-normalized raw logits -> uint8 PNG; '
                            'P/R/F1 at PNG threshold 0; ODS=max mean-image F1; '
                            'OIS=mean image-best F1; mIoU=max mean-image mIoU. Not author-confirmed paper protocol.',
                'zero_max_images': self.zero_max_images,
                'negative_max_images': self.negative_max_images}
