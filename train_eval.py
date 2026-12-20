"""Train TAS, fit the frozen-backbone SARR head, or evaluate a deployment."""
import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from geometry import binary_skeleton
from metrics import AuthorScriptMetrics, score_png
from optim import build_optimizer, EpochSchedule
from run_inference import load_final
from sarr_error_head import ErrorHead, image_input, refine, train, training_cache
from training import build_final, train_epoch

SETTINGS = json.loads(Path(__file__).with_name("dataset_settings.json").read_text(encoding="utf8"))


def pairs(root, split):
    rows = []
    for path in sorted((root / f"{split}_img").glob("*")):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            mask = root / f"{split}_lab" / (path.stem + ".png")
            if not mask.is_file():
                raise FileNotFoundError(mask)
            rows.append((path, mask))
    if not rows:
        raise ValueError(f"No image pairs found for {split} in {root}")
    return rows


def load_pair(root, row, split):
    image = cv2.imread(str(row[0]))
    label = cv2.imread(str(row[1]), cv2.IMREAD_UNCHANGED)
    if image is None or label is None:
        raise ValueError(f"Unreadable data in {row}")
    if label.ndim == 3:
        label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
    target = cv2.resize(label, (512, 512), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (target > 127).astype(np.uint8)


class TrainPairs(Dataset):
    def __init__(self, root):
        self.root = root
        self.rows = pairs(root, "train")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, mask = load_pair(self.root, self.rows[index], "train")
        return {"image": image_input(image, "cpu")[0], "label": torch.from_numpy(mask)[None]}


def train_tas(args, cfg):
    params = cfg["parameters"]
    model, loss = build_final(params)
    model.cuda()
    loader = DataLoader(TrainPairs(args.data), batch_size=params["batch_size"], shuffle=True)
    if params["scheduler"] == "mmengine_PolyLR":
        from mmengine.optim import PolyLR
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                                      weight_decay=params["weight_decay"])
        schedule = PolyLR(optimizer, eta_min=params["min_lr"], begin=0, end=cfg["max_epochs"])
    else:
        optimizer, _ = build_optimizer(model, params)
        schedule = EpochSchedule(optimizer, params, cfg["max_epochs"])
    for epoch in range(cfg["backbone_epoch"]):
        if isinstance(schedule, EpochSchedule):
            schedule.set_epoch(epoch)
        stats = train_epoch(model, loss, loader, optimizer, cfg, epoch)
        if not isinstance(schedule, EpochSchedule):
            schedule.step()
        print(epoch + 1, stats, flush=True)
    torch.save(model.state_dict(), args.output / "tas.pth")


def train_sarr(args, cfg):
    model, _ = build_final(cfg["parameters"])
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    net = ErrorHead(model).cuda().eval()
    samples = training_cache(net, args.data, pairs(args.data, "train"), load_pair)
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, 5):
        print(epoch, train(net, samples, optimizer, epoch), flush=True)
        if epoch in (2, 4):
            torch.save({"scrwkv": model.state_dict(), "sarr": net.head.state_dict()},
                       args.output / f"deployment_epoch{epoch}.pth")


@torch.inference_mode()
def evaluate(args, cfg):
    net, recipe = load_final(args.dataset, args.weights)
    metrics = AuthorScriptMetrics()
    counts = np.zeros(4, dtype=np.int64)
    for row in pairs(args.data, args.split):
        image, target = load_pair(args.data, row, args.split)
        logits = refine(net, image, recipe)
        metrics.update(logits, target)
        mask = score_png(logits) > 0
        ps = binary_skeleton(mask).astype(bool)
        gs = binary_skeleton(target).astype(bool)
        counts += [ps.sum(), (ps & target.astype(bool)).sum(), gs.sum(), (gs & mask).sum()]
    p = counts[1] / max(1, counts[0])
    r = counts[3] / max(1, counts[2])
    result = metrics.compute()
    result.update(clDice=2 * p * r / (p + r) if p + r else 0.0,
                  dataset=args.dataset, split=args.split, recipe=recipe)
    report = json.dumps(result, indent=2)
    (args.output / "metrics.json").write_text(report, encoding="utf8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tas", "sarr", "evaluate"])
    parser.add_argument("--dataset", choices=SETTINGS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    if args.stage != "tas" and (not args.weights or not args.weights.is_file()):
        parser.error("Provide a valid --weights file for this stage.")
    if not torch.cuda.is_available():
        parser.error("The SCRWKV backbone requires a CUDA GPU.")
    cfg = SETTINGS[args.dataset]
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True, exist_ok=False)
    {"tas": train_tas, "sarr": train_sarr, "evaluate": evaluate}[args.stage](args, cfg)


if __name__ == "__main__":
    main()
