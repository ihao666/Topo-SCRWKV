"""Single-image inference using the verified FP32 deployment format."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def load_final(dataset,weights,device='cuda'):
    if not str(device).startswith('cuda'):
        raise ValueError('The frozen published WKV implementation requires CUDA; CPU inference is unsupported')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for the frozen published WKV implementation')
    from training import build_final
    from sarr_error_head import ErrorHead
    cfg=json.loads((ROOT/'dataset_settings.json').read_text(encoding='utf-8'))[dataset]
    payload=torch.load(weights,map_location='cpu',weights_only=True)
    if set(payload)!= {'scrwkv','sarr'}:
        raise ValueError('Use deployment_fp32.pth containing scrwkv and sarr state dictionaries')
    model,_=build_final(cfg['parameters'],device=device)
    model.load_state_dict(payload['scrwkv'],strict=True)
    recipe=cfg['inference_recipe']
    net=ErrorHead(model)
    net.head.load_state_dict(payload['sarr'],strict=True)
    return net.to(device).eval(),recipe


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('TUT','CrackMap','Crack500','DeepCrack'),required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.output.exists(): parser.error('Choose a new output directory')
    import cv2
    import numpy as np
    from sarr_error_head import refine
    bgr=cv2.imread(str(args.image))
    if bgr is None: raise ValueError('Unreadable input image')
    net,recipe=load_final(args.dataset,args.weights,args.device)
    logits=refine(net,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),recipe)
    if not np.isfinite(logits).all(): raise FloatingPointError('Nonfinite model output')
    maximum=float(logits.max())
    from metrics import score_png
    png=score_png(logits)
    args.output.mkdir(parents=True)
    np.save(args.output/'corrected_logits.npy',logits)
    cv2.imwrite(str(args.output/'public_score_input.png'),png)
    cv2.imwrite(str(args.output/'public_binary_mask.png'),(png>0).astype(np.uint8)*255)
    cv2.imwrite(str(args.output/'logit_sign_mask.png'),(logits>0).astype(np.uint8)*255)
    report={'dataset':args.dataset,'image':str(args.image),'recipe':recipe,
            'negative_max_alert':maximum<0,'zero_max_alert':maximum==0,
            'output_grid':list(logits.shape),'weights_sha256':hashlib.sha256(args.weights.read_bytes()).hexdigest(),
            'note':'The PNG mask and logit-sign mask have different quantization conventions. No metric or threshold selection occurs here.'}
    (args.output/'inference.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__': main()
