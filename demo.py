"""Run offline inference with a saved OCTMNIST checkpoint."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from oct import CLASSES, ROOT, load_ckpt, preprocess

def predict(image_path, model_path, device='cpu'):
    torch.set_num_threads(min(torch.get_num_threads(),4))
    net,ckpt=load_ckpt(model_path,torch.device(device))
    c=ckpt['config']
    with Image.open(image_path) as image:
        img=image.convert('L')
        # OCTMNIST files already have the dataset's square crop.
        # For a supplied rectangle, crop centrally before resizing.
        w,h=img.size; side=min(w,h); left=(w-side)//2; top=(h-side)//2
        img=img.crop((left,top,left+side,top+side))
        if img.size!=(c['size'],c['size']):
            img=img.resize((c['size'],c['size']),Image.Resampling.BILINEAR)
        xx=torch.from_numpy(np.array(img,copy=True)).unsqueeze(0)
    with torch.inference_mode():
        p=net(preprocess(xx,c['family'],c['stats'],torch.device(device))).softmax(1)[0].cpu().tolist()
    return {'label':CLASSES[max(range(4),key=lambda i:p[i])],'scores':dict(zip(CLASSES,p)),
            'model':c['family'],'input_size':c['size'],'clinical_use':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path,nargs='?',default=ROOT/'results'/'oct_test_0000.png')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    a=p.parse_args()
    if a.checkpoint is None:
        winner=json.loads((ROOT/'results'/'summary.json').read_text())['demo_model']
        a.checkpoint=ROOT/'runs'/winner/'best.pt'
    print(json.dumps(predict(a.image,a.checkpoint,a.device),indent=2))
