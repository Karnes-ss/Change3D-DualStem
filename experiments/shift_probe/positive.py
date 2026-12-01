"""Check real changed pairs with the ground-truth map fixed in the reference grid."""
from pathlib import Path
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
import csv,json,sys,random
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

def main():
    folder=Path(sys.argv[1])
    config=json.loads((folder/'protocol.json').read_text(encoding='utf8'))
    sys.path.insert(0,config['repo'])
    from model.trainer import Trainer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model=Trainer(SimpleNamespace(dataset="LEVIR-CD",num_perception_frame=1,num_class=1,in_height=256,in_width=256,device="cpu",pretrained=config['pretrained'])).cpu().eval()
    model.load_state_dict(torch.load(config['checkpoint'],map_location='cpu'),strict=True)
    data=Path(config['dataset'])/'val'
    names=config['sanity']
    dirs=[(1,0),(-1,0),(0,1),(0,-1)]*(len(names)//4+1)
    dirs=dirs[:len(names)]
    random.Random(2107).shuffle(dirs)
    def image(folder,name):
        return torch.from_numpy(np.array(Image.open(data/folder/name).convert('RGB'))).permute(2,0,1)[None].float().div(255.).sub(.5).div(.5)
    with torch.inference_mode(), (folder/'positive.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['tile','dx_unit','dy_unit','shift','tn','fp','fn','tp'])
        for name,(dx,dy) in zip(names,dirs):
            a=image('t1',name); b=F.pad(image('t2',name),(4,4,4,4),mode='reflect')
            gt=(np.array(Image.open(data/'label'/name).convert('L'))>0)[16:-16,16:-16]
            for k in (0,1,2,4):
                yy=4-dy*k; xx=4-dx*k
                pred=(model.update_bcd(a,b[:,:,yy:yy+256,xx:xx+256])[0,0,16:-16,16:-16].numpy()>.5)
                w.writerow([name,dx,dy,k,*np.bincount((gt*2+pred).ravel(),minlength=4)])
                if k in (0,4):
                    (folder/'positive_masks').mkdir(exist_ok=True)
                    np.savez_compressed(folder/'positive_masks'/f'{name}.{k}.npz', mask=np.packbits(pred))
            f.flush()
if __name__=='__main__': main()
