import argparse, json
from pathlib import Path
import torch
from PIL import Image
from train import PixelDDPM,tokens,tensor,schedule
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--prompt',required=True); p.add_argument('--source'); p.add_argument('--mask'); p.add_argument('--out',default='result.png'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); torch.manual_seed(a.seed); torch.set_num_threads(4); dev='cuda' if torch.cuda.is_available() else 'cpu'; ck=None
if a.checkpoint.endswith('.safetensors'):
 from safetensors.torch import load_file
 cfg=json.loads(Path(a.checkpoint).with_name('config.json').read_text()); ck={'model':load_file(a.checkpoint,device=dev),'size':cfg['resolution'],'steps':cfg['diffusion_steps']}
else: ck=torch.load(a.checkpoint,map_location=dev,weights_only=True)
n=ck['size']; model=PixelDDPM().to(dev); model.load_state_dict(ck['model']); model.eval(); src=tensor(Image.open(a.source),n) if a.source else torch.zeros(3,n,n); mask=tensor(Image.open(a.mask),n,True) if a.mask else torch.ones(1,n,n); src=src[None].to(dev); mask=mask[None].to(dev); ids=tokens(a.prompt)[None].to(dev); beta,ac=schedule(dev,ck['steps']); x=torch.randn_like(src)
with torch.no_grad():
 for i in reversed(range(len(beta))):
  eps=model(x,src,mask,ids,torch.tensor([i],device=dev)); mean=(x-beta[i]/(1-ac[i]).sqrt()*eps)/(1-beta[i]).sqrt(); var=beta[i]*(1-ac[i-1])/(1-ac[i]) if i else 0; x=mean+(var.sqrt()*torch.randn_like(x) if i else 0)
 if a.mask and a.source: x=x*mask+src*(1-mask)
 im=((x[0].clamp(-1,1)+1)*127.5).byte().permute(1,2,0).cpu().numpy(); Image.fromarray(im).save(a.out)
