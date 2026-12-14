#!/usr/bin/env python3
"""Small instruction-conditioned pixel-space DDPM, trained on source/target pairs."""
import argparse, io, json, re, hashlib, zipfile, random, math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
VOCAB=2048

def tokens(s):
 ids=[int(hashlib.blake2b(w.encode(),digest_size=4).hexdigest(),16)%(VOCAB-1)+1 for w in re.findall(r'[a-z0-9]+',s.lower())[:48]]; return torch.tensor((ids+[0]*48)[:48])
def tensor(im,size,mask=False):
 im=im.convert('L' if mask else 'RGB').resize((size,size),Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR); a=np.array(im,dtype=np.float32)/255; return torch.from_numpy(a[None] if mask else a.transpose(2,0,1))* (1 if mask else 2) - (0 if mask else 1)
class Pairs(Dataset):
 def __init__(self,root,split,size):
  self.size=size; self.rows=[]; self.root=Path(root); self.handles={}
  shards=sorted(self.root.rglob('shard-*.zip'))
  for p in shards:
   with zipfile.ZipFile(p) as z:
    for ln in z.read('manifest.jsonl').splitlines():
     r=json.loads(ln)
     if r['split']==split:
      for i in r['instructions']: self.rows.append((p,r,i))
  if not shards:
   for p in self.root.rglob('manifest.jsonl'):
    for ln in p.read_text().splitlines():
     r=json.loads(ln)
     if r['split']==split:
      for i in r['instructions']: self.rows.append((None,r|{'root':str(p.parent)},i))
  if not self.rows: raise ValueError(f'No {split} pairs in {root}; retain shard ZIPs or extract each into its own directory.')
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  p,r,ins=self.rows[i]
  def load(k,mask=False):
   fn=r['paths'][k]
   if p is None: im=Image.open(Path(r['root'])/fn)
   else:
    if p not in self.handles: self.handles[p]=zipfile.ZipFile(p)
    im=Image.open(io.BytesIO(self.handles[p].read(fn)))
   with im: return tensor(im,self.size,mask)
  src=load(ins['source']) if ins['source'] else torch.zeros(3,self.size,self.size); mask=load(ins['mask'],True) if 'mask' in ins else torch.ones(1,self.size,self.size)
  return src,load(ins['target']),mask,tokens(ins['text']+' '+r['caption'])
class Block(nn.Module):
 def __init__(self,a,b,cond=96):
  super().__init__(); self.seq=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b)); self.proj=nn.Linear(cond,b); self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
 def forward(self,x,c): return torch.nn.functional.silu(self.seq(x)+self.proj(c)[:,:,None,None]+self.skip(x))
class PixelDDPM(nn.Module):
 def __init__(self):
  super().__init__(); self.emb=nn.Embedding(VOCAB,96,padding_idx=0); self.time=nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,96)); self.a=Block(7,32); self.b=Block(32,64); self.mid=Block(64,64); self.up=Block(96,32); self.out=nn.Conv2d(32,3,3,padding=1)
 def forward(self,x,src,mask,ids,t):
  f=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/31); z=t[:,None].float()*f; c=self.time(torch.cat([z.sin(),z.cos()],-1))+self.emb(ids).sum(1)/(ids.ne(0).sum(1,keepdim=True).clamp(min=1)); a=self.a(torch.cat([x,src,mask],1),c); b=self.b(torch.nn.functional.avg_pool2d(a,2),c); b=self.mid(b,c); b=torch.nn.functional.interpolate(b,size=a.shape[-2:],mode='nearest'); return self.out(self.up(torch.cat([a,b],1),c))
def schedule(device,steps=200):
 # cosine cumulative alpha schedule
 x=torch.linspace(0,steps,steps+1,device=device); ac=torch.cos(((x/steps+.008)/1.008)*math.pi*.5)**2; ac=ac/ac[0]; beta=(1-ac[1:]/ac[:-1]).clamp(.0001,.999); return beta,torch.cumprod(1-beta,0)
def loss(model,batch,ac,device):
 src,y,m,ids=[v.to(device) for v in batch]; t=torch.randint(len(ac),(len(y),),device=device); noise=torch.randn_like(y); a=ac[t,None,None,None]; xt=a.sqrt()*y+(1-a).sqrt()*noise; return (model(xt,src,m,ids,t)-noise).square().mean()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',default='checkpoint.pt'); p.add_argument('--size',type=int,default=64); p.add_argument('--batch',type=int,default=8); p.add_argument('--epochs',type=int,default=10); p.add_argument('--max-steps',type=int,default=0); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); assert a.size%2==0; torch.manual_seed(a.seed); random.seed(a.seed); torch.set_num_threads(min(4,torch.get_num_threads())); dev='cuda' if torch.cuda.is_available() else 'cpu'; model=PixelDDPM().to(dev); _,ac=schedule(dev); opt=torch.optim.AdamW(model.parameters(),lr=2e-4); train=DataLoader(Pairs(a.data,'train',a.size),batch_size=a.batch,shuffle=True,num_workers=0); val=DataLoader(Pairs(a.data,'validation',a.size),batch_size=a.batch,num_workers=0); step=0; history=[]
 for ep in range(a.epochs):
  model.train(); losses=[]
  for batch in train:
   opt.zero_grad(); l=loss(model,batch,ac,dev); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); step+=1; losses.append(l.item())
   if a.max_steps and step>=a.max_steps: break
  model.eval()
  with torch.no_grad(): vl=[loss(model,b,ac,dev).item() for i,b in enumerate(val) if i<4]
  row={'epoch':ep+1,'steps':step,'train_noise_mse':float(np.mean(losses)),'validation_noise_mse_subset':float(np.mean(vl))}; history.append(row); print(row,flush=True)
  torch.save({'model':model.state_dict(),'size':a.size,'steps':200,'history':history},a.out)
  if a.max_steps and step>=a.max_steps: break
 Path(str(a.out)+'.json').write_text(json.dumps({'device':dev,'parameters':sum(p.numel() for p in model.parameters()),'history':history,'note':'Noise prediction loss is not image quality or accuracy.'},indent=2))
if __name__=='__main__': main()
