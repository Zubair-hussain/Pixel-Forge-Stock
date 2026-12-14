"""Held-out noise loss and sampled restoration PSNR vs bicubic input. No fabricated accuracy."""
import argparse,json,math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from train import PixelDDPM,Pairs,schedule
from PIL import Image

def psnr(x,y): return -10*math.log10(max(float(((x-y)/2).square().mean()),1e-12))
@torch.no_grad()
def run(a):
 torch.manual_seed(a.seed);torch.set_num_threads(4);dev='cuda' if torch.cuda.is_available() else 'cpu';ck=torch.load(a.checkpoint,map_location=dev,weights_only=True);model=PixelDDPM().to(dev);model.load_state_dict(ck['model']);model.eval();beta,ac=schedule(dev,ck['steps']);ds=Pairs(a.data,'test',ck['size']); stats=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True); per={}; samples=0
 for i in range(len(ds)):
  _,r,ins=ds.rows[i]; task=ins['task'];src,y,mask,ids=[x[None].to(dev) for x in ds[i]];t=torch.randint(len(ac),(1,),device=dev);noise=torch.randn_like(y);alpha=ac[t,None,None,None]; pred=model(alpha.sqrt()*y+(1-alpha).sqrt()*noise,src,mask,ids,t);mse=float((pred-noise).square().mean());per.setdefault(task,[]).append(mse);row={'scene_id':r['scene_id'],'task':task,'noise_mse':mse}
  if ins['source'] and samples<a.max_samples:
   x=torch.randn_like(y)
   # deterministic DDIM subsampling, same schedule as training
   indices=torch.linspace(len(ac)-1,0,min(25,len(ac))).long().unique_consecutive().tolist()
   for j,k in enumerate(indices):
    eps=model(x,src,mask,ids,torch.tensor([k],device=dev));x0=((x-(1-ac[k]).sqrt()*eps)/ac[k].sqrt()).clamp(-1,1); prev=ac[indices[j+1]] if j+1<len(indices) else torch.tensor(1.,device=dev);x=prev.sqrt()*x0+(1-prev).sqrt()*eps
   row.update(sample_psnr_db=psnr(x,y),bicubic_input_psnr_db=psnr(src,y));samples+=1
   for label,img in [('source',src),('target',y),('prediction',x)]: Image.fromarray(((img[0].clamp(-1,1)+1)*127.5).byte().permute(1,2,0).cpu().numpy()).save(out/f'{i:05d}_{label}.png')
  stats.append(row)
 report={'test_task_rows':len(stats),'test_unique_photos':len(set(r['scene_id'] for r in stats)),'noise_mse_by_task':{k:sum(v)/len(v) for k,v in per.items()},'mean_noise_mse':sum(r['noise_mse'] for r in stats)/len(stats),'restoration_samples':samples,'mean_sample_psnr_db':sum(r.get('sample_psnr_db',0) for r in stats)/samples if samples else None,'mean_bicubic_psnr_db':sum(r.get('bicubic_input_psnr_db',0) for r in stats)/samples if samples else None,'seed':a.seed,'note':'Held-out smoke or full-run metrics depending on input. Random noise MSE not accuracy; PSNR only on sampled restoration pairs. No FID or general image quality claim.'}
 (out/'metrics.json').write_text(json.dumps(report,indent=2));(out/'per_task.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in stats));print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',default='evaluation');p.add_argument('--max-samples',type=int,default=32);p.add_argument('--seed',type=int,default=123);run(p.parse_args())
