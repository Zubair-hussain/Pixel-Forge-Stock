"""Create per-photo and per-task manifests, validate paths and hashes, and report counts."""
import argparse,csv,json,hashlib,zipfile,collections,io
from pathlib import Path
from PIL import Image

def run(root):
 root=Path(root)
 if not list(root.glob('shard-*.zip')): raise FileNotFoundError(f'No shard ZIPs in {root}. Run repair_sample.py for unpacked Kaggle inputs before validation.')
 seen=set(); counts=collections.Counter(); tasks=collections.Counter(); cats=collections.Counter(); assets=0; n=0; total=0
 with (root/'rows.jsonl').open('w',encoding='utf-8') as rows,(root/'tasks.jsonl').open('w',encoding='utf-8') as tout,(root/'rows.csv').open('w',encoding='utf-8',newline='') as cf:
  writer=csv.DictWriter(cf,fieldnames=['scene_id','split','category','caption','creator','provider','license','license_url','source_url','landing_url','source_id','original_dimensions','original_sha256','pixel_sha256','shard','paths','instructions','asset_details']);writer.writeheader()
  for p in sorted(root.glob('shard-*.zip')):
   total+=p.stat().st_size
   with zipfile.ZipFile(p) as z:
    if z.testzip(): raise ValueError('Corrupt archive '+str(p))
    for ln in z.read('manifest.jsonl').splitlines():
     r=json.loads(ln); assert r['scene_id'] not in seen;seen.add(r['scene_id']); assert r['split'] in ('train','validation','test'); assert r['license'] in ('cc0','pdm') and r['landing_url']; r['shard']=p.name;r['asset_details']={}
     for key,path in r['paths'].items():
      b=z.read(path); h=hashlib.sha256(b).hexdigest()
      with Image.open(io.BytesIO(b)) as im: im.load(); r['asset_details'][key]={'path':path,'width':im.width,'height':im.height,'format':im.format,'bytes':len(b),'sha256':h}
      if key=='original': assert h==r['original_sha256']
     assets+=len(set(r['paths'].values()));counts[r['split']]+=1;cats[r['category']]+=1;n+=1
     rows.write(json.dumps(r,ensure_ascii=False)+'\n');writer.writerow({k:json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in writer.fieldnames})
     for i,ins in enumerate(r['instructions']):
      assert ins['target'] in r['paths'] and (not ins['source'] or ins['source'] in r['paths']);tasks[ins['task']]+=1
      tout.write(json.dumps({'task_id':r['scene_id']+':'+str(i),'scene_id':r['scene_id'],'split':r['split'],'shard':p.name,'caption':r['caption'],'instruction':ins['text'],'task':ins['task'],'source':r['paths'].get(ins['source']),'target':r['paths'][ins['target']]},ensure_ascii=False)+'\n')
 if not n: raise ValueError('No images')
 report={'unique_photo_rows':n,'image_assets':assets,'task_rows':sum(tasks.values()),'split_counts':dict(counts),'task_counts':dict(tasks),'category_counts':dict(cats),'compressed_shard_bytes':total,'target_15gb_met':total>=15_000_000_000,'checks':'CRC, exact ID uniqueness, image decoding, source hash, provenance presence, task references passed. No human or near-duplicate audit.'}
 (root/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);run(p.parse_args().data)
