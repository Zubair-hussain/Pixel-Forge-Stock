#!/usr/bin/env python3
"""Collect real openly licensed photographs, not generated images. Run with internet enabled."""
import argparse, hashlib, io, json, random, time, zipfile, re, os
from pathlib import Path
import requests
from PIL import Image, ImageOps, ImageFilter
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

QUERIES = ['mountain landscape','forest waterfall','ocean beach','desert dunes','snow landscape','night sky astronomy','city skyline','modern architecture','interior room','historic architecture','coffee cup','food photography','fresh fruit','flower macro','wildlife bird','wildlife mammal','insect macro','ocean wildlife','car vehicle','train railway','airplane','computer keyboard','camera lens','office desk','product still life','wood texture','stone texture','fabric texture','water reflection','garden plants','street photography','rural farm','bridge architecture','industrial machinery','sunset landscape','clouds sky','rock formations','tropical island','autumn forest','winter trees','ceramic pottery','musical instrument','sports equipment','books still life','glass objects','kitchen utensils','abstract texture','mountain lake','rain droplets','coastal lighthouse']
LICENSES={'cc0':'https://creativecommons.org/publicdomain/zero/1.0/','pdm':'https://creativecommons.org/publicdomain/mark/1.0/'}
S=requests.Session(); S.headers['User-Agent']='PixelForgeStockResearch/1.0 (open image dataset builder; requests)'; S.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=[429,500,502,503,504],respect_retry_after_header=True)))
Image.MAX_IMAGE_PIXELS=70_000_000

def search(query,page,source):
    params={'q':query,'license':'cc0,pdm','category':'photograph','mature':'false','page_size':20,'page':page,'source':source}
    r=S.get('https://api.openverse.org/v1/images/',params=params,timeout=40); r.raise_for_status(); return r.json()

def download(url):
    with S.get(url,timeout=(12,45),stream=True) as r:
        r.raise_for_status(); b=bytearray()
        for chunk in r.iter_content(65536):
            b.extend(chunk)
            if len(b)>35_000_000: raise ValueError('oversized file')
    return bytes(b)

def encode(im,fmt='PNG',**kw):
    b=io.BytesIO(); im.save(b,format=fmt,**kw); return b.getvalue()

def build_scene(raw, record, query, size, derived):
    license=record.get('license','').lower()
    if license not in LICENSES or not record.get('foreign_landing_url') or not record.get('url'): raise ValueError('missing rights or provenance')
    if record.get('mature') or record.get('category') not in (None,'photograph'): raise ValueError('not a safe photograph candidate')
    with Image.open(io.BytesIO(raw)) as original:
        if original.format not in ('JPEG','PNG','WEBP') or min(original.size)<size or max(original.size)/min(original.size)>3: raise ValueError('image dimensions or format')
        fmt=original.format; original_size=list(original.size); im=ImageOps.exif_transpose(original).convert('RGB')
    raw_sha=hashlib.sha256(raw).hexdigest(); pixel_sha=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest(); scene=pixel_sha[:24]
    target=ImageOps.fit(im,(size,size),method=Image.Resampling.LANCZOS)
    # Original bytes preserved; no AI images, no procedural scenes.
    root='photos/'+scene; paths={'original':root+'.'+{'JPEG':'jpg','PNG':'png','WEBP':'webp'}[fmt]}; blobs={paths['original']:raw}
    title=' '.join(str(record.get('title') or query).split())[:300]
    tags=[str(t.get('name','')) for t in (record.get('tags') or []) if isinstance(t,dict)][:20]
    caption=title+(' | Source tags: '+', '.join(tags) if tags else '')
    if derived:
        paths['advanced']=root+'/target.png'; blobs[paths['advanced']]=encode(target)
        for key,n in [('basic',max(16,size//8)),('intermediate',max(32,size//2))]:
            paths[key]=root+'/'+key+'.png'; blobs[paths[key]]=encode(target.resize((n,n),Image.Resampling.LANCZOS).resize((size,size),Image.Resampling.BICUBIC))
        ins=[{'task':'text_to_image','source':None,'target':'advanced','text':'Create a photograph: '+caption},{'task':'refinement','source':'basic','target':'advanced','text':'Restore fine photographic detail from low resolution.'},{'task':'super_resolution','source':'intermediate','target':'advanced','text':'Restore the original photographic detail.'}]
    else:
        paths['advanced']=paths['original']; ins=[{'task':'text_to_image','source':None,'target':'advanced','text':'Create a photograph: '+caption}]
    bucket=int(pixel_sha[:8],16)%100; split='train' if bucket<90 else 'validation' if bucket<95 else 'test'
    row={'scene_id':scene,'split':split,'category':query,'caption':caption,'caption_origin':'source title and tags; not independently verified','paths':paths,'instructions':ins,'original_sha256':raw_sha,'pixel_sha256':pixel_sha,'original_dimensions':original_size,'source_url':record['url'],'landing_url':record['foreign_landing_url'],'creator':record.get('creator'),'provider':record.get('provider'),'license':license,'license_url':record.get('license_url') or LICENSES[license],'source_id':record.get('id'),'derived':derived}
    return row,blobs

def flush(out,index,rows,blobs):
    dst=out/f'shard-{index:05d}.zip'; temp=dst.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p,b in blobs.items(): z.writestr(p,b)
        z.writestr('manifest.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    with zipfile.ZipFile(temp) as z:
        if z.testzip(): raise RuntimeError('archive CRC failure')
    temp.replace(dst); print(f'{dst.name}: {len(rows)} originals; {dst.stat().st_size/1e6:.1f} MB',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='stock15'); p.add_argument('--target-gb',type=float,default=15); p.add_argument('--size',type=int,default=768); p.add_argument('--shard-scenes',type=int,default=128); p.add_argument('--pages',type=int,default=12); p.add_argument('--source',default='stocksnap,wikimedia,flickr'); p.add_argument('--derived',action='store_true',help='Optional photographic downsampling pairs; no generated scenes'); p.add_argument('--max-images',type=int,default=0); p.add_argument('--delay',type=float,default=1.0); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    seen=set(); shards=sorted(out.glob('shard-*.zip')); count=0; total=sum(s.stat().st_size for s in shards); idx=max([int(s.stem.split('-')[-1]) for s in shards],default=-1)+1
    for s in shards:
        with zipfile.ZipFile(s) as z:
            for ln in z.read('manifest.jsonl').splitlines(): r=json.loads(ln); seen.add(r['pixel_sha256']); count+=1
    target=int(a.target_gb*1e9); rows=[]; blobs={}; done=lambda: total>=target or (a.max_images>0 and count>=a.max_images)
    errors=0
    for page in range(1,a.pages+1):
        for q in QUERIES:
            if done(): break
            try: payload=search(q,page,a.source)
            except requests.RequestException as e:
                print(f'Search unavailable {q} page {page}: {e}',flush=True); errors+=1
                if errors>=5: break
                continue
            errors=0
            for rec in payload.get('results',[]):
                if done(): break
                try:
                    row,assets=build_scene(download(rec['url']),rec,q,a.size,a.derived)
                    if row['pixel_sha256'] in seen: continue
                    seen.add(row['pixel_sha256']); rows.append(row); blobs.update(assets); count+=1
                except (requests.RequestException,ValueError,KeyError,OSError,Image.DecompressionBombError) as e:
                    print(f'Skip {rec.get("id")}: {type(e).__name__}',flush=True); continue
                if len(rows)>=a.shard_scenes or (total+sum(map(len,blobs.values()))>=target):
                    flush(out,idx,rows,blobs); total+=(out/f'shard-{idx:05d}.zip').stat().st_size; idx+=1; rows=[]; blobs={}
            time.sleep(a.delay)
        if done() or errors>=5: break
    if rows: flush(out,idx,rows,blobs)
    total=sum(s.stat().st_size for s in out.glob('shard-*.zip'))
    summary={'original_photos':count,'compressed_bytes':total,'target_bytes':target,'target_met':total>=target,'shards':len(list(out.glob('shard-*.zip'))),'derived_pairs':a.derived,'warning':'License metadata is indexed, not legal clearance; review source pages and remove mislabelled, AI-generated or restricted content before publishing.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2));
    if not count: raise SystemExit('No photographs obtained; check internet, rate limits and source availability.')
if __name__=='__main__': main()
