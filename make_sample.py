from pathlib import Path
from skimage import data
from PIL import Image
from build_stock import build_scene,encode,flush
import json
items=[('chelsea','Cat resting indoors','animals','Stefan van der Walt','cc0','train'),('coffee','Coffee cup on a wooden table','food','Rachel Michetti','cc0','train'),('rocket','Falcon 9 night launch','aerospace','SpaceX','pdm','train'),('grass','Grass texture','nature','linolafett','cc0','train'),('brick','Brick wall texture','architecture','CC0Textures','cc0','train'),('gravel','Gravel texture','nature','CC0Textures','cc0','validation'),('camera','Photographer with camera','people','Lav Varshney','cc0','test'),('hubble_deep_field','Hubble deep field','astronomy','NASA','pdm','test'),('astronaut','Astronaut Eileen Collins','aerospace','NASA','pdm','train')]
root=Path('dataset/sample');root.mkdir(parents=True,exist_ok=True);rows=[];blobs={}
for name,title,cat,creator,lic,split in items:
 url='https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.'+name
 raw=encode(Image.fromarray(getattr(data,name)()).convert('RGB'))
 row,b=build_scene(raw,{'license':lic,'url':url,'foreign_landing_url':url,'title':title,'creator':creator,'provider':'scikit-image sample data','id':name,'category':'photograph'},cat,256,True)
 row.update(split=split,source_url_kind='documentation, not direct asset URL',caption_origin='manually assigned sample caption',original_encoding_note='RGB PNG re-encoding of bundled sample array; not original camera file',rights_review='license documented by scikit-image; underlying third-party rights may apply')
 row['caption']=title;rows.append(row);blobs.update(b)
flush(root,0,rows,blobs)
(root/'summary.json').write_text(json.dumps({'original_photos':len(rows),'compressed_bytes':(root/'shard-00000.zip').stat().st_size,'sample_only':True},indent=2))
