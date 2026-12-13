from config import *
import os, random, json, hashlib, shutil, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import imagehash, kagglehub, sklearn
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedGroupKFold

random.seed(SEED); np.random.seed(SEED)

HANDLE = 'sumn2u/garbage-classification-v2/versions/8'
source = Path(kagglehub.dataset_download(HANDLE))
print('Downloaded:', source)

rows = []
for p in tqdm(sorted(source.rglob('*'))):
    if not p.is_file() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff','.gif','.jfif'}: continue
    rel = p.relative_to(source)
    labels = set(x.lower() for x in rel.parts[:-1]) & set(CLASSES)
    r = dict(source_path=rel.as_posix(), label=next(iter(labels)) if len(labels)==1 else '', status='valid', error='')
    try:
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im:
            fmt = im.format
            im = ImageOps.exif_transpose(im).convert('RGB'); im.load()
            r.update(width=im.width,height=im.height,format=fmt,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),phash=str(imagehash.phash(im)))
        if len(labels)!=1: r['status']='unknown_label'
    except Exception as e:
        r.update(status='corrupt',error=str(e))
    rows.append(r)
audit = pd.DataFrame(rows)
assert len(audit), 'No images found'
print(audit.status.value_counts())
print(audit.groupby(['label','status']).size())
audit.to_csv(RESULTS/'image_inventory.csv',index=False,encoding='utf-8-sig')
assert set(audit.loc[audit.status=='valid','label'])==set(CLASSES), 'Missing classes: inspect folder structure before continuing'

for _, g in audit[audit.status=='valid'].groupby('sha256'):
    if g.label.nunique()>1: audit.loc[g.index,'status']='exact_label_conflict'
    elif len(g)>1: audit.loc[g.index[1:],'status']='exact_duplicate'
audit.to_csv(RESULTS/'image_inventory.csv',index=False,encoding='utf-8-sig')
df = audit[audit.status=='valid'].copy().reset_index(drop=True)
print(audit.status.value_counts())

parent=list(range(len(df)))
def find(x):
    while parent[x]!=x:
        parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b):
    a,b=find(a),find(b)
    if a!=b: parent[max(a,b)]=min(a,b)
class BKTree:
    def __init__(self): self.root=None
    def add(self,h,i):
        if self.root is None: self.root=[h,[i],{}]; return
        node=self.root
        while True:
            d=(h^node[0]).bit_count()
            if d==0: node[1].append(i); return
            if d not in node[2]: node[2][d]=[h,[i],{}]; return
            node=node[2][d]
    def query(self,h,t):
        stack=[self.root] if self.root else []
        while stack:
            node=stack.pop(); d=(h^node[0]).bit_count()
            if d<=t:
                for i in node[1]: yield i,d
            stack.extend(v for k,v in node[2].items() if d-t<=k<=d+t)
tree=BKTree(); pairs=[]
for i,h in enumerate(tqdm(df.phash)):
    h=int(h,16)
    for j,d in tree.query(h,PHASH_THRESHOLD):
        union(i,j); pairs.append((j,i,d))
    tree.add(h,i)
df['group_id']=[f'G{find(i):06d}' for i in range(len(df))]
pair_df=pd.DataFrame([(df.at[j,'source_path'],df.at[i,'source_path'],d,df.at[j,'label'],df.at[i,'label']) for j,i,d in pairs],columns=['path_a','path_b','distance','label_a','label_b'])
pair_df.to_csv(RESULTS/'near_duplicate_pairs.csv',index=False,encoding='utf-8-sig')
print('Candidate pairs:',len(pairs),'Groups:',df.group_id.nunique())
print('Largest groups:',df.group_id.value_counts().head())

assert df.groupby('label').group_id.nunique().min()>=20, 'Too few independent groups for 20 folds'
y=df.label.to_numpy(); groups=df.group_id.to_numpy()
folds=np.empty(len(df),dtype=int)
cv=StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=SEED)
for k,(_,idx) in enumerate(cv.split(np.zeros(len(df)),y,groups)): folds[idx]=k
counts=pd.crosstab(folds,y).reindex(index=range(20),columns=CLASSES,fill_value=0).to_numpy()
total=counts.sum(axis=0); rng=np.random.default_rng(SEED)
best=None
for _ in range(3000):
    perm=rng.permutation(20); v,t=perm[:3],perm[3:6]
    a=counts[v].sum(0); b=counts[t].sum(0); tr=total-a-b
    if min(a.min(),b.min(),tr.min())==0: continue
    score=np.mean((a/total-.15)**2+(b/total-.15)**2+(tr/total-.7)**2)
    if best is None or score<best[0]: best=(score,v.copy(),t.copy())
assert best is not None, 'Unable to create split with all classes'
df['split']=np.where(np.isin(folds,best[1]),'val',np.where(np.isin(folds,best[2]),'test','train'))
df['label_id']=df.label.map({v:i for i,v in enumerate(CLASSES)})
df['image_id']=df.sha256.str[:24]
assert df.image_id.is_unique
assert df.groupby('group_id').split.nunique().max()==1
assert df.groupby('sha256').split.nunique().max()==1
assert df.groupby('split').label.nunique().eq(10).all()
print(pd.crosstab(df.label,df.split))
print(df.split.value_counts(normalize=True))

df['image_path']=[f'raw/{label}/{sha}{Path(p).suffix.lower()}' for label,sha,p in zip(df.label,df.sha256,df.source_path)]
for r in tqdm(df.itertuples(),total=len(df)):
    dst=DATA/r.image_path; dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest()!=r.sha256:
        shutil.copyfile(source/r.source_path,dst)
assert all((DATA/p).is_file() for p in df.image_path)
df.to_csv(DATA/'dataset_split.csv',index=False,encoding='utf-8-sig')
for s in ['train','val','test']:
    df[df.split==s].to_csv(DATA/f'{s}.csv',index=False,encoding='utf-8-sig')
print('Saved:',DATA/'dataset_split.csv')

stats=pd.DataFrame({'before':audit.label.value_counts(),'after':df.label.value_counts()}).reindex(CLASSES).fillna(0).astype(int)
split_stats=pd.crosstab(df.label,df.split).reindex(index=CLASSES,columns=['train','val','test'],fill_value=0)
stats=stats.join(split_stats); stats.to_csv(RESULTS/'dataset_statistics.csv',encoding='utf-8-sig')
for name,table,title in [('class_distribution',stats[['before','after']],'Before and after cleaning'),('split_distribution',split_stats,'Class distribution by split')]:
    ax=table.plot.bar(figsize=(12,5)); ax.set_title(title); ax.set_ylabel('Images'); plt.xticks(rotation=35,ha='right'); plt.tight_layout(); plt.savefig(FIG/f'{name}.png',dpi=200); plt.close()
audit.status.value_counts().rename_axis('status').to_csv(RESULTS/'quality_summary.csv',header=['count'])
print(stats)

config=dict(dataset=HANDLE,seed=SEED,phash_threshold=PHASH_THRESHOLD,classes=CLASSES,target_split={'train':.7,'val':.15,'test':.15},actual_counts=df.split.value_counts().to_dict(),inventory_count=len(audit),valid_count=len(df),python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__)
(RESULTS/'preprocessing_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
print(json.dumps(config,indent=2))
print('PASS: no SHA-256 or pHash group overlap across splits')
print('Next notebook: read dataset_split.csv; resolve image_path relative to dataset folder.')
