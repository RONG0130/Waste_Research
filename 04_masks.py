from common import *
MASK=DATA/'masks'; MASK.mkdir(exist_ok=True)
review_path=DATA/'mask_review.csv'
if not review_path.exists():
    sample=pd.concat([g.sample(min(PER_CLASS,len(g)),random_state=SEED) for _,g in parts['test'].groupby('label')],ignore_index=True)
    sample['status']='pending'; sample['reason']=''; sample['mask_path']=sample.image_id.map(lambda x:f'masks/{x}.png'); sample.to_csv(review_path,index=False)
review=pd.read_csv(review_path,dtype={'image_id':str},keep_default_na=False)
for r in tqdm(review.itertuples(),total=len(review)):
    dest=DATA/r.mask_path
    if dest.exists(): continue
    im=np.asarray(load_rgb(DATA/r.image_path)); h,w=im.shape[:2]
    if min(h,w)<5: continue
    # 縮小運算尺寸，再以最近鄰還原
    scale=min(1,512/max(h,w)); a=cv2.resize(im,(max(5,round(w*scale)),max(5,round(h*scale)))); H,W=a.shape[:2]
    m=np.zeros((H,W),np.uint8); dx=max(1,W//20); dy=max(1,H//20)
    try:
        cv2.grabCut(a.copy(),m,(dx,dy,W-2*dx,H-2*dy),np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_RECT)
        mask=cv2.resize(np.where((m==1)|(m==3),255,0).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST); Image.fromarray(mask).save(dest)
    except cv2.error: print('需手動標註',r.image_id)
print(review_path); print(review.status.value_counts())
preview=DATA/'mask_previews'; preview.mkdir(exist_ok=True)
for r in review.itertuples():
    fig,ax=plt.subplots(1,2,figsize=(8,4)); ax[0].imshow(load_rgb(DATA/r.image_path)); ax[0].set_title(r.label)
    if (DATA/r.mask_path).exists(): ax[1].imshow(Image.open(DATA/r.mask_path),cmap='gray',vmin=0,vmax=255)
    for a in ax: a.axis('off')
    fig.savefig(preview/f'{r.image_id}.jpg',dpi=100); plt.close(fig)
