from common import *
review_path=DATA/'mask_review.csv'
review=pd.read_csv(review_path,dtype={'image_id':str},keep_default_na=False)
assert review.image_id.is_unique and set(review.image_id)<=set(parts['test'].image_id)
assert set(review.status)<= {'approved','rejected','pending'}
assert not (review.status=='pending').any(), '請先完成所有候選遮罩審查，再重新執行此格'
assert review.loc[review.status=='rejected','reason'].str.strip().ne('').all(), '請填排除原因'
selected=review[review.status=='approved'][['image_id','mask_path']].merge(parts['test'],on='image_id',validate='one_to_one')
assert set(selected.label)==set(CLASSES), '核准樣本必須涵蓋十類'
print(selected.label.value_counts()); review.groupby(['label','status']).size().to_csv(RESULTS/'mask_review_summary.csv')
svm=joblib.load(MODELS/'hog_svm.joblib'); net=models.resnet18(weights=None); net.fc=nn.Linear(net.fc.in_features,10); net.load_state_dict(torch.load(MODELS/'resnet18_best.pth',map_location=device,weights_only=True)); net.to(device).eval()
conditions=[(1.,'none')]+[(r,d) for r in [.75,.5,.25] for d in ['top','bottom','left','right']]
rows=[]
for r in tqdm(selected.itertuples(),total=len(selected)):
    im=load_rgb(DATA/r.image_path); mask=np.asarray(Image.open(DATA/r.mask_path).convert('L'))
    assert set(np.unique(mask))<= {0,255}, 'Mask must be binary 0/255'
    variants=[occlude(im,mask,v,d) for v,d in conditions]
    sp=svm.predict(np.stack([hog_feature(a) for a,_ in variants]))
    with torch.inference_mode(): probs=net(torch.stack([eval_tf(a) for a,_ in variants]).to(device)).softmax(1).cpu().numpy()
    for j,(v,d) in enumerate(conditions):
        for name,p,confidence in [('HOG_SVM',int(sp[j]),np.nan),('ResNet18',int(probs[j].argmax()),float(probs[j].max()))]:
            rows.append(dict(image_id=r.image_id,true_label=r.label_id,model=name,visible_ratio=v,actual_ratio=variants[j][1],direction=d,predicted=p,correct=int(p==r.label_id),confidence=confidence))
pred=pd.DataFrame(rows); assert len(pred)==len(selected)*26
pred.to_csv(RESULTS/'predictions.csv',index=False); display(pred.head())
pred=pd.read_csv(RESULTS/'predictions.csv',dtype={'image_id':str})
summary=[]; per_class=[]
for (m,v,d),g in pred.groupby(['model','visible_ratio','direction']):
    summary.append(dict(model=m,visible_ratio=v,direction=d,**metrics(g.true_label,g.predicted)))
    for c,t in g.groupby('true_label'): per_class.append(dict(model=m,visible_ratio=v,direction=d,label=CLASSES[c],recall=t.correct.mean()))
s=pd.DataFrame(summary); s.to_csv(RESULTS/'evaluation_metrics.csv',index=False); pd.DataFrame(per_class).to_csv(RESULTS/'per_class_recall.csv',index=False)
for m,g in s.groupby('model'):
    rq1=g.groupby('visible_ratio').Macro_Recall.mean().sort_index(ascending=False); rq1.to_csv(RESULTS/f'RQ1_{m}.csv'); rq1.plot(marker='o'); plt.gca().invert_xaxis(); plt.ylim(0,1); plt.ylabel('Macro Recall'); plt.title(m+' RQ1'); plt.tight_layout(); plt.savefig(FIG/f'RQ1_{m}.png',dpi=180); plt.close()
    p=g[g.direction!='none'].pivot(index='visible_ratio',columns='direction',values='Macro_Recall').sort_index(ascending=False)
    p.to_csv(RESULTS/f'RQ2_RQ3_{m}.csv'); p.plot.bar(); plt.ylim(0,1); plt.ylabel('Macro Recall'); plt.tight_layout(); plt.savefig(FIG/f'RQ2_{m}.png',dpi=180); plt.close()
    p.plot(marker='o'); plt.gca().invert_xaxis(); plt.ylim(0,1); plt.ylabel('Macro Recall'); plt.tight_layout(); plt.savefig(FIG/f'RQ3_{m}.png',dpi=180); plt.close()
    plt.imshow(p,cmap='viridis',vmin=0,vmax=1,aspect='auto'); plt.xticks(range(4),p.columns); plt.yticks(range(3),p.index); plt.colorbar(label='Macro Recall'); plt.tight_layout(); plt.savefig(FIG/f'heatmap_{m}.png',dpi=180); plt.close()
    for v,d in [(1.,'none'),(.25,'top'),(.25,'bottom'),(.25,'left'),(.25,'right')]:
        t=pred[(pred.model==m)&(pred.visible_ratio==v)&(pred.direction==d)]
        ConfusionMatrixDisplay(confusion_matrix(t.true_label,t.predicted,labels=range(10)),display_labels=CLASSES).plot(xticks_rotation=45); plt.tight_layout(); plt.savefig(FIG/f'CM_{m}_{v}_{d}.png',dpi=150); plt.close()
# 原圖正確、遮蔽後錯誤的配對案例
base=pred[pred.visible_ratio==1][['image_id','model','correct']].rename(columns={'correct':'original_correct'})
errors=pred.merge(base,on=['image_id','model'],validate='many_to_one'); errors=errors[(errors.original_correct==1)&(errors.correct==0)]; errors.to_csv(RESULTS/'error_cases.csv',index=False)
display(s)