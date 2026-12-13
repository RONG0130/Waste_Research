from common import *
y={s:t.label_id.to_numpy() for s,t in parts.items()}
baseline=pd.read_csv(RESULTS/'baseline_svm.csv').to_dict('records')
svm_pred=np.load(RESULTS/'svm_test_predictions.npy')
class WasteDataset(Dataset):
    def __init__(self,t,tf): self.t=t; self.tf=tf
    def __len__(self): return len(self.t)
    def __getitem__(self,i):
        r=self.t.iloc[i]; return self.tf(load_rgb(DATA/r.image_path)),int(r.label_id)
loaders={s:DataLoader(WasteDataset(t,train_tf if s=='train' else eval_tf),batch_size=BATCH,shuffle=s=='train',num_workers=0,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(SEED)) for s,t in parts.items()}
net=models.resnet18(weights=None); net.fc=nn.Linear(net.fc.in_features,10); net.to(device)
weights=len(parts['train'])/(10*np.bincount(y['train'],minlength=10)); loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
opt=torch.optim.Adam(net.parameters(),lr=.001)
def epoch(loader,training=False):
    net.train(training); ys=[]; ps=[]; total=0
    with torch.set_grad_enabled(training):
        for a,b in loader:
            a,b=a.to(device),b.to(device)
            if training: opt.zero_grad()
            out=net(a); loss=loss_fn(out,b)
            if training: loss.backward(); opt.step()
            total+=loss.item()*len(b); ys.extend(b.cpu().tolist()); ps.extend(out.argmax(1).cpu().tolist())
    return total/len(ys),metrics(ys,ps),np.array(ps)
history=[]; best=-1; stale=0; start=time.perf_counter()
for e in range(EPOCHS):
    tl,tm,_=epoch(loaders['train'],True); vl,vm,_=epoch(loaders['val'])
    history.append(dict(epoch=e+1,train_loss=tl,val_loss=vl,train_accuracy=tm['Accuracy'],val_accuracy=vm['Accuracy'],val_macro_recall=vm['Macro_Recall']))
    pd.DataFrame(history).to_csv(RESULTS/'training_history.csv',index=False)
    print(history[-1])
    if vm['Macro_Recall']>best:
        best=vm['Macro_Recall']; stale=0; torch.save(net.state_dict(),MODELS/'resnet18_best.pth')
    else: stale+=1
    if stale>=7: break
res_time=time.perf_counter()-start
net.load_state_dict(torch.load(MODELS/'resnet18_best.pth',map_location=device,weights_only=True)); net.eval()
_,test_metrics,res_pred=epoch(loaders['test']); baseline.append(dict(model='ResNet18',training_seconds=res_time,**test_metrics))
pd.DataFrame(baseline).to_csv(RESULTS/'baseline_metrics.csv',index=False); display(pd.DataFrame(baseline))
h=pd.DataFrame(history).set_index('epoch')
for cols,name in [(['train_loss','val_loss'],'loss'),(['train_accuracy','val_accuracy','val_macro_recall'],'accuracy')]:
    h[cols].plot(); plt.tight_layout(); plt.savefig(FIG/f'training_{name}.png',dpi=180); plt.close()
for name,p in [('HOG_SVM',svm_pred),('ResNet18',res_pred)]:
    ConfusionMatrixDisplay(confusion_matrix(y['test'],p,labels=range(10)),display_labels=CLASSES).plot(xticks_rotation=45); plt.tight_layout(); plt.savefig(FIG/f'baseline_{name}.png',dpi=180); plt.close()