from common import *
X={s:np.stack([hog_feature(load_rgb(DATA/p)) for p in tqdm(t.image_path,desc=s)]) for s,t in parts.items()}
y={s:t.label_id.to_numpy() for s,t in parts.items()}
start=time.perf_counter(); best=-1; svm_trials=[]
for c in [.01,.1,1,10]:
    m=LinearSVC(C=c,class_weight='balanced',random_state=SEED,max_iter=10000,dual='auto'); m.fit(X['train'],y['train'])
    score=metrics(y['val'],m.predict(X['val']))['Macro_Recall']; svm_trials.append(dict(C=c,Macro_Recall=score))
    if score>best: best=score; svm=m
svm_time=time.perf_counter()-start
joblib.dump(svm,MODELS/'hog_svm.joblib'); pd.DataFrame(svm_trials).to_csv(RESULTS/'svm_validation.csv',index=False)
svm_pred=svm.predict(X['test']); baseline=[dict(model='HOG_SVM',training_seconds=svm_time,**metrics(y['test'],svm_pred))]
del X
print(baseline)
pd.DataFrame(baseline).to_csv(RESULTS/'baseline_svm.csv',index=False)
np.save(RESULTS/'svm_test_predictions.npy',svm_pred)
