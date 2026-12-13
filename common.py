from config import *
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import random, time, json, joblib, cv2, torch
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import LinearSVC
from skimage.feature import hog
from torchvision import models, transforms
from torch import nn
from torch.utils.data import Dataset, DataLoader
display = print
import platform, sklearn, torchvision

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
manifest=pd.read_csv(DATA/'dataset_split.csv',dtype={'image_id':str})
assert manifest.groupby('group_id').split.nunique().max()==1
assert set(manifest.label)==set(CLASSES)
parts={s:manifest[manifest.split==s].reset_index(drop=True) for s in ['train','val','test']}
def load_rgb(p):
    with Image.open(p) as im: return ImageOps.exif_transpose(im).convert('RGB')
def metrics(y,p):
    kw=dict(labels=list(range(10)),average='macro',zero_division=0)
    return dict(Accuracy=accuracy_score(y,p),Macro_Precision=precision_score(y,p,**kw),Macro_Recall=recall_score(y,p,**kw),Macro_F1=f1_score(y,p,**kw))
print(device, {k:len(v) for k,v in parts.items()})
(RESULTS/'model_environment.json').write_text(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,sklearn=sklearn.__version__,device=str(device),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,seed=SEED),indent=2))
def hog_feature(im):
    a=cv2.resize(np.asarray(im.convert('L')),(128,128))
    return hog(a,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys').astype(np.float32)

# 固定 0.5 標準化，不使用外部資料統計量
train_tf=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
eval_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])

def occlude(im,mask,ratio,direction):
    a=np.array(im).copy(); mask=np.asarray(mask)>0
    if mask.shape!=a.shape[:2] or not mask.any(): raise ValueError('Invalid mask')
    ys,xs=np.where(mask); k=round(len(xs)*(1-ratio))
    keys={'top':(xs,ys),'bottom':(xs,-ys),'left':(ys,xs),'right':(ys,-xs),'none':(xs,ys)}
    order=np.lexsort(keys[direction])[:k]; a[ys[order],xs[order]]=128
    return Image.fromarray(a),1-k/len(xs)

def load_models():
    svm=joblib.load(MODELS/'hog_svm.joblib')
    net=models.resnet18(weights=None)
    net.fc=nn.Linear(net.fc.in_features,10)
    net.load_state_dict(torch.load(MODELS/'resnet18_best.pth',map_location=device,weights_only=True))
    return svm,net.to(device).eval()
