import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for name in ['01_preprocess.py','02_hog_svm.py','03_resnet18.py','04_masks.py']:
    subprocess.run([sys.executable,str(root/name)],check=True,cwd=root)
print('Review dataset/mask_review.csv and masks, then run 05_evaluate.py manually.')
