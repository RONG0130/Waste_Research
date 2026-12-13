from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
RESULTS = ROOT / 'results'
FIG = ROOT / 'figures'
MODELS = ROOT / 'models'
for p in (DATA, RESULTS, FIG, MODELS): p.mkdir(exist_ok=True)
SEED = 42
PHASH_THRESHOLD = 4
CLASSES = ['battery','biological','cardboard','clothes','glass','metal','paper','plastic','shoes','trash']
EPOCHS = 30
BATCH = 32
PER_CLASS = 50
HANDLE = 'sumn2u/garbage-classification-v2/versions/8'
