# 遮蔽程度與空間位置對垃圾影像分類效能的影響

本專案完成十類垃圾影像的資料整理、兩種分類模型訓練，以及受控遮蔽評估。研究以同一張影像的原圖與遮蔽版本進行配對比較，分析物件可見比例及遮蔽方向如何影響 HOG＋Linear SVM 與 ResNet-18 的分類表現。儲存庫收錄研究程式、資料切分清單、人工審查後的物件遮罩、逐筆預測與結果圖表。

## 專題貢獻者
- [@RONG0130](https://github.com/RONG0130)
- [@Garry1108](https://github.com/Garry1108)
- [@ChenYi-elian](https://github.com/ChenYi-elian)

## 研究資料與實驗設計

- 使用 [Kaggle Garbage Classification V2（第 8 版）](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2/versions/8)，共 19,762 張有效影像。訓練、驗證與測試集分別為 13,834、2,964 與 2,964 張。
- 使用 SHA-256 檢查完全重複檔案，以感知雜湊（pHash，門檻 4）建立近似影像群組，再按類別與群組進行切分。隨機種子為 42。
- HOG＋Linear SVM 以驗證集巨集平均召回率選定 `C=0.01`。ResNet-18 採隨機初始化，訓練紀錄共 25 個 epochs，第 18 個 epoch 的驗證集巨集平均召回率最高。
- 由測試集每類抽取 50 張，經 GrabCut 產生遮罩及人工審查後保留 488 張。每張原圖包含未額外遮蔽的 100% 條件，以及 75%、50%、25% 可見比例各搭配上、下、左、右四個方向，共 13 種條件。兩模型合計產生 12,688 筆預測。

## 實驗成果

### 完整測試集（2,964 張）

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1-score | 訓練計時（秒） |
|---|---:|---:|---:|---:|---:|
| HOG＋Linear SVM | 54.82% | 46.03% | 46.43% | 45.98% | 553.477 |
| ResNet-18 | 78.44% | 73.84% | 75.99% | 74.42% | 5,846.539 |

### 受控遮蔽實驗（488 張原圖）

| 物件可見比例 | HOG＋Linear SVM Macro Recall | ResNet-18 Macro Recall |
|---|---:|---:|
| 100% | 46.15% | 75.09% |
| 75% | 42.94% | 67.56% |
| 50% | 36.52% | 58.33% |
| 25% | 32.96% | 45.84% |

100% 為原圖結果，其餘為四個遮蔽方向的平均。兩模型的巨集平均召回率均隨物件可見比例下降而降低。ResNet-18 在 75% 和 50% 時以下方遮蔽的召回率最高，25% 時以上方遮蔽最高。這些是單一種子的描述性結果。方向差異及交互作用仍待統計檢驗，背景遮蔽對照留待後續研究。品質檢查發現 3 張原圖的遮罩前景像素過少，已保留原始評估紀錄供複核。

![ResNet-18 在不同物件可見比例下的 Macro Recall](figures/RQ1_ResNet18.png)

[完整測試集結果](results/baseline_metrics.csv) · [各遮蔽條件結果](results/evaluation_metrics.csv) · [逐筆預測](results/predictions.csv) · [ResNet-18 基準混淆矩陣](figures/baseline_ResNet18.png)

## 專案檔案

| 檔案或目錄 | 用途 |
|---|---|
| `01_preprocess.py` | 下載指定資料集版本、盤點影像、分組與切分。 |
| `02_hog_svm.py`、`03_resnet18.py` | 訓練模型及評估完整測試集。 |
| `04_masks.py`、`04_mask_review.py` | 產生物件遮罩與預覽，並提供本機人工審查工具。 |
| `05_evaluate.py`、`06_demo.py` | 執行批次遮蔽評估，或開啟本機 Gradio 展示介面。 |
| `dataset_split.csv`、`train.csv`、`val.csv`、`test.csv` | 原始實驗使用的資料切分清單。 |
| `mask_review.csv`、`masks/` | 500 張候選影像的遮罩與人工審查紀錄。 |
| `results/`、`figures/` | 訓練紀錄、評估指標、分類錯誤案例及圖表。 |

## 本機執行

以下命令適用於 Windows PowerShell。使用 Python 3.11 建立虛擬環境。原始影像由前處理程式透過 KaggleHub 下載，模型權重由本機訓練產生。複跑會更新 `results/`、`figures/` 及 `models/` 內的對應輸出，建議使用另一份工作目錄保留原始成果。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_preprocess.py

# 還原本次實驗的資料切分清單與已審查遮罩
Copy-Item -LiteralPath dataset_split.csv,train.csv,val.csv,test.csv,mask_review.csv -Destination .\dataset -Force
New-Item -ItemType Directory -Path .\dataset\masks -Force | Out-Null
Copy-Item -Path .\masks\*.png -Destination .\dataset\masks -Force

.\.venv\Scripts\python.exe 02_hog_svm.py
.\.venv\Scripts\python.exe 03_resnet18.py
.\.venv\Scripts\python.exe 05_evaluate.py
```

如需重新產生遮罩預覽，可在還原資料清單與遮罩後執行 `04_masks.py`。如需以新的樣本切分重新進行研究，可在新的工作目錄執行 `run_all.py`，再用 `04_mask_review.py` 檢查遮罩，完成審查後執行 `05_evaluate.py`。

兩個模型訓練完成後，可用下列命令開啟本機展示介面。上傳原始影像與同尺寸二值遮罩，選擇可見比例、方向及模型，即可比較原圖與遮蔽圖的預測與實際可見比例。

```powershell
.\.venv\Scripts\python.exe 06_demo.py
```

原始實驗運算環境及切分參數可查閱 [模型環境](results/model_environment.json) 與 [前處理設定](results/preprocessing_config.json)。
