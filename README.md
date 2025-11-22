# 機器學習 Project 競賽一

隊伍：TEAM_8740  
隊員：葉騏緯  
Public Leaderboard：0.771264 / Rank 52  

<img src="https://meee.com.tw/5wdtpqJ.png" alt="project1 leaderboard">

## 資料處理與程式環境

### 資料與切分

本專案處理 50 筆心臟 3D 斷層影像（patient0001–0050）

最新切分：test=0001–0005、train=0006–0045（40 筆，盡量放大訓練量）、val=0046–0050，設定集中在 `CardiacSegV2/exps/data_dicts/chgh/AICUP_training.json`  
原始 NIfTI 檔置於 `dataset/`，推論輸入放在 `myo_pred/chgh/image/`，推論結果輸出到 `myo_pred/chgh/infer_2/`  
這份 JSON 會被 `train.sh` 與 `infer.sh` 共同使用，確保訓練與推論的檔名/路徑一致，避免因資料不齊或命名差異導致失敗

### 目錄與環境

- 核心腳本：`train.sh`（啟動訓練）與 `infer.sh`（批次推論）。  
- 輸出目錄：`CardiacSegV2/exps/exps/swinunetr/chgh/tune_results/project_train/`，內含 `models/`, `logs/`, `evals/`。  
- 硬體：Ubuntu 20.04.6 LTS + NVIDIA RTX A4500 20GB，CUDA 12.2。  
- Python/依賴：PyTorch 1.12.1+cu113、MONAI 1.2.0、Ray 2.5.0、timm 0.6.13；`uv run` 會自動建立 Python 3.10 虛擬環境並安裝 `pyproject.toml` 中的套件。  
- Ray 會把 `CardiacSegV2` 打包成 working_dir，分配 CPU/GPU 各 1，並在本機寫入 tensorboard log 與模型檔。

`pyproject.toml`:

```toml
[project]
name = "ml2025f-project-1"
version = "0.1.0"
description = "This repo is for AI CUP 2025秋季賽 - 電腦斷層心臟肌肉影像分割競賽 I - 心臟肌肉影像分割"
readme = "README.md"
requires-python = "==3.10.*"
dependencies = [
    "torch==1.12.1+cu113",
    "torchvision==0.13.1+cu113",
    "torchaudio==0.12.1+cu113",

    "monai[nibabel,tqdm,einops]==1.2.0",
    "monailabel==0.7.0",
    "timm==0.6.13",

    "tensorboard==2.13.0",
    "ml-collections>=1.1.0",
    "monai==1.2.0",
    "numpy==1.26.4",
    "pydantic<2.0",
    "ray==2.5.0",
    "scikit-learn==1.2.2",
    "pandas==1.5.3",
    "matplotlib==3.7.1",
    "torchsummaryX==1.3.0",
    "toml==0.10.2",
    "tabulate==0.9.0",
    "ipykernel>=6,<7",
]


[tool.uv.sources]
torch = { index = "pytorch-cu113" }
torchvision = { index = "pytorch-cu113" }
torchaudio = { index = "pytorch-cu113" }

[[tool.uv.index]]
name = "pytorch-cu113"
url = "https://download.pytorch.org/whl/cu113"
explicit = true

```

## 模型設計與訓練策略

[專案程式碼](https://github.com/chiwei085/ml2025f_project_1.git)

### 模型與超參數

使用 SwinUNETR：Swin Transformer encoder 捕捉長距離關聯，UNet decoder 回復細節，並啟用 checkpointing 降低顯存。輸入以滑動視窗 roi=(96,96,96)，兼顧解析度與 20GB GPU 的記憶體限制。主要超參數（`train.sh` 同步到 `infer.sh`）：`max_epoch=300`、`val_every=10`、`batch_size=1`、`feature_size=32`、`depths=3 3 9 3`、`kernel_size=7`、`drop_rate=0.1`、`lr=1e-4`、`weight_decay=1e-4`、Optimizer=AdamW、Loss=DiceCELoss；Ray Tune 目前跑單 trial（CPU/GPU 1/1）

| hyper        | value    |
| :----------- | :------- |
| max_epoch    | 300      |
| roi_xyz      | 96 96 96 |
| feature_size | 32       |
| drop_rate    | 0.1      |
| depths       | 3 3 9 3  |
| kernel_size  | 7        |
| optim        | AdamW    |
| lr           | 1e-4     |
| weight_decay | 1e-4     |
| batch_size   | 1        |

### 訓練與推論流程

- 訓練：`train.sh` 會建立 `project_train` 目錄、載入 JSON 切分、使用 MONAI 增強與重取樣，滑窗餵入 SwinUNETR。Ray 持續記錄 tensorboard log，並在驗證提升時更新 `models/best_model.pth`  
- 推論：`infer.sh` 讀取同一組超參數與最佳權重，對 `myo_pred/chgh/image/` 下的多個檔案逐一滑窗推論，後處理包含 orientation 還原與 NIfTI 輸出到 `myo_pred/chgh/infer/`  

`train.sh` 核心部份：

```sh
uv run "${WORKSPACE_DIR}/expers/tune.py" \
  --tune_mode train \
  --exp_name "${EXP_NAME}" \
  --data_name "${DATA_NAME}" \
  --data_dir "${DATA_DIR}" \
  --root_exp_dir "${ROOT_EXP_DIR}" \
  --model_name "${MODEL_NAME}" \
  --model_dir "${MODEL_DIR}" \
  --log_dir "${LOG_DIR}" \
  --eval_dir "${EVAL_DIR}" \
  --start_epoch 0 \
  --val_every 10 \
  --max_early_stop_count 30 \
  --max_epoch 300 \
  --data_dicts_json "${DATA_DICTS_JSON}" \
  --pin_memory \
  --out_channels 4 \
  --patch_size 4 \
  --feature_size 32 \
  --drop_rate 0.1 \
  --depths 3 3 9 3 \
  --kernel_size 7 \
  --exp_rate 4 \
  --norm_name layer \
  --a_min -42 \
  --a_max 423 \
  --space_x 0.7 \
  --space_y 0.7 \
  --space_z 1.0 \
  --roi_x 96 \
  --roi_y 96 \
  --roi_z 96 \
  --optim AdamW \
  --lr 1e-4 \
  --weight_decay 1e-4 \
  --use_init_weights \
  --infer_post_process \
  --batch_size 1 \
  --sw_batch_size 1 \
  --workers 2 \
  "${CKPT_ARGS[@]}"
```

`infer.sh` 核心部份：

```sh
found_any=false
while IFS= read -r -d '' img_pth; do
  found_any=true
  echo "[RUN ] ${img_pth}"

  uv run "${INFER_SCRIPT}" \
    --model_name "${MODEL_NAME}" \
    --data_name "${DATA_NAME}" \
    --data_dir "${DATA_DIR}" \
    --model_dir "${MODEL_DIR}" \
    --infer_dir "${INFER_OUT_DIR}" \
    --checkpoint "${BEST_CHECKPOINT}" \
    --img_pth "${img_pth}" \
    --out_channels="${OUT_CHANNELS}" \
    --patch_size="${PATCH_SIZE}" \
    --feature_size="${FEATURE_SIZE}" \
    --drop_rate="${DROP_RATE}" \
    --depths "${DEPTHS[@]}" \
    --kernel_size="${KERNEL_SIZE}" \
    --exp_rate="${EXP_RATE}" \
    --norm_name="${NORM_NAME}" \
    --a_min="${A_MIN}" \
    --a_max="${A_MAX}" \
    --space_x="${SPACE_X}" \
    --space_y="${SPACE_Y}" \
    --space_z="${SPACE_Z}" \
    --roi_x="${ROI_X}" \
    --roi_y="${ROI_Y}" \
    --roi_z="${ROI_Z}" \
    --infer_post_process

  echo "[DONE] ${img_pth}"
  echo
done < <(find "${PRED_IMAGES_DIR}" -maxdepth 1 -type f -print0 | sort -z)
```

## 分析與結論

SwinUNETR 相較傳統 UNet 提供更好的全域建模能力，特別對 3D 心臟影像的形態多樣性更有幫助。為避免 20GB GPU 的 OOM，roi 調為 96³、feature_size 32，並使用 checkpointing；同時放大訓練集到 40 筆（0006–0045），讓模型見到更多變異，預期泛化性優於早期設定。Ray 的單 trial 配置雖未做大規模超參數搜尋，但已保留完整 log/權重/評估，方便續跑或改參數。後續可嘗試：加入 cosine/warmup scheduler、開啟 AMP 以提升速度、在硬體允許時提高 roi，或增強強度/空間的 data augmentation。整體而言，現行流程可在單機重現並穩定產出最佳權重，對期末報告提交與競賽繳交具備可重複性與清晰的檔案結構。

## 使用的外部資源與參考文獻

Hatamizadeh, A., Nath, V., Tang, Y., Yang, D., Roth, H. R., & Xu, D. (2022). *Swin UNETR: Swin Transformers for semantic segmentation of brain tumors in MRI images*. In *Proceedings of the International MICCAI Brainlesion Workshop* (pp. 272–284). Springer.  

Cardoso, M. J., Li, W., Brown, R., Ma, N., Kerfoot, E., Wang, Y., … Glocker, B. (2022). *MONAI: An open-source framework for deep learning in healthcare*. arXiv preprint arXiv:2211.02701. 
