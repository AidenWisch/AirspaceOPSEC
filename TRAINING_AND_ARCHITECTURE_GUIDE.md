# AirspaceOPSEC: Evolution from MobileNetV3 to 4K Real-Time Tiny-Drone Detection on Raspberry Pi 5

*What we built, what we learned, and step-by-step instructions to retrain and export the model on the university JupyterHub GPU cluster.*

> **Handoff.** Mackler owns training on the cluster (Sections 3 and 5). Aiden owns inference and the Pi 5 hardware (Section 4): send the exported NCNN zip and Aiden runs it on the Pi and the test clips. Test results and their caveats are in `tests/REPORT.md`; read Sections 2 and 5 of it before choosing settings.
>
> **TL;DR for the cluster run:** download `airspace-yolo-crop416.zip` from release `dataset-v1`, train YOLO26n at `imgsz=416`, 80 epochs, batch 64, **`cls_pw=0.0`**, export to NCNN. That reproduces our current best model; anything you change from there is a new experiment.

---

## 1. Executive Summary & Evolution of the System

The original project proposal fine-tuned a stock torchvision `ssdlite320_mobilenet_v3_large` detector on the Kaggle Skyborne Objects dataset (4 classes: `Airplane`, `Bird`, `Drone`, `Hellicopter`) for deployment on a Raspberry Pi 5 (8 GB, CPU-only) with a webcam.

While that baseline reached **0.706 mAP@0.5** on Kaggle close-up photos, real-world sky testing exposed a severe gap: distant aircraft and consumer drones (like a DJI Mavic Air in 4K backyard footage) occupy only **10–30 pixels** out of a `3840×2160` frame. Downscaling the whole frame to `320×320` or `640×640` crushed a 10×9 px drone to **1.7×2.7 px**, resulting in **0% recall**.

Over four stages, recall on a 10×9 px Mavic Air in a 4K backyard clip went from 0 to 41/53 (77%, IoU ≥ 0.3), at 10.8 FPS on the Pi 5 CPU. Caveat: that clip is from the same flight as some training clips (see `tests/REPORT.md` §2).

### Progression Across Experiments

| Stage / Run | Architecture & Key Advance | Kaggle Test `mAP` / `@.5` / `small` | Held-Out Oshkosh 1080p `<48` / `48–160` / `>160` px | Held-Out 4K Backyard Mavic Air (`10×9 px`) / Plane (`25×21 px`) | Pi 5 CPU Latency / FPS |
|---|---|---:|---:|---:|---:|
| **0. Baseline** (`baseline_4060`) | Stock `SSDLite320-MobileNetV3-Large`, `min_ratio=0.2` | 0.383 / 0.706 / 0.188 | 0/77 · 0/146 · 220/481 | — | 36–39 ms (~26 FPS) |
| **1. Anchors + Res + Aug** (`zoomout_512`) | `min_ratio=0.05`, 512×512, full-LR unfreeze, 4× SSD `RandomZoomOut` | 0.472 / 0.862 / 0.335 | 0/77 · 17/146 · 203/481 | — | ~103 ms (9.7 FPS) |
| **2. SAM 3 Self-Train** (`tv_zoomout_512`) | +1,922 SAM 3 pseudo-labeled TV frames (strict Oshkosh holdout `≥19020`) | 0.481 / 0.861 / 0.352 | 3/77 · 46/146 · 417/481 | Full frame: `0%` *(1:1 crop hits plane, mislabels drone as Airplane)* | ~98 ms ONNX (10 FPS) |
| **3. YOLO26n + NCNN** (`yolo26n_tv` / `960`) | Finer P3 stride-8 head + NCNN ARM64 NEON (`640` and `960` px) | **0.528 / 0.905 / 0.428** *(960: 0.533)* | **28/77 · 112/146 · 432/481** *(960 px)* | Full-frame 640: **0/53** Drone · **0/41** Plane · 2-stage 640: 33/53 Drone · 20/41 Plane | 60.6 ms @ 640 *(130 ms est. @ 960)* |
| **4. Two-Stage 4K + Native-Crop Retrain** (`yolo26n_crop416` + `pi_detect_4k.py`) | Stage-1 1080p sky search + Stage-2 native 1:1 `416×416` NCNN crops + balanced multi-source crop dataset + hard sky negatives | 0.516 / 0.894 / 0.406 *(Val: 0.899 @.5, 91.1% P)* | *(full-frame 416 not intended for 1080p single-pass)* | 41/53 (77%) Drone · 16/41 Plane @ `0.40`; 42/53 Drone · 28/41 Plane @ `0.25` (IoU ≥ 0.3) | ~23 ms per 416 pass; 10.8 FPS 2-stage, 8.7 FPS hybrid |

---

## 2. Key Technological Advances Over Stock MobileNetV3 Fine-Tuning

### 2.1 Fixing Anchor Geometry & Feature Stride for Small Objects
- **Problem in SSDLite-MobileNetV3:** The finest detection feature map is **stride 16** (`20×20` grid at 320 px), and stock `DefaultBoxGenerator(min_ratio=0.2)` produces a smallest anchor of **64 px**—more than double the Kaggle dataset's 29 px median object size.
- **Advance 1 (within SSDLite):** Dropping `min_ratio` to `0.05`, scaling input to `512×512`, keeping full cosine LR on backbone unfreeze (a 0.1× LR drop actually *hurt* `0.845 → 0.817`), and adding 4× `RandomZoomOut` boosted Kaggle `mAP_small` from **0.188 → 0.352** (+87%).
- **Advance 2 (architecture switch to YOLO26n):** Moving to `YOLO26n` (2.39M params, 2.29 GFLOPs @ 416 px) added a **P3 stride-8** detection grid with a `C3k2 + SPPF + C2PSA` neck and DFL/L1 box regression. Exported via **NCNN** (ARM64 NEON FP16), `YOLO26n` @ 640 ran in **60.6 ms** vs SSDLite 512 ONNX at **98 ms**—both more accurate *and* faster.
  - *Note on alternatives tested:* Adding a P2 stride-4 head (`yolo26n_p2_tv`) gave negligible gain for its cost; **RF-DETR-Nano** (DINOv2 ViT backbone) requires ~200–350 ms+ on Pi 5 CPU (<5 FPS) and was ruled out for real-time CPU edge deployment.

### 2.2 Solving the 4K Geometry Bottleneck via Two-Stage Decoupled Inference (`pi_detect_4k.py`)
With a 4K camera (Pixel 4K / Logitech MX Brio `3840×2160`, 90° FOV, $f \approx 2203\text{ px}$), a Mavic Air at 30–50 m spans only **10–16 pixels**.
- **Full-frame resize fails:** 4K → 640 px shrinks a 10×9 px drone to 1.7×2.7 px (invisible).
- **Brute-force SAHI tiling is too slow:** ~28 overlapping 640×640 tiles × 60 ms = **1.68 s/frame (0.6 FPS)** on Pi 5 CPU.
- **Our Two-Stage + Tracker Architecture (`pi_detect_4k.py`):**
  1. **Fast 1/2× Grayscale Decode (`10.1 ms` on Pi 5):** Because Pi 5 has no hardware MJPEG decoder (full 4K CPU decode = `36.5 ms`), using OpenCV's `cv2.IMREAD_REDUCED_GRAYSCALE_2` decodes 4K JPEG directly to `1920×1080` grayscale in `10.1 ms`.
  2. **Stage 1 — Full-FOV Sky Proposal (`~10–18 ms` on Pi 5):**
     - **Moving targets:** Running-background subtraction (`accumulateWeighted` + `absdiff`) with an activity-EMA map that suppresses persistently swaying tree branches.
     - **Hovering drones (zero motion):** Periodic morphological `MORPH_BLACKHAT` + `MORPH_TOPHAT` (15×15 elliptical kernel) pops dark silhouettes against bright sky and bright bodies against dark clouds.
     - **Brightness-invariant clutter suppression:** Computes local texture density (`boxFilter` over raw unmasked Black-Hat/Top-Hat) and dilates dense-clutter masks (winter trees, rooflines, antennas) so empty sky works reliably at dusk, overcast, or deep blue zenith without fragile brightness thresholds.
     - **Auto-pan fallback:** If >3% of pixels move globally (handheld camera pan), Stage 1 automatically relies on sky-contrast morphology instead of background subtraction.
  3. **Stage 2 — Native 1:1 `416×416` Crop Inference (`23.2 ms/crop` on Pi 5 NCNN):** Cuts up to Top-2 **zero-downscale `416×416` patches** directly from the 4K canvas (ensuring `np.ascontiguousarray` for `ncnn.Mat.from_pixels`) and maps boxes back into global 4K coordinates, plus 1 full-frame sweep every 20 frames for large close-up aircraft.
  4. **Stage 3 — Velocity-Aware 4K Tracker (`<1 ms`):** Predicts next position with smoothed `(vx, vy)` so fast tiny targets don't break tracks, requires `MIN_HITS ≥ 2` to suppress flicker, and outputs a score-weighted class majority vote.

### 2.3 Fixing SAM 3 Pseudo-Labeling at 4K (`label_sam3_4k.py`)
Early SAM 3 labeling (`label_sam3.py`) suffered from a systematic **~5 px up-left box shift** (catastrophic for IoU on 15 px targets) and mislabeled ~34% of tiny planes as `"Bird"`.
- **Root cause fixed:** Ultralytics' FP16 (`half=True`) NMS adds `cls * 7680` to box coordinates before NMS, causing FP16 mantissa truncation on small boxes. Switching to **FP32 (`half=False`)** and deriving tight bounding boxes directly from the upsampled binary segmentation masks eliminated the shift completely.
- **Fitting FP32 SAM 3 in 8 GB VRAM + 4K precision:** Running FP32 at `imgsz=1008` used 7.9/8.0 GB VRAM and spilled to system RAM. Running FP32 at **`imgsz=644`** uses only **3.6 GB VRAM** (zero spill, ~2.7 s/frame) and uses our Stage-1 sky-contrast proposal to feed **native 1:1 `644×644` 4K crops** into SAM 3 (preserving 8–12 px drones at full resolution) plus `--force-class Drone` for known drone-only flights.

### 2.4 Solving Dataset Domain & Scale Mismatch (`make_crop_data.py`)
Auditing the original pipeline revealed four severe data defects:
1. Kaggle `test` had **0/70** `<48 px` Drones (`train` had only 2.7%).
2. The first TV self-training dataset (`make_tv_data.py`) added 4,024 Airplanes and **0 Drones** (slashing Drone share `20.7% → 8.1%`) AND remapped `Bird`/`Drone → Airplane`, actively teaching the model that every tiny sky speck is an Airplane.
3. Kaggle contained **0% empty-sky background images**, causing false positives on clouds/trees.
4. Training on full-frame downscales did not match Stage-2 1:1 crop inference.

**Solution (`airspace-yolo-crop416` — 8,130 train / 203 val / 203 test):**
- Slices **1:1 native `416×416` jittered crops** around every labeled target (random center offset so the model never assumes dead-center; large close-ups expand proportionally so they aren't clipped).
- Removes the destructive `Bird`/`Drone → Airplane` remap.
- Combines **7 complementary sources** while keeping Kaggle `val`/`test` (`splits.json`), held-out Oshkosh (`≥19020`), and the 26.5 s 4K `backyard_mavic_plane_1` clip 100% isolated from training:

| Dataset Source | Train Images | Classes Contributed | Purpose |
|---|---:|---|---|
| **Kaggle Skyborne** (`train` + high-res 1:1 crops) | 2,032 | Airplane 416 · Bird 1,419 · Drone 898 · Hellicopter 339 | Original 4-class baseline |
| **Backyard 4K Mavic Air** (`backyard_mavic_1..3`, SAM 3 FP32) | +632 | Drone +632 | Exact 4K native-scale Mavic Air + winter treeline domain |
| **Halmstad / Svanström** (85% video-level split, 1 fps) | +2,370 | Airplane +549 · Bird +336 · Drone +927 · Hellicopter +558 | Peer-reviewed 4-class airport sky benchmark |
| **DUT Anti-UAV** (`train`) | +800 | Drone +800 | Diverse tiny RGB sky UAVs |
| **MAV-VID** (`train`, evenly strided) | +600 | Drone +600 | Diverse multirotor models & outdoor lighting |
| **1080p TV Planespotting** (capped, no remap) | +700 | Airplane +663 · Hellicopter +37 | Real webcam domain airplanes/helicopters without diluting drones |
| **Real-Sky Hard Negatives** (`window_sky_1` + empty backyard sky/trees) | +996 | Empty (`0` boxes) | Fewer cloud, building, antenna, and bare-tree false positives. Because `window_sky_1` is in training, it can't be used as an empty-sky test. |
| **Total Train** | **8,130** | **Airplane 1,628 · Bird 1,755 · Drone 3,857 · Hellicopter 934** | Balanced native-resolution crop training |

> **Class imbalance: we tested loss weighting, and it made things worse.** `Drone` (3,857 boxes) outnumbers `Airplane` (1,628), `Bird` (1,755) and `Hellicopter` (934). Ultralytics 8.4+ can weight the class loss with `cls_pw` (`w_c ∝ (1/N_c)^cls_pw`; 0.5 gives Drone ~0.67). We trained `cls_pw=0.5` against `0.0` on identical data and settings. Kaggle test barely moved (mAP 0.516 → 0.522, @.5 0.894 → 0.879), but on the 4K clips the weighted model called far more planes and birds "Drone" (backyard plane→Drone 1 → 10 of 41; Heathrow bird recall 28 → 0 of 118). **Use `cls_pw=0.0`.** Full numbers: `tests/REPORT.md` §5.

---

## 3. How to Retrain on the School Cluster (JupyterHub)

These instructions work on any university Slurm/JupyterHub GPU cluster (e.g., UWEC BOSE / Blugold Supercomputing Cluster).

### Step 1: Start a JupyterHub GPU Session
1. Log into your university **JupyterHub** portal.
2. Request a **GPU notebook server** with:
   - **GPU:** 1× NVIDIA GPU (V100 / A100 / L40S / RTX-class — 8 GB+ VRAM; training uses ~4 GB VRAM at batch 64)
   - **CPUs:** 4–8 cores (for DataLoader workers)
   - **RAM:** 16–32 GB
   - **Time limit:** 1–2 hours *(80 epochs at `416×416` took ~40 min on a laptop RTX 4060; an A100/V100 cluster GPU finishes in ~10–18 min)*
3. Open a **Terminal** in JupyterHub (`File → New → Terminal`) or run `!` commands in a new notebook.

### Step 2: Create the Python Environment & Jupyter Kernel
Run once in the JupyterHub Terminal (use your cluster's home or scratch directory, e.g. `$HOME/airspace` or `$SCRATCH/airspace`):

```bash
mkdir -p ~/airspace-cluster && cd ~/airspace-cluster

# Create and activate a dedicated venv (or conda env if your cluster uses module load anaconda/python)
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install PyTorch (CUDA) + Ultralytics YOLO26 + NCNN + evaluation tools
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "ultralytics>=8.4.216" ncnn opencv-python-headless torchmetrics pycocotools mcos-decoder ipykernel
# (mcos-decoder only matters for Option B: make_crop_data.py uses it to read Halmstad .mat labels)

# Register the venv so it shows up in JupyterHub's Kernel selector
python -m ipykernel install --user --name airspace-yolo --display-name "Python (AirspaceOPSEC YOLO26)"
```

Verify CUDA is visible:
```bash
python -c "import torch, ultralytics; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0), 'Ultralytics:', ultralytics.__version__)"
```

### Step 3: Upload & Configure the Dataset (`airspace-yolo-crop416`)

#### Option A — Pull `airspace-yolo-crop416.zip` Directly from GitHub Releases (Fastest)
Pull the dataset directly into JupyterHub with `curl` (no manual upload needed):

```bash
cd ~/airspace-cluster
mkdir -p data
curl -LO https://github.com/AidenWisch/AirspaceOPSEC/releases/download/dataset-v1/airspace-yolo-crop416.zip
unzip -q airspace-yolo-crop416.zip -d data/
```

**Important (Linux path fix):** Rewrite `data.yaml` so `path:` points to the Linux cluster folder (not the Windows `C:\Users\...` path):

```bash
cat << EOF > ~/airspace-cluster/data/airspace-yolo-crop416/data.yaml
path: $(realpath ~/airspace-cluster/data/airspace-yolo-crop416)
train: images/train
val: images/val
test: images/test
names:
  0: Airplane
  1: Bird
  2: Drone
  3: Hellicopter
EOF
```

#### Option B — Rebuilding the dataset from scratch on the cluster (e.g., for v2 1:1:1:1 class balance)
Stage the source datasets into `~/airspace-cluster/raw/` (`airspace-data/` from Kaggle + `extra-data/{halmstad,dut-anti-uav,mav-vid,det-fly}` + `tests/`), then run `make_crop_data.py` with Linux paths:

```bash
python make_crop_data.py \
  --kaggle ~/airspace-cluster/raw/airspace-data \
  --extra  ~/airspace-cluster/raw/extra-data \
  --out    ~/airspace-cluster/data/airspace-yolo-crop416-v2 \
  --crop 416 \
  --max-dut 400 --max-mavvid 300 --max-tv-crops 900 --neg-crops 1100
```

---

### Step 4: Train, Evaluate & Export in a JupyterHub Notebook
Create a new notebook in JupyterHub using kernel **`Python (AirspaceOPSEC YOLO26)`** and run these cells:

#### Cell 1 — Verify GPU & Dataset Class Balance
```python
from pathlib import Path
from collections import Counter
import torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

DATA_DIR = Path.home() / "airspace-cluster/data/airspace-yolo-crop416"
DATA_YAML = DATA_DIR / "data.yaml"
CLASSES = ["Airplane", "Bird", "Drone", "Hellicopter"]

for split in ("train", "val", "test"):
    lbls = list((DATA_DIR / "labels" / split).glob("*.txt"))
    counts = Counter()
    empty = 0
    for p in lbls:
        lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
        if not lines:
            empty += 1
        for l in lines:
            counts[CLASSES[int(l.split()[0])]] += 1
    print(f"{split:5s}: {len(lbls):5d} imgs ({empty:4d} empty negatives) | {dict(counts)}")
```

#### Cell 2 — Train `YOLO26n` at `416×416`
```python
from ultralytics import YOLO

RUN_NAME = "yolo26n_crop416_cluster"
PROJECT_DIR = str(Path.home() / "airspace-cluster/runs")

model = YOLO("yolo26n.pt")  # auto-downloads COCO-pretrained YOLO26n weights
results = model.train(
    data=str(DATA_YAML),
    imgsz=416,              # matches Pi 5 Stage-2 native 1:1 crop size (~23 ms/crop in NCNN)
    epochs=80,              # use 100 on fast cluster GPUs for slightly tighter convergence
    batch=64,               # ~4 GB VRAM; drop to 32 if VRAM < 8 GB
    workers=4,              # match allocated CPU cores in JupyterHub
    cache="ram",            # use "ram" if JupyterHub has >=24 GB RAM, else False
    cls_pw=0.0,             # keep 0.0: our 0.5 test raised false Drone alarms on 4K clips (tests/REPORT.md §5)
    seed=0,
    mosaic=1.0,
    close_mosaic=10,
    scale=0.5,
    fliplr=0.5,
    project=PROJECT_DIR,
    name=RUN_NAME,
    exist_ok=True,
)
```

> **Ablations worth running on the cluster:** `imgsz` 320 / 416 / 640, or `yolo26n.pt` vs `yolo26s.pt` (Aiden can measure Pi speed for each). `cls_pw` 0.0 vs 0.5 is already done (0.0 wins); 1.0 would be new. Kaggle test alone can mislead here: send the exported models over so they can be scored on the 4K clips too.

#### Cell 3 — Evaluate on Fixed Kaggle `val` & `test` Splits + Inspect Plots
```python
from IPython.display import Image, display

best_pt = Path(PROJECT_DIR) / RUN_NAME / "weights" / "best.pt"
best = YOLO(str(best_pt))

print("=== Kaggle VAL ===")
val_m = best.val(data=str(DATA_YAML), split="val", imgsz=416)

print("\n=== Kaggle TEST (fixed splits.json) ===")
test_m = best.val(data=str(DATA_YAML), split="test", imgsz=416)

# Display Ultralytics training curves & confusion matrix inline in Jupyter
for plot in ("results.png", "confusion_matrix_normalized.png", "PR_curve.png"):
    p = Path(PROJECT_DIR) / RUN_NAME / plot
    if p.exists():
        display(Image(filename=str(p), width=750))
```

#### Cell 4 — Export to NCNN (Raspberry Pi 5) & ONNX
```python
import shutil

# 1. NCNN export (best CPU runtime for Raspberry Pi 5 ARM64 NEON: ~23 ms per 416x416 pass)
ncnn_dir = Path(best.export(format="ncnn", imgsz=416))
print("Exported NCNN:", ncnn_dir)

# 2. Optional ONNX export (cross-platform baseline comparison)
onnx_path = best.export(format="onnx", imgsz=416, simplify=True)
print("Exported ONNX:", onnx_path)

# Zip the NCNN folder (~9 MB) for one-click download from JupyterHub
zip_out = Path(PROJECT_DIR) / f"{RUN_NAME}_ncnn"
shutil.make_archive(str(zip_out), "zip", str(ncnn_dir))
print("Download this from JupyterHub:", f"{zip_out}.zip")
```

---

## 4. Deploying the Cluster-Trained Model to Raspberry Pi 5

*Aiden handles this step. Send the `<RUN_NAME>_ncnn.zip`; the commands below are for reference.*

Once you download `<RUN_NAME>_ncnn.zip` from JupyterHub onto your Mac:

```bash
# 1. Unzip and push the NCNN model directory to the Pi 5
#    (Use aiden@100.102.200.123 over Tailscale, or aiden@169.254.10.2 over direct Ethernet)
unzip yolo26n_crop416_cluster_ncnn.zip -d yolo26n_crop416_cluster_ncnn
rsync -av -e "ssh -o HostKeyAlias=wischpi.local" \
  yolo26n_crop416_cluster_ncnn/ aiden@169.254.10.2:~/airspace/yolo/yolo26n_crop416_cluster_ncnn/

# 2. Benchmark on your held-out 4K Mavic Air + Plane clip (Pi 5 CPU)
ssh -o HostKeyAlias=wischpi.local aiden@169.254.10.2 \
  '~/airspace/.venv/bin/python ~/airspace/pi_detect_4k.py \
   ~/airspace/yolo/yolo26n_crop416_cluster_ncnn \
   --frames /tmp/b_plane_frames --top-k 2 --full-every 15 --conf 0.25 --save-frames 10 --out /tmp/eval_cluster'

# 3. Run live with Logitech MX Brio 4K webcam (blue USB 3.0 port + 5Gbps USB-C->A adapter + 27W PSU)
ssh -o HostKeyAlias=wischpi.local aiden@169.254.10.2 \
  '~/airspace/.venv/bin/python ~/airspace/pi_detect_4k.py \
   ~/airspace/yolo/yolo26n_crop416_cluster_ncnn \
   --cam 0 --top-k 2 --full-every 20 --conf 0.25 --seconds 300'
```

*(Verify USB 3.0 SuperSpeed with `lsusb -t` → should show `5000M`, not `480M`, and keep the MX Brio at native 90° FOV so the camera ISP does not digitally zoom/soften distant targets.)*

---

## 5. Dataset & Method References (For CS 426 Report)

1. **Kaggle Skyborne Objects Dataset:** Armin Ajdehnia, *Skyborne Objects Dataset* (2,037 images; Airplane, Bird, Drone, Helicopter), Kaggle: `arminajdehnia/skyborne-objects-dataset`.
2. **Halmstad Multi-Sensor Drone Dataset:** F. Svanström, F. Alonso-Fernandez, C. Englund, *"A Dataset for Multi-Sensor Drone Detection"*, *Data in Brief*, Vol. 39, 2021. GitHub: `DroneDetectionThesis/Drone-detection-dataset`.
3. **DUT Anti-UAV:** J. Zhao et al., *"The 2nd Anti-UAV Workshop & Challenge / DUT Anti-UAV"*, HuggingFace: `aegean-ai/dut-anti-uav`.
4. **MAV-VID:** A. Rodriguez-Ramos et al., *"MAV-VID: Multirotor Aerial Vehicle Video Dataset"* (CC-BY-4.0), HuggingFace: `guaguarobotics/mav-vid`.
5. **Det-Fly (optional v2 addition):** Y. Zheng et al., *"Air-to-Air Visual Detection of Micro-UAVs: An Experimental Evaluation of Deep Learning"*, *IEEE RA-L*, 2021 (`tranvannha/det-fly`).
6. **MVA2023 SOD4SB (optional v2 addition for 4K tiny birds):** Y. Kondo et al., *"MVA2023 Small Object Detection Challenge for Spotting Birds"*, arXiv:2307.09143.
7. **Segment Anything Model 3 (SAM 3) & YOLO26 / NCNN:** Ultralytics (`ultralytics==8.4.216`) + Tencent NCNN (`ncnn==1.0.20261020`) for ARM64 NEON edge CPU inference.
