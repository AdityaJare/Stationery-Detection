# Real-time stationery detection with YOLOv8

I photographed four everyday objects, labeled them in Roboflow and fine-tuned **YOLOv8n** to detect them together. The [training and inference notebook](main.ipynb) also runs the detector on a live webcam feed and saves annotated video with OpenCV.

## Example prediction

<img src="assets/prediction.png" alt="YOLOv8n detects a pen on a yellow folder, a sharpener on a keyboard, an eraser and a pencil beside the laptop." width="520">

The model found all four objects in this photo. The numbers beside the boxes are **confidence scores for individual detections**. Performance across the test set is reported separately below.

| Pen | Eraser | Pencil | Sharpener |
| ---: | ---: | ---: | ---: |
| 0.96 | 0.93 | 0.90 | 0.90 |

## Building the dataset

I collected **99 photos** and annotated **169 objects** in Roboflow. I drew bounding boxes manually, used AI-assisted labeling for the rest and reviewed the annotations. I split the original photos before augmenting the training set.

| Split | Original photos | Images after augmentation |
| --- | ---: | ---: |
| Training | 69 | 207 |
| Validation | 20 | 20 |
| Test | 10 | 10 |
| **Total** | **99** | **237** |

I resized each photo to 640 × 640 pixels with padding to preserve its aspect ratio. I applied horizontal and vertical flips, rotations up to 15°, brightness changes up to 20% and blur up to 1.6 pixels to the training images only.

## Training and evaluation

I fine-tuned pretrained YOLOv8n weights for **50 epochs** with a batch size of **8** on an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB of VRAM. I used the best validation checkpoint for the final test and webcam demo.

The held-out test set contained **15 objects in 10 images**.

| Class | Objects | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **15** | **88.2%** | **90.4%** | **98.8%** | **67.7%** |
| Eraser | 6 | 87.9% | 100% | 100% | 80.7% |
| Pen | 4 | 83.0% | 75.0% | 95.0% | 77.1% |
| Pencil | 2 | 100% | 86.7% | 100% | 31.9% |
| Sharpener | 3 | 81.9% | 100% | 100% | 81.1% |

**What I learned.** Pencil detections scored well when a box needed only 50% overlap with the labeled box. The score dropped to 31.9% when averaged across stricter overlap thresholds. With only two pencils in the test set, I need more examples to understand how consistently the detector places boxes around thin objects.

## Run the project

I used Python 3.12, PyTorch, Ultralytics, OpenCV and pandas. The notebook selects CUDA when available and otherwise uses the CPU.

### 1. Install dependencies

From the project folder, run the following commands in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open [main.ipynb](main.ipynb) in VS Code and select the Python interpreter in `.venv` as the notebook kernel.

### 2. Train and evaluate

Download [version 1 of the dataset from Roboflow](https://universe.roboflow.com/aditya-jare/stationery-detection-zqlzs/dataset/1) in YOLOv8 format if you have access. Extract it into `dataset/` so that `dataset/data.yaml`, `dataset/train/`, `dataset/valid/` and `dataset/test/` are present. Each split should contain `images/` and `labels/`.

Run the notebook from the first cell through the test evaluation cell. The first training run may download the pretrained `yolov8n.pt` weights. The notebook expects the training log and fine-tuned checkpoint at these paths.

- `runs/detect/stationery_v2/results.csv`
- `runs/detect/stationery_v2/weights/best.pt`

If Ultralytics creates a different run folder, update the paths in the results, evaluation and webcam cells.

### 3. Test on a webcam

Run the webcam cell on a desktop with a camera. It opens camera 0, draws a box and class name for each detection and records the preview to `stationery_detection2.mp4`. Press **q** in the preview window to stop. Rename any previous recording first if you want to keep it.

The dataset, training runs and model weights are excluded from Git. If you already have the fine-tuned `best.pt`, place it at the checkpoint path above and run the import, device and webcam cells. The base `yolov8n.pt` weights alone do not contain the four custom classes.

## Next experiment

I saw less reliable detections during nighttime webcam testing. To check how much lighting matters, I plan to record the same objects in daylight and low light while keeping camera position, object placement and confidence threshold fixed. I will compare missed detections and false positives for each class.
