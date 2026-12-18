# Object Detection: Faster R-CNN & RetinaNet

Phát hiện đối tượng trong ảnh (Object Detection) bằng cách fine-tune hai kiến trúc detector phổ biến trong `torchvision.models.detection`: **Faster R-CNN** (two-stage) và **RetinaNet** (one-stage, anchor-based với Focal Loss), backbone ResNet-50 + FPN pretrained trên COCO. Đánh giá qua IoU, Precision-Recall, mAP (COCO-style, dùng `torchmetrics`). Có demo trực tiếp trên ảnh và video.

## Cấu trúc thư mục

```
BTL-Object-Detection/
├── main.py                          # CLI: train + evaluate 1 model (fasterrcnn/retinanet), lưu kết quả vào outputs/
├── requirements.txt
├── notebooks/
│   └── Object_Detection_FasterRCNN_RetinaNet.ipynb   # Notebook đầy đủ: dữ liệu, model, train, đánh giá, demo ảnh/video, chạy trực tiếp trên Google Colab
├── src/
│   ├── config.py       # đường dẫn, hằng số, hyperparameter mặc định
│   ├── data.py          # PennFudanDataset, CocoDetectionDataset, augmentation, dataloader
│   ├── models.py          # build_faster_rcnn, build_retinanet, get_model
│   ├── engine.py            # train_one_epoch, evaluate (mAP), precision_recall_at_iou, fit
│   └── utils.py               # seed, vẽ biểu đồ, inference trên ảnh/video, lưu/đọc checkpoint
├── data/                    # dữ liệu (PennFudanPed demo hoặc COCO-format của bạn, gitignored)
└── outputs/
    ├── checkpoints/          # trọng số mô hình đã train (.pt) + lịch sử huấn luyện (.json)
    ├── figures/               # biểu đồ loss/mAP, ảnh mẫu, ảnh/video demo (.png/.mp4)
    └── logs/                   # báo cáo đánh giá tổng hợp (.json)
```

## Cách chạy

### Cách 1: Google Colab (khuyến nghị cho việc chạy nhanh, có GPU miễn phí)
Mở Google Colab, chọn **File > Upload notebook**, tải lên `notebooks/Object_Detection_FasterRCNN_RetinaNet.ipynb`.
Vào **Runtime > Change runtime type**, chọn GPU.
Chạy tuần tự từ cell đầu tiên đến cuối (**Runtime > Run all**). Sau bước cài dependencies, nhớ **Runtime > Restart session** một lần rồi chạy lại từ đầu (notebook có nhắc). Notebook mặc định dùng bộ dữ liệu **PennFudan Pedestrian** (tải tự động), không cần clone repo.

### Cách 2: Local với Jupyter Notebook
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/Object_Detection_FasterRCNN_RetinaNet.ipynb
```

### Cách 3: Chạy bằng CLI (script, không cần notebook)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py --model fasterrcnn --epochs 10
python main.py --model retinanet --epochs 10
```

Dùng dữ liệu COCO-format của riêng bạn thay vì PennFudan demo:
```bash
python main.py --model fasterrcnn --epochs 10 \
    --coco-images data/images --coco-ann data/annotations.json
```

Chạy demo inference trên 1 ảnh ngay sau khi train:
```bash
python main.py --model fasterrcnn --epochs 10 \
    --demo-image data/PennFudanPed/PNGImages/FudanPed00001.png
```

Kết quả (checkpoint, biểu đồ, log) được lưu vào `outputs/`.

## Dữ liệu

- **Demo mặc định — PennFudan Pedestrian**: 170 ảnh, 1 lớp đối tượng "person", có sẵn mask/box annotation, tải tự động.
- **Dữ liệu COCO-format của riêng bạn**: dùng `CocoDetectionDataset` trong `src/data.py`. Bước chuẩn hóa annotation gồm:
  1. Đổi bbox COCO `[x, y, w, h]` → `[x1, y1, x2, y2]` (định dạng `torchvision.models.detection` yêu cầu).
  2. Loại các bbox lỗi (width/height ≤ 0, tọa độ âm, vượt biên ảnh).
  3. Remap `category_id` gốc (có thể không liên tục) thành nhãn liên tục `1..num_classes` (0 dành cho background).

## Kỹ thuật áp dụng

- **Data Augmentation**: random horizontal flip, color jitter nhẹ (brightness/contrast/saturation) — dùng `torchvision.transforms.v2` để biến đổi đồng thời trên ảnh **và** bounding box; tránh xoay/crop trừ khi cập nhật box tương ứng.
- **Transfer learning**: backbone ResNet-50 + FPN pretrained trên COCO (80 lớp); chỉ fine-tune phần "đầu" (head) phân loại/dự đoán box cho khớp số lớp của bài toán.
- **Faster R-CNN**: two-stage — RPN đề xuất vùng, RoIAlign cắt vùng, classifier + Smooth L1 box regression.
- **RetinaNet**: one-stage — dự đoán trực tiếp trên mọi anchor, dùng **Focal Loss** để xử lý mất cân bằng background/object.
- **Đánh giá**: IoU, Precision/Recall thủ công tại 1 ngưỡng, **mAP** COCO-style (mAP@[.5:.95], mAP@0.5, mAP@0.75, AR@100, AP theo từng lớp) qua `torchmetrics.detection.mean_ap.MeanAveragePrecision`.

## Kiến trúc mô hình

| | Faster R-CNN | RetinaNet |
|---|---|---|
| Loại | Two-stage | One-stage |
| Cách hoạt động | RPN đề xuất vùng → RoIAlign → phân loại + tinh chỉnh box | Dự đoán trực tiếp trên mọi anchor của feature map |
| Loss đặc trưng | Cross-Entropy + Smooth L1 | **Focal Loss** |
| Ưu điểm | Thường chính xác hơn, đặc biệt với object nhỏ | Inference nhanh hơn, kiến trúc đơn giản hơn |
| Nhược điểm | Chậm hơn (2 giai đoạn) | Có thể kém chính xác hơn với object nhỏ/chồng lấn |

## Demo

- **Trên ảnh**: `utils.run_inference_on_image` — vẽ bounding box + nhãn + confidence score.
- **Trên video**: `utils.run_inference_on_video` — xử lý từng frame bằng OpenCV, hỗ trợ `frame_stride` để tăng tốc video dài. Notebook có sẵn ô upload video trực tiếp trên Colab và phát lại video kết quả ngay trong notebook.

## Lưu ý khi huấn luyện

- `BATCH_SIZE` mặc định là 2 (giảm xuống 1 nếu hết RAM/VRAM) vì các model detection tốn nhiều bộ nhớ hơn classification thông thường.
- Notebook lưu checkpoint + lịch sử huấn luyện lên Google Drive (`MyDrive/BTL_ObjectDetection_checkpoints/`) khi chạy trên Colab, để các lần chạy sau (đánh giá thêm/demo) không cần train lại từ đầu.
