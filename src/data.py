"""Dataset + augmentation cho bài toán Object Detection (PennFudan & COCO-format)."""
import json as pyjson
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.transforms import v2 as T

from . import config


def download_penn_fudan() -> None:
    """Tải và giải nén bộ dữ liệu demo PennFudan Pedestrian nếu chưa có."""
    if config.PENN_FUDAN_DIR.exists():
        print("PennFudanPed đã tồn tại, bỏ qua tải lại.")
        return
    config.DATA_DIR.mkdir(exist_ok=True)
    zip_path = config.DATA_DIR / "PennFudanPed.zip"
    torch.hub.download_url_to_file(config.PENN_FUDAN_URL, str(zip_path))
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(config.DATA_DIR)
    print("Đã tải và giải nén PennFudanPed.")


class PennFudanDataset(Dataset):
    """Đọc ảnh + mask của PennFudanPed và chuẩn hóa thành box [x1,y1,x2,y2] + label."""

    def __init__(self, root, transforms=None):
        self.root = Path(root)
        self.transforms = transforms
        self.imgs = sorted((self.root / "PNGImages").glob("*.png"))
        self.masks = sorted((self.root / "PedMasks").glob("*.png"))

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        mask_path = self.masks[idx]

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        obj_ids = np.unique(mask)
        obj_ids = obj_ids[1:]  # bỏ id=0 (background)

        boxes, labels = [], []
        for obj_id in obj_ids:
            ys, xs = np.where(mask == obj_id)
            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()
            # chuẩn hóa: loại box suy biến (diện tích = 0)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(1)  # 1 = "person"

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if len(boxes) else torch.zeros(0)
        iscrowd = torch.zeros((len(labels),), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": iscrowd,
        }

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        return img, target

    def __len__(self):
        return len(self.imgs)


class CocoDetectionDataset(Dataset):
    """Dataset detection tổng quát cho dữ liệu annotation dạng COCO JSON.

    Bước chuẩn hóa annotation:
      1. Đổi bbox COCO [x, y, w, h] -> [x1, y1, x2, y2].
      2. Loại các bbox lỗi (width/height <= 0, tọa độ âm, vượt biên ảnh).
      3. Remap category_id gốc (có thể không liên tục) thành nhãn liên tục 1..num_classes
         (0 dành cho background).
    """

    def __init__(self, images_dir, ann_file, transforms=None):
        self.images_dir = Path(images_dir)
        self.transforms = transforms

        with open(ann_file, "r", encoding="utf-8") as f:
            coco = pyjson.load(f)

        cat_ids = sorted(c["id"] for c in coco["categories"])
        self.catid_to_label = {cid: i + 1 for i, cid in enumerate(cat_ids)}
        self.class_names = ["__background__"] + [
            c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])
        ]

        anns_by_image = {}
        for ann in coco["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)

        self.samples = []
        for img_info in coco["images"]:
            img_w, img_h = img_info["width"], img_info["height"]
            boxes, labels, areas, iscrowd = [], [], [], []
            for ann in anns_by_image.get(img_info["id"], []):
                x, y, w, h = ann["bbox"]
                x1, y1, x2, y2 = x, y, x + w, y + h
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(self.catid_to_label[ann["category_id"]])
                areas.append((x2 - x1) * (y2 - y1))
                iscrowd.append(ann.get("iscrowd", 0))

            if len(boxes) == 0:
                continue  # bỏ qua ảnh không có object hợp lệ

            self.samples.append({
                "file_name": img_info["file_name"],
                "image_id": img_info["id"],
                "boxes": boxes,
                "labels": labels,
                "areas": areas,
                "iscrowd": iscrowd,
            })

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = cv2.imread(str(self.images_dir / s["file_name"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        target = {
            "boxes": torch.as_tensor(s["boxes"], dtype=torch.float32),
            "labels": torch.as_tensor(s["labels"], dtype=torch.int64),
            "image_id": torch.tensor([s["image_id"]]),
            "area": torch.as_tensor(s["areas"], dtype=torch.float32),
            "iscrowd": torch.as_tensor(s["iscrowd"], dtype=torch.int64),
        }
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        return img, target

    def __len__(self):
        return len(self.samples)


def get_transform(train: bool):
    """Augmentation áp dụng đồng thời lên ảnh và bounding box.

    Chỉ dùng lật ngang + đổi màu nhẹ (tránh xoay/crop vì cần cập nhật box tương ứng).
    """
    transforms = []
    if train:
        transforms.append(T.RandomHorizontalFlip(p=0.5))
        transforms.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    transforms.append(T.ToDtype(torch.float32, scale=False))
    return T.Compose(transforms)


def collate_fn(batch):
    return tuple(zip(*batch))


def build_penn_fudan_loaders(batch_size: int = None, val_split: float = None, seed: int = None):
    """Tải PennFudan (nếu cần) và trả về (train_loader, val_loader)."""
    batch_size = batch_size or config.BATCH_SIZE
    val_split = val_split if val_split is not None else config.VAL_SPLIT
    seed = seed or config.SEED

    download_penn_fudan()

    full_dataset_train = PennFudanDataset(config.PENN_FUDAN_DIR, transforms=get_transform(train=True))
    full_dataset_eval = PennFudanDataset(config.PENN_FUDAN_DIR, transforms=get_transform(train=False))

    n_val = int(len(full_dataset_train) * val_split)
    n_train = len(full_dataset_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_idx, val_idx = random_split(range(len(full_dataset_train)), [n_train, n_val], generator=generator)

    train_set = Subset(full_dataset_train, train_idx.indices)
    val_set = Subset(full_dataset_eval, val_idx.indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    return train_loader, val_loader, full_dataset_eval, val_idx.indices


def build_coco_loaders(images_dir, ann_file, batch_size: int = None, val_split: float = None, seed: int = None):
    """Xây dựng loader từ dữ liệu COCO-format của riêng bạn."""
    batch_size = batch_size or config.BATCH_SIZE
    val_split = val_split if val_split is not None else config.VAL_SPLIT
    seed = seed or config.SEED

    full_dataset_train = CocoDetectionDataset(images_dir, ann_file, transforms=get_transform(train=True))
    full_dataset_eval = CocoDetectionDataset(images_dir, ann_file, transforms=get_transform(train=False))

    n_val = int(len(full_dataset_train) * val_split)
    n_train = len(full_dataset_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_idx, val_idx = random_split(range(len(full_dataset_train)), [n_train, n_val], generator=generator)

    train_set = Subset(full_dataset_train, train_idx.indices)
    val_set = Subset(full_dataset_eval, val_idx.indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=0)

    return train_loader, val_loader, full_dataset_eval, val_idx.indices
