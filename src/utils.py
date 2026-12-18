"""Seed, vẽ biểu đồ, inference trên ảnh/video, lưu & đọc checkpoint."""
import json as pyjson
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import draw_bounding_boxes
from tqdm.auto import tqdm

from . import config


def set_seed(seed: int = None):
    seed = seed or config.SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_sample_grid(dataset, class_names, n_samples=8, out_path=None, seed=None):
    """Hiển thị lưới ảnh mẫu cùng bounding box ground-truth đã chuẩn hóa."""
    rng = random.Random(seed)
    sample_indices = rng.sample(range(len(dataset)), k=min(n_samples, len(dataset)))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, idx in zip(axes.flat, sample_indices):
        img, target = dataset[idx]
        img_uint8 = (img * 255).to(torch.uint8)

        n_objects = len(target["boxes"])
        labels_text = [class_names[l] for l in target["labels"]]
        if n_objects > 0:
            drawn = draw_bounding_boxes(img_uint8, target["boxes"], labels=labels_text,
                                         colors="lime", width=3)
        else:
            drawn = img_uint8

        ax.imshow(drawn.permute(1, 2, 0))
        ax.set_title(f"Ảnh #{idx} - {n_objects} đối tượng", fontsize=9)
        ax.axis("off")

    fig.suptitle("Một số ảnh mẫu và bounding box (ground-truth) sau khi chuẩn hóa annotation", y=1.02)
    fig.tight_layout()
    out_path = out_path or (config.FIGURE_DIR / "sample_images_grid.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_history(history, model_name, out_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"])
    axes[0].set_title(f"{model_name} - Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(history["val_map"], label="mAP@[.5:.95]")
    axes[1].plot(history["val_map_50"], label="mAP@0.5")
    axes[1].set_title(f"{model_name} - Validation mAP")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    out_path = out_path or (config.FIGURE_DIR / f"{model_name}_history.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_checkpoint(model, history, model_name, ckpt_dir=None):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else config.CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{model_name}.pt")
    with open(ckpt_dir / f"{model_name}_history.json", "w") as f:
        pyjson.dump(history, f)
    print("Đã lưu checkpoint tại", (ckpt_dir).resolve())


def load_checkpoint(model, model_name, ckpt_dir=None, map_location=None):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else config.CHECKPOINT_DIR
    state_dict = torch.load(ckpt_dir / f"{model_name}.pt", map_location=map_location)
    model.load_state_dict(state_dict)
    return model


@torch.no_grad()
def run_inference_on_image(model, image_path, class_names, device, score_thr=None):
    score_thr = score_thr if score_thr is not None else config.SCORE_THRESHOLD

    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    model.eval()
    pred = model([img_tensor.to(device)])[0]

    keep = pred["scores"].cpu() >= score_thr
    boxes = pred["boxes"].cpu()[keep]
    labels = pred["labels"].cpu()[keep]
    scores = pred["scores"].cpu()[keep]

    label_text = [f"{class_names[l]}: {s:.2f}" for l, s in zip(labels, scores)]
    img_uint8 = (img_tensor * 255).to(torch.uint8)
    drawn = draw_bounding_boxes(img_uint8, boxes, labels=label_text, colors="red", width=3)
    return drawn.permute(1, 2, 0).numpy()


@torch.no_grad()
def run_inference_on_video(model, video_path, class_names, device, output_path="outputs/figures/output_detected.mp4",
                            score_thr=None, frame_stride=1):
    """Đọc từng frame bằng OpenCV, chạy inference, vẽ box + nhãn + confidence, ghi ra video kết quả.
    frame_stride > 1 để bỏ qua bớt frame, tăng tốc nếu video dài (frame ở giữa dùng lại kết quả gần nhất).
    """
    score_thr = score_thr if score_thr is not None else config.SCORE_THRESHOLD

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    model.eval()
    frame_idx = 0
    last_boxes, last_labels, last_scores = [], [], []

    pbar = tqdm(desc="Xử lý video")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
            pred = model([img_tensor])[0]
            keep = pred["scores"].cpu() >= score_thr
            last_boxes = pred["boxes"].cpu()[keep].tolist()
            last_labels = pred["labels"].cpu()[keep].tolist()
            last_scores = pred["scores"].cpu()[keep].tolist()

        for box, label, score in zip(last_boxes, last_labels, last_scores):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            text = f"{class_names[label]}: {score:.2f}"
            cv2.putText(frame, text, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        writer.write(frame)
        frame_idx += 1
        pbar.update(1)

    cap.release()
    writer.release()
    pbar.close()
    print("Đã lưu video kết quả tại:", output_path)
