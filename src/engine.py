"""Vòng lặp train/eval/predict cho bài toán Object Detection."""
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm

from . import config


def train_one_epoch(model, loader, optimizer, device):
    """Model detection của torchvision, khi ở chế độ train() và được truyền (images, targets),
    tự trả về dict các loss thành phần. Tổng các loss này được dùng để backpropagate.
    """
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        del images, targets, loss_dict, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return total_loss / len(loader)


@torch.no_grad()
def compute_iou(box_a, box_b) -> float:
    """IoU giữa 2 box dạng [x1, y1, x2, y2]."""
    xa1, ya1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xa2, ya2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, metric, device):
    model.eval()
    metric.reset()
    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)

        preds_cpu = [{k: v.cpu() for k, v in p.items()} for p in preds]
        targets_cpu = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds_cpu, targets_cpu)

    return metric.compute()


def fit(model, train_loader, val_loader, device, epochs=None, lr=None):
    """Huấn luyện model + đánh giá mAP (COCO-style) mỗi epoch qua torchmetrics."""
    epochs = epochs or config.EPOCHS
    lr = lr or config.LR

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA)
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)

    history = {"train_loss": [], "val_map": [], "val_map_50": []}
    progress = tqdm(range(1, epochs + 1), desc="Epochs")
    for _ in progress:
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, metric, device)

        history["train_loss"].append(train_loss)
        history["val_map"].append(val_metrics["map"].item())
        history["val_map_50"].append(val_metrics["map_50"].item())
        progress.set_postfix(
            train_loss=f"{train_loss:.4f}",
            mAP=f"{val_metrics['map'].item():.4f}",
            mAP50=f"{val_metrics['map_50'].item():.4f}",
        )
    return history


@torch.no_grad()
def precision_recall_at_iou(model, loader, device, iou_thr=None, score_thr=None):
    """Tính precision/recall thủ công tại 1 ngưỡng IoU + 1 ngưỡng confidence,
    để đối chiếu với mAP.
    """
    iou_thr = iou_thr if iou_thr is not None else config.IOU_THRESHOLD
    score_thr = score_thr if score_thr is not None else config.SCORE_THRESHOLD

    model.eval()
    tp, fp, fn = 0, 0, 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        for pred, target in zip(preds, targets):
            keep = pred["scores"].cpu() >= score_thr
            pred_boxes = pred["boxes"].cpu()[keep]
            gt_boxes = target["boxes"]
            matched_gt = set()
            for pb in pred_boxes:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    iou = compute_iou(pb.tolist(), gb.tolist())
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= iou_thr:
                    tp += 1
                    matched_gt.add(best_j)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall
