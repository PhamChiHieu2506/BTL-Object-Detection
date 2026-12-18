"""Định nghĩa Faster R-CNN và RetinaNet (fine-tune từ backbone ResNet-50 + FPN pretrained trên COCO)."""
from functools import partial

import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead


def build_faster_rcnn(num_classes: int, pretrained: bool = True):
    """
    Xây dựng model Faster R-CNN (backbone ResNet-50 + FPN), fine-tune cho num_classes lớp.

    Faster R-CNN là kiến trúc 2 giai đoạn:
      1) Backbone (ResNet-50 + FPN) trích xuất đặc trưng nhiều tỷ lệ (multi-scale).
      2) RPN (Region Proposal Network) đề xuất các vùng có thể chứa object.
      3) RoIAlign cắt đặc trưng tại từng vùng đề xuất -> đưa vào box_predictor
         để: (a) phân loại vùng đó thuộc lớp nào, (b) tinh chỉnh lại tọa độ box.

    Ta chỉ thay box_predictor (bước 3), giữ nguyên backbone + RPN đã pretrained trên COCO.
    """
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def build_retinanet(num_classes: int, pretrained: bool = True):
    """
    Xây dựng model RetinaNet (backbone ResNet-50 + FPN), fine-tune cho num_classes lớp.

    RetinaNet là kiến trúc 1 giai đoạn (one-stage), dự đoán trực tiếp trên mọi vị trí
    của feature map thông qua một tập "anchor". Điểm khác biệt lớn nhất so với Faster R-CNN
    là dùng Focal Loss để xử lý mất cân bằng giữa số lượng anchor "background" (rất nhiều)
    và anchor chứa object thật (rất ít).

    Ta chỉ thay classification_head, giữ nguyên regression_head và backbone đã pretrained.
    """
    weights = torchvision.models.detection.RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(weights=weights)

    num_anchors = model.head.classification_head.num_anchors
    in_channels = model.backbone.out_channels

    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=partial(nn.GroupNorm, 32),
    )
    return model


def get_model(model_name: str, num_classes: int, pretrained: bool = True):
    """Chọn model theo tên ('fasterrcnn' hoặc 'retinanet')."""
    if model_name == "fasterrcnn":
        return build_faster_rcnn(num_classes, pretrained=pretrained)
    elif model_name == "retinanet":
        return build_retinanet(num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"model_name phải là 'fasterrcnn' hoặc 'retinanet', nhận được: {model_name}")


def count_parameters(model) -> dict:
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": n_total, "trainable": n_trainable}
