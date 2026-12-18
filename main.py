"""CLI: train + evaluate Faster R-CNN hoặc RetinaNet, lưu kết quả vào outputs/.

Ví dụ:
    python main.py --model fasterrcnn --epochs 10
    python main.py --model retinanet --epochs 10 --batch-size 4
    python main.py --model fasterrcnn --epochs 10 \
        --coco-images data/images --coco-ann data/annotations.json
    python main.py --model fasterrcnn --demo-image data/PennFudanPed/PNGImages/FudanPed00001.png
"""
import argparse

from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src import config, data, engine, models, utils


def parse_args():
    parser = argparse.ArgumentParser(description="Train/evaluate Faster R-CNN hoặc RetinaNet.")
    parser.add_argument("--model", choices=["fasterrcnn", "retinanet"], default=config.MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--val-split", type=float, default=config.VAL_SPLIT)
    parser.add_argument("--score-thr", type=float, default=config.SCORE_THRESHOLD)
    parser.add_argument("--iou-thr", type=float, default=config.IOU_THRESHOLD)
    parser.add_argument("--seed", type=int, default=config.SEED)

    # Dữ liệu COCO-format tùy chọn (mặc định dùng PennFudan demo)
    parser.add_argument("--coco-images", type=str, default=None, help="Thư mục ảnh COCO-format")
    parser.add_argument("--coco-ann", type=str, default=None, help="File annotation COCO JSON")

    # Demo inference trên 1 ảnh sau khi train (tùy chọn)
    parser.add_argument("--demo-image", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()
    utils.set_seed(args.seed)
    device = utils.get_device()
    print("Sử dụng thiết bị:", device)

    # --- 1. Dữ liệu ---
    if args.coco_images and args.coco_ann:
        train_loader, val_loader, eval_dataset, val_indices = data.build_coco_loaders(
            args.coco_images, args.coco_ann,
            batch_size=args.batch_size, val_split=args.val_split, seed=args.seed,
        )
        class_names = eval_dataset.class_names
    else:
        train_loader, val_loader, eval_dataset, val_indices = data.build_penn_fudan_loaders(
            batch_size=args.batch_size, val_split=args.val_split, seed=args.seed,
        )
        class_names = config.CLASS_NAMES
    num_classes = len(class_names)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Số lớp: {num_classes}")

    utils.plot_sample_grid(eval_dataset, class_names, n_samples=8, seed=args.seed)

    # --- 2. Model ---
    model = models.get_model(args.model, num_classes, pretrained=True).to(device)
    param_counts = models.count_parameters(model)
    print(f"Model: {args.model} | Tổng tham số: {param_counts['total']:,} "
          f"| Tham số train được: {param_counts['trainable']:,}")

    # --- 3. Huấn luyện ---
    history = engine.fit(model, train_loader, val_loader, device, epochs=args.epochs, lr=args.lr)
    utils.plot_training_history(history, args.model)

    # --- 4. Đánh giá chi tiết: mAP + Precision/Recall ---
    final_metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    final_results = engine.evaluate(model, val_loader, final_metric, device)

    print("=== Kết quả đánh giá trên tập validation ===")
    print(f"mAP@[.5:.95] : {final_results['map'].item():.4f}")
    print(f"mAP@0.5      : {final_results['map_50'].item():.4f}")
    print(f"mAP@0.75     : {final_results['map_75'].item():.4f}")
    print(f"AR@100       : {final_results['mar_100'].item():.4f}")

    if "map_per_class" in final_results and final_results["map_per_class"].dim() > 0:
        for cls_idx, ap in enumerate(final_results["map_per_class"]):
            cls_name = class_names[cls_idx + 1] if cls_idx + 1 < len(class_names) else str(cls_idx)
            print(f"  AP[{cls_name}] = {ap.item():.4f}")

    precision, recall = engine.precision_recall_at_iou(
        model, val_loader, device, iou_thr=args.iou_thr, score_thr=args.score_thr,
    )
    print(f"Precision (IoU>={args.iou_thr}, score>={args.score_thr}): {precision:.4f}")
    print(f"Recall    (IoU>={args.iou_thr}, score>={args.score_thr}): {recall:.4f}")

    # --- 5. Lưu log tổng hợp ---
    log_path = config.LOG_DIR / f"{args.model}_report.json"
    import json
    with open(log_path, "w") as f:
        json.dump({
            "model": args.model,
            "history": history,
            "map": final_results["map"].item(),
            "map_50": final_results["map_50"].item(),
            "map_75": final_results["map_75"].item(),
            "mar_100": final_results["mar_100"].item(),
            "precision": precision,
            "recall": recall,
        }, f, indent=2)
    print("Đã lưu báo cáo tại", log_path)

    # --- 6. Lưu checkpoint ---
    utils.save_checkpoint(model, history, args.model)

    # --- 7. Demo trên 1 ảnh (tùy chọn) ---
    if args.demo_image:
        result = utils.run_inference_on_image(model, args.demo_image, class_names, device,
                                               score_thr=args.score_thr)
        out_path = config.FIGURE_DIR / f"{args.model}_demo_inference.png"
        import matplotlib.pyplot as plt
        plt.imsave(out_path, result)
        print("Đã lưu ảnh demo tại", out_path)


if __name__ == "__main__":
    main()
