from ultralytics import YOLO

def evaluate_model():
    # Load your newly trained v11s weights
    # Update the folder name to match your exact run directory
    model = YOLO('runs/detect/runs/train/yolov11s_highres_compare/weights/best.pt')

    print("Initiating evaluation on the test set...")
    
    # Run validation on the test split
    metrics = model.val(
        data='D:/BTP/JATAYU/Jatayu/data.yaml', # Replace with your actual yaml filename
        split='test',               # Forces evaluation on the withheld test set
        imgsz=1024,                 # Maintaining the high-res baseline for micro-targets
        batch=4,                    # Kept at 4 to stay within the 4.0 GB VRAM limit
        conf=0.25,                  # Standard confidence threshold for validation
        iou=0.45,                   # Standard NMS threshold
        save_json=True,             # Useful if you need to plot PR curves later
        plots=True                  # Automatically generates confusion matrices and F1 curves
    )

    print(f"Overall mAP50: {metrics.box.map50:.3f}")
    print(f"Overall mAP50-95: {metrics.box.map:.3f}")

if __name__ == '__main__':
    evaluate_model()