from ultralytics import YOLO

def train_yolov10_small():
    # Load the YOLOv10 Small model (NMS-free architecture, perfect for edge deployment)
    model = YOLO('yolov10s.pt')

    print("Starting YOLOv10s Fine-Tuning on Cleaned JATAYU Dataset...")
    
    # Train the model
    results = model.train(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        epochs=100,               # Full passes over your new 7-class dataset
        imgsz=640,                # Standard resolution
        device='0',               # Locks onto your RTX 3050 Ti
        batch=8,                  # Maximizes your 4GB VRAM without crashing
        workers=0,                # Bypasses the Windows memory leak bug
        project='runs/train',     # Output directory
        name='yolov10s_jatayu_clean' # Distinct folder name for this specific run
    )

if __name__ == '__main__':
    train_yolov10_small()