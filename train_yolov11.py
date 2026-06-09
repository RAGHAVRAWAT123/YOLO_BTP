from ultralytics import YOLO

def train_yolo11_nano():
    # Loading the heavier, more accurate Medium model
    model = YOLO('yolo11n.pt')

    print("Starting YOLO11 Nano Fine-Tuning for Maximum Accuracy...")
    
    # Train the model
    results = model.train(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        epochs=80,
        patience=20,               
        imgsz=640,                
        device='0',               
        batch=4,                  # <-- REDUCED TO 4. Crucial for fitting YOLOv8m into 4GB VRAM
        workers=4,
        cache=True, 
        amp=True,               
        project='runs/train',     
        name='yolo11n_jatayu_run' 
    )

if __name__ == '__main__':
    train_yolo11_nano()