from ultralytics import YOLO

def train_yolov9_flagship():
    # Load the highly accurate YOLOv9 Tiny model
    model = YOLO('yolov9t.pt')

    print("Starting YOLOv9 Flagship Training (100 Epochs + Early Stopping)...")
    
    results = model.train(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        epochs=100,               # Maximum ceiling
        patience=15,              # The safety net against overfitting and wasted time
        imgsz=640,                
        device='0',               
        batch=8,                  
        workers=0,                
        project='runs/train',     
        name='yolov9t_jatayu_flagship' 
    )

if __name__ == '__main__':
    train_yolov9_flagship()