from ultralytics import YOLO

def train_yolov11_comparison():
    # Load the state-of-the-art YOLOv11 Small architecture
    model = YOLO('yolo11s.pt')

    print("Starting YOLOv11s High-Resolution Comparison Run...")
    
    # Using the EXACT SAME parameters as your v9s run for a scientifically fair test
    results = model.train(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        epochs=100,               
        patience=20,              
        imgsz=1024,               # Matching the high resolution
        device='0',               
        batch=4,                  # Keeping the RTX 3050 Ti from crashing
        workers=0,                
        optimizer='auto',         
        mosaic=1.0,               
        project='runs/train',     
        name='yolov11s_highres_compare' 
    )

if __name__ == '__main__':
    train_yolov11_comparison()