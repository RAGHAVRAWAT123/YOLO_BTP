from ultralytics import YOLO

def train_final_flagship():
    # Load the heavier YOLOv9 Small model
    model = YOLO('yolov9s.pt')

    print("Starting Final High-Resolution YOLOv9s Training...")
    
    results = model.train(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        epochs=100,               
        patience=20,              # Slightly increased patience for the heavier model
        imgsz=1024,               # THE FIX: High resolution for tiny object detection
        device='0',               
        batch=4,                  # Lowered to protect the 4GB VRAM at 1024p
        workers=0,                
        optimizer='auto',         # Let YOLO pick the best optimizer for fine-tuning
        mosaic=1.0,               # Forces 100% of images to be complex, stitched 4-image grids
        project='runs/train',     
        name='yolov9s_highres_final' 
    )

if __name__ == '__main__':
    train_final_flagship()