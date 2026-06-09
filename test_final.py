from ultralytics import YOLO

def evaluate_final_flagship():
    # 1. Load your brand new Small High-Res weights
    model = YOLO('runs/detect/runs/train/yolov9s_highres_final/weights/best.pt')

    print("Evaluating Final High-Res YOLOv9s on unseen Test Data...")
    
    # 2. Run validation 
    metrics = model.val(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        split='test',             
        imgsz=1024,               # CRITICAL: This must match your training resolution
        device='0',               
        batch=4,                  # Keeping batch low to protect your 4GB VRAM at 1024p
        workers=0                 
    )
    
    print("\nEvaluation Complete! Check the table above for your final mAP scores.")

if __name__ == '__main__':
    evaluate_final_flagship()