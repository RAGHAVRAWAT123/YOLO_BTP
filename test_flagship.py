from ultralytics import YOLO

def evaluate_flagship():
    # 1. Load your custom, fine-tuned weights
    # Make sure this path matches the folder name from your training run!
    model = YOLO(r'D:\BTP\runs\detect\runs\train\yolo11n_jatayu_run\weights\best.pt')

    print("Evaluating Flagship YOLOv9 on unseen Test Data...")
    
    # 2. Run validation specifically on the 'test' split
    metrics = model.val(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        split='test',             # Crucial: Evaluates on images the model has NEVER seen
        device='0',               
        batch=8,                  
        workers=0                 
    )
    
    print("\nEvaluation Complete! Check the table above for your final mAP scores.")

if __name__ == '__main__':
    evaluate_flagship()