from ultralytics import YOLO

def resume_training():
    # 1. Point directly to the LAST saved checkpoint
    model = YOLO('runs/detect/runs/train/yolov11s_highres_compare/weights/last.pt')

    print("Resuming YOLOv11s training from Epoch 27/28...")
    
    # 2. Start training with resume=True. 
    # YOLO automatically remembers your 1024p imgsz, batch size, and epochs!
    model.train(resume=True)

if __name__ == '__main__':
    resume_training()