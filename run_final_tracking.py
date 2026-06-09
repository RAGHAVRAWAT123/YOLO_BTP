from ultralytics import YOLO

def run_flagship_tracking():
    # Pointing to your brand new, highly accurate YOLOv9s model
    model = YOLO('runs/detect/runs/train/yolov9s_highres_final/weights/best.pt')

    print("Initializing High-Resolution ByteTrack with Flagship Model...")

    results = model.track(
        source='D:/BTP/test_traffic.mp4', 
        tracker='bytetrack.yaml',         
        conf=0.25,                        # We can raise this safely now because your model is confident
        imgsz=1024,                       # Matches your training resolution perfectly
        iou=0.45,                         
        save=True,                         
        device='0',                       
        stream=True,                      # Protects the RAM
        project='runs/track',             
        name='v9s_highres_final_tracking'     
    )

    for frame_count, r in enumerate(results):
        if frame_count > 0 and frame_count % 50 == 0:
            print(f"Successfully processed {frame_count} frames...")

if __name__ == '__main__':
    run_flagship_tracking()