from ultralytics import YOLO

def run_high_res_tracking():
    model = YOLO('runs/detect/runs/train/yolov9t_jatayu_flagship/weights/best.pt')

    print("Initializing High-Resolution ByteTrack...")

    results = model.track(
        source='D:/BTP/test_traffic.mp4', 
        tracker='bytetrack.yaml',         
        conf=0.1,                        # Drop it to 10% to catch everything
        imgsz=640,                       # <--- THE MAGIC FIX. Stops the resolution crush.
        iou=0.45,                         
        save=True,                         
        device='0',                       
        stream=True,                      
        project='runs/track',             
        name='flagship_highres'     
    )

    for frame_count, r in enumerate(results):
        if frame_count % 50 == 0:
            print(f"Processed {frame_count} frames at 1280p...")

if __name__ == '__main__':
    run_high_res_tracking()