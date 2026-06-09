import cv2
import os
from ultralytics import solutions

def run_tripwire():
    model_path = "runs/detect/runs/train/yolov11s_highres_compare/weights/best.pt"
    cap = cv2.VideoCapture("D:/BTP/test_traffic.mp4")
    assert cap.isOpened(), "Error reading video file"
    
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    
    # Ensure output directory exists
    os.makedirs("runs/track", exist_ok=True)
    output_path = "runs/track/traffic_counter_v11s.mp4"
    video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # Vertical tripwire in the middle of the screen
    line_points = [(int(w / 2), 0), (int(w / 2), h)]

    # Initialize the counter
   # 1. We use line_points here because this is the counter script!
    counter = solutions.ObjectCounter(
        model=model_path,
        region=line_points, 
        show=True,
        line_width=3
    )
    
    # 2. Overwrite the default model names IN-PLACE
    short_names = {
        0: 'A-R',   # Auto-rickshaw
        1: 'B',     # Bicycle
        2: 'Bus',   # Bus
        3: 'C',     # Car
        4: 'M',     # Motorcycle
        5: 'TT',    # Tractor-trolley
        6: 'T'      # Truck
    }
    
    # Loop through and update the values individually to bypass the strict setter
    for key, value in short_names.items():
        counter.model.names[key] = value

    # 3. Inject your high-res parameters
    counter.model.overrides['imgsz'] = 1024
    counter.model.overrides['conf'] = 0.25
    counter.model.overrides['tracker'] = 'custom_bytetrack.yaml'


    print("Generating Traffic Counter Video... Press 'q' to stop early.")
    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            break
            
        results = counter(im0)
        video_writer.write(results.plot_im)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    
    # Explicitly print the absolute save path
    print(f"\nSUCCESS! File saved at: {os.path.abspath(output_path)}")

if __name__ == '__main__':
    run_tripwire()