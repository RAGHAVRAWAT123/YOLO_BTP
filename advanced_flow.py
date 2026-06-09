import cv2
import csv
import os
from ultralytics import solutions

def run_advanced_analytics():
    model_path = "runs/detect/runs/train/yolov11s_highres_compare/weights/best.pt"
    cap = cv2.VideoCapture("D:/BTP/test_traffic.mp4")
    
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    
    os.makedirs("runs/track", exist_ok=True)
    video_path = "runs/track/advanced_flow_v11s.mp4"
    csv_path = "runs/track/trajectory_data_v11s.csv"
    
    video_writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # A central box to calculate In/Out directional flow
    flow_region = [(int(w*0.2), int(h*0.4)), (int(w*0.8), int(h*0.4)), 
                   (int(w*0.8), int(h*0.6)), (int(w*0.2), int(h*0.6))]

    counter = solutions.ObjectCounter(
        model=model_path,
        region=flow_region,
        show=True,
        line_width=3
    )
    
    counter.model.overrides['imgsz'] = 1024
    counter.model.overrides['conf'] = 0.25
    counter.model.overrides['tracker'] = 'custom_bytetrack.yaml'

    csv_file = open(csv_path, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Frame", "Track_ID", "Class", "Center_X", "Center_Y"])

    frame_count = 0
    print("Extracting Analytics... Press 'q' to stop early.")
    
    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            break
            
        frame_count += 1
        results = counter(im0) 
        
        # Log the raw data
        if counter.model.predictor.results[0].boxes.id is not None:
            boxes = counter.model.predictor.results[0].boxes.xywh.cpu().numpy()
            track_ids = counter.model.predictor.results[0].boxes.id.cpu().numpy()
            classes = counter.model.predictor.results[0].boxes.cls.cpu().numpy()
            
            for box, track_id, cls in zip(boxes, track_ids, classes):
                cx, cy = int(box[0]), int(box[1])
                class_name = counter.model.names[int(cls)]
                csv_writer.writerow([frame_count, int(track_id), class_name, cx, cy])
        
        video_writer.write(results.plot_im)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print(f"\nFinal Directional Flows:")
    print(f"IN (Entering Region): {counter.in_count}")
    print(f"OUT (Exiting Region): {counter.out_count}")

    cap.release()
    video_writer.release()
    csv_file.close()
    cv2.destroyAllWindows()
    
    print(f"\nSUCCESS! Video saved at: {os.path.abspath(video_path)}")
    print(f"SUCCESS! Data saved at: {os.path.abspath(csv_path)}")

if __name__ == '__main__':
    run_advanced_analytics()