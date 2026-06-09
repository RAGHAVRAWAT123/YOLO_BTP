import cv2
import os
from ultralytics import solutions

def run_heatmap():
    model_path = "runs/detect/runs/train/yolov11s_highres_compare/weights/best.pt"
    cap = cv2.VideoCapture("D:/BTP/test_traffic.mp4")
    assert cap.isOpened(), "Error reading video file"
    
    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    
    os.makedirs("runs/track", exist_ok=True)
    output_path = "runs/track/traffic_heatmap_v11s.mp4"
    video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    heatmap_obj = solutions.Heatmap(
        model=model_path,
        colormap=cv2.COLORMAP_JET,  
        show=True                   
    )

    heatmap_obj.model.overrides['imgsz'] = 1024
    heatmap_obj.model.overrides['conf'] = 0.25
    heatmap_obj.model.overrides['tracker'] = 'custom_bytetrack.yaml'

    print("Generating Spatial Heatmap... Press 'q' to stop early.")
    while cap.isOpened():
        success, im0 = cap.read()
        if not success:
            break
            
        results = heatmap_obj(im0)
        video_writer.write(results.plot_im)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    
    print(f"\nSUCCESS! File saved at: {os.path.abspath(output_path)}")

if __name__ == '__main__':
    run_heatmap()