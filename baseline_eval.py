from ultralytics import YOLO
import pandas as pd
import os

def run_newer_baselines():
    # 1. Define the models to test
    # We are using the 'nano' (n) and 'tiny' (t) versions for fast testing
    models_to_test = ['yolov10n.pt','yolov11n.pt']
    
    # 2. Your exact absolute path to the dataset
    dataset_yaml = 'D:/BTP/JATAYU/Jatayu/data.yaml' 
    
    if not os.path.exists(dataset_yaml):
        print(f"Error: Could not find {dataset_yaml}. Please verify the path.")
        return

    results_list = []

    print("Starting Zero-Shot Baseline Evaluation for Newer YOLO Models...")
    
    for model_name in models_to_test:
        print(f"\n{'='*50}")
        print(f" Evaluating {model_name} on RTX 3050 Ti ")
        print(f"{'='*50}")
        
        # Load the pre-trained COCO model (auto-downloads if missing)
        model = YOLO(model_name)
        
        # Run validation
        # workers=0 prevents the Windows MemoryError you hit earlier
        # batch=8 protects your 4GB of VRAM
        metrics = model.val(
            data=dataset_yaml, 
            split='val', 
            device='0', 
            workers=2, 
            batch=4,
            verbose=False 
        )
        
        # Extract metrics and speed
        inference_speed_ms = round(metrics.speed['inference'], 2)
        
        result = {
            'Model': model_name.replace('.pt', '').upper(),
            'Precision': round(metrics.box.mp, 4),
            'Recall': round(metrics.box.mr, 4),
            'mAP@50': round(metrics.box.map50, 4),
            'mAP@50-95': round(metrics.box.map, 4),
            'Inference Speed (ms)': inference_speed_ms
        }
        results_list.append(result)

    # 3. Export to CSV for your Mid-Sem Report
    df = pd.DataFrame(results_list)
    print("\n" + "="*50)
    print(" FINAL BASELINE RESULTS ")
    print("="*50)
    print(df.to_markdown(index=False))
    
    csv_filename = 'newer_yolo_baselines.csv'
    df.to_csv(csv_filename, index=False)
    print(f"\nResults successfully saved to {csv_filename} for your report.")

if __name__ == '__main__':
    run_newer_baselines()