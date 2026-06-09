import os
import subprocess
import urllib.request

def run_yolov7_baseline():
    # 1. Clone the official YOLOv7 repository if it's not already there
    if not os.path.exists("yolov7"):
        print("Cloning official YOLOv7 repository...")
        subprocess.run(["git", "clone", "https://github.com/WongKinYiu/yolov7.git"])
    
    # 2. Download the standard YOLOv7 weights
    weights_file = "yolov7.pt"
    if not os.path.exists(weights_file):
        print(f"Downloading {weights_file}...")
        url = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt"
        urllib.request.urlretrieve(url, weights_file)
    
    # 3. Path to your JATAYU dataset YAML
    # UPDATE THIS to where your dataset is located
    dataset_yaml = "JATAYU\Jatayu\data.yaml" 
    
    if not os.path.exists(dataset_yaml):
        print(f"Error: Could not find {dataset_yaml}. Please update the path.")
        return

    # 4. Execute the native YOLOv7 evaluation
    print("\nStarting YOLOv7 Zero-Shot Evaluation...")
    print("Metrics and testing time will be printed below.\n")
    
    command = [
        "python", "yolov7/test.py",
        "--data", dataset_yaml,
        "--img", "640",         # Standard image resolution for testing
        "--batch", "8",        # Adjust this down to 8 or 4 if you hit an Out of Memory error
        "--conf", "0.001",      # Confidence threshold for mAP calculation
        "--iou", "0.65",        # NMS IoU threshold
        "--device", "0",        # Uses GPU 0. Change to "cpu" if you don't have a dedicated GPU
        "--weights", weights_file,
        "--name", "yolov7_jatayu_baseline"
        # "--workers", "0"
    ]
    
    subprocess.run(command)

if __name__ == "__main__":
    run_yolov7_baseline()