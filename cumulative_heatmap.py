import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os

def generate_static_heatmap():
    csv_path = "runs/track/trajectory_data.csv"
    video_path = "D:/BTP/test_traffic.mp4"
    output_path = "runs/track/cumulative_heatmap.png"

    # 1. Extract a single background frame from the video
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    
    if not success:
        print("Error: Could not read the video frame.")
        return
        
    # Convert BGR (OpenCV format) to RGB (Matplotlib format)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 2. Load the tracking data
    df = pd.read_csv(csv_path)

    # 3. Set up the plot
    plt.figure(figsize=(12, 8))
    
    # Show the drone image as the background
    plt.imshow(frame)

    # 4. Generate the thermal KDE (Kernel Density Estimate) overlay
    # This mathematically calculates the spatial concentration of the X/Y coordinates
    print("Calculating thermal density... this might take a few seconds.")
    # 4. Generate the thermal KDE (Kernel Density Estimate) overlay
    print("Calculating thermal density... this might take a few seconds.")
    sns.kdeplot(
        x=df['Center_X'], 
        y=df['Center_Y'], 
        cmap="inferno",    # Changed from "jet" to a native, high-contrast thermal palette
        fill=True, 
        alpha=0.5,         # 50% transparency so you can see the road underneath
        thresh=0.05,       # Filters out extreme outlier noise
        levels=100         # High-definition color banding
    )

    plt.title('Cumulative Spatial Traffic Density', fontsize=16, fontweight='bold')
    plt.axis('off') # Hides the pixel numbers on the edges for a cleaner look
    plt.tight_layout()
    
    # Save the high-res image
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSUCCESS! High-Res Cumulative Heatmap saved at: {os.path.abspath(output_path)}")
    plt.show()

if __name__ == '__main__':
    generate_static_heatmap()