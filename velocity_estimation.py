import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def estimate_velocities():
    csv_path = "runs/track/trajectory_data_v11s.csv"
    output_path = "runs/track/velocity_distribution_v11s.png"
    
    if not os.path.exists(csv_path):
        print("Error: trajectory_data.csv not found.")
        return

    # Constants required to translate Pixel Space into Physical Space
    FPS = 30.0
    GSD_METERS = 0.05  # IMPORTANT: Adjust this! (e.g., 0.05 means 1 pixel = 5 cm)

    df = pd.read_csv(csv_path)
    
    # We will store the calculated speeds in a list of dictionaries
    speed_data = []

    # Calculate average speed for each unique vehicle
    grouped = df.groupby('Track_ID')
    
    for track_id, group in grouped:
        # Only calculate speed for vehicles tracked for at least 15 frames (0.5 seconds)
        if len(group) > 15:
            # Get the first and last known positions of the vehicle
            first_frame = group.iloc[0]
            last_frame = group.iloc[-1]
            
            # Calculate pixel displacement using the Euclidean distance formula
            dx = last_frame['Center_X'] - first_frame['Center_X']
            dy = last_frame['Center_Y'] - first_frame['Center_Y']
            pixel_distance = np.sqrt(dx**2 + dy**2)
            
            # Convert pixels to physical meters
            physical_distance_m = pixel_distance * GSD_METERS
            
            # Calculate time elapsed in seconds
            time_elapsed_s = (last_frame['Frame'] - first_frame['Frame']) / FPS
            
            # Calculate speed (m/s) and convert to km/h
            speed_mps = physical_distance_m / time_elapsed_s
            speed_kmh = speed_mps * 3.6
            
            # Filter out extreme outliers (e.g., bad tracking ID switches)
            if 2.0 < speed_kmh < 120.0:
                speed_data.append({
                    'Track_ID': track_id,
                    'Class': first_frame['Class'],
                    'Speed_kmh': speed_kmh
                })

    # Convert the results into a new DataFrame
    speed_df = pd.DataFrame(speed_data)
    
    if speed_df.empty:
        print("Not enough valid tracking data to calculate speeds.")
        return

    # Set up the plot: A Boxplot is perfect here as it shows variance and median speeds
    plt.figure(figsize=(10, 6))
    
    sns.boxplot(x='Class', y='Speed_kmh', data=speed_df, 
                palette='Set2', showmeans=True,
                meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black"})

    # Formatting for the report
    plt.title('Estimated Velocity Distribution by Vehicle Class', fontsize=16, fontweight='bold')
    plt.xlabel('Vehicle Class', fontsize=12)
    plt.ylabel('Estimated Speed (km/h)', fontsize=12)
    
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    print(f"\nSUCCESS! Velocity Distribution Graph saved at: {os.path.abspath(output_path)}")
    
    # Print the statistical breakdown for your report tables
    print("\n--- Average Speeds by Class ---")
    print(speed_df.groupby('Class')['Speed_kmh'].mean().round(2))
    
    plt.show()

if __name__ == '__main__':
    estimate_velocities()