import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def plot_density_over_time():
    csv_path = "runs/track/trajectory_data_v11s.csv"
    output_path = "runs/track/time_series_density_v11s.png"
    
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {os.path.abspath(csv_path)}. Run advanced_flow.py first!")
        return

    # Load the tracking data
    df = pd.read_csv(csv_path)

    # Count unique Track_IDs per frame to get total vehicles on screen at any given moment
    density_df = df.groupby('Frame')['Track_ID'].nunique().reset_index()
    density_df.columns = ['Frame', 'Vehicle_Count']

    # Apply a rolling average to smooth out the noise (assuming 30fps, 30 frames = 1 second)
    window_size = 30 
    density_df['Smoothed_Count'] = density_df['Vehicle_Count'].rolling(window=window_size, center=True).mean()

    # Convert frames to seconds (Assuming standard 30 FPS drone footage)
    fps = 30
    density_df['Time_Seconds'] = density_df['Frame'] / fps

    # Set up the plot
    plt.figure(figsize=(12, 6))
    
    # Plot the raw data as a faint background and the smoothed data as the primary solid line
    plt.plot(density_df['Time_Seconds'], density_df['Vehicle_Count'], 
             color='lightgray', alpha=0.5, label='Raw Frame Density')
    plt.plot(density_df['Time_Seconds'], density_df['Smoothed_Count'], 
             color='red', linewidth=2.5, label=f'{window_size}-Frame Moving Average')

    # Formatting for the report
    plt.title('Time-Series Traffic Density Analysis', fontsize=16, fontweight='bold')
    plt.xlabel('Time Elapsed (Seconds)', fontsize=12)
    plt.ylabel('Active Vehicles in Frame', fontsize=12)
    
    # Calculate and plot the overall average density line
    avg_density = density_df['Vehicle_Count'].mean()
    plt.axhline(y=avg_density, color='blue', linestyle='--', alpha=0.7, 
                label=f'Overall Average: {avg_density:.1f} Vehicles')

    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    print(f"\nSUCCESS! Time-Series Graph saved at: {os.path.abspath(output_path)}")
    plt.show()

if __name__ == '__main__':
    plot_density_over_time()