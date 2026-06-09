import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_trajectories():
    csv_path = "runs/track/trajectory_data_v11s.csv"
    output_path = "runs/track/trajectory_graph_v11s.png"
    
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {os.path.abspath(csv_path)}. Run advanced_flow.py first!")
        return

    df = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 8))
    
    color_map = {
        'Auto-rickshaw': 'orange', 'Bicycle': 'cyan', 'Bus': 'red',
        'Car': 'blue', 'Motorcycle': 'green', 'Tractor-trolley': 'brown', 'Truck': 'purple'
    }

    grouped = df.groupby('Track_ID')
    
    for track_id, group in grouped:
        if len(group) > 15: # Filter out flicker noise
            vehicle_class = group['Class'].iloc[0]
            color = color_map.get(vehicle_class, 'black')
            
            plt.plot(group['Center_X'], group['Center_Y'], 
                     color=color, linewidth=1.5, alpha=0.7)
            plt.scatter(group['Center_X'].iloc[0], group['Center_Y'].iloc[0], 
                        color=color, s=20, marker='o', edgecolors='black')

    plt.title('Extracted Vehicular Trajectories by Class', fontsize=16, fontweight='bold')
    plt.xlabel('X-Coordinate (Pixels)', fontsize=12)
    plt.ylabel('Y-Coordinate (Pixels)', fontsize=12)
    plt.gca().invert_yaxis() 
    
    handles = [plt.Line2D([0], [0], color=c, lw=2, label=k) for k, c in color_map.items()]
    plt.legend(handles=handles, title="Vehicle Classes", loc="upper right")
    
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    print(f"\nSUCCESS! Graph saved at: {os.path.abspath(output_path)}")
    plt.show()

if __name__ == '__main__':
    plot_trajectories()