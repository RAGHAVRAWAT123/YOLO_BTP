import os
import glob

def clean_labels_safely():
    # We are keeping: Auto(0), Bicycle(1), Bus(2), Car(3), Motorcycle(6), Tractor(8), Truck(9)
    mapping = {0: 0, 1: 1, 2: 2, 3: 3, 6: 4, 8: 5, 9: 6}
    
    # Original folders
    label_dirs = [
        'D:/BTP/JATAYU/Jatayu/train',
        'D:/BTP/JATAYU/Jatayu/valid',
        'D:/BTP/JATAYU/Jatayu/test'
    ]
    
    files_modified = 0
    
    for base_dir in label_dirs:
        original_labels_dir = os.path.join(base_dir, 'labels')
        clean_labels_dir = os.path.join(base_dir, 'labels_clean') # NEW FOLDER
        
        if not os.path.exists(original_labels_dir):
            continue
            
        # Create the new safe directory
        os.makedirs(clean_labels_dir, exist_ok=True)
            
        txt_files = glob.glob(os.path.join(original_labels_dir, '*.txt'))
        print(f"Cleaning {len(txt_files)} files in {original_labels_dir}...")
        
        for file in txt_files:
            with open(file, 'r') as f:
                lines = f.readlines()
                
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts: continue
                
                old_id = int(parts[0])
                if old_id in mapping:
                    new_id = mapping[old_id]
                    parts[0] = str(new_id)
                    new_lines.append(" ".join(parts) + "\n")
                    
            # Save to the NEW folder (leaves originals completely untouched)
            filename = os.path.basename(file)
            clean_filepath = os.path.join(clean_labels_dir, filename)
            
            with open(clean_filepath, 'w') as f:
                f.writelines(new_lines)
                
            files_modified += 1
                
    print(f"\nDONE! Successfully created {files_modified} clean label files in the new 'labels_clean' folders.")

if __name__ == '__main__':
    clean_labels_safely()