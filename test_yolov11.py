from ultralytics import YOLO

def evaluate_yolo11():
    model = YOLO(r'D:\BTP\runs\detect\runs\train\yolo11n_jatayu_run\weights\best.pt')

    metrics = model.val(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        split='test',   # IMPORTANT → unseen data
        imgsz=640,
        batch=4,
        device='0'
    )

    print(metrics)

if __name__ == '__main__':
    evaluate_yolo11()