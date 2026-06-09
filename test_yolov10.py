from ultralytics import YOLO

def evaluate_yolo10():
    model = YOLO(r'D:\BTP\runs\detect\runs\train\yolov10n_jatayu_run\weights\best.pt')
   

    metrics = model.val(
        data='D:/BTP/JATAYU/Jatayu/data.yaml',
        split='test',   # use 'val' or 'test'
        imgsz=640,
        batch=4,
        device='0'
    )

    print(metrics)

if __name__ == '__main__':
    evaluate_yolo10()