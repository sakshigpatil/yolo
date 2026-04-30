from ultralytics import YOLO

# 1. Load the pretrained pose model
model = YOLO('yolo11n-pose.pt') 

# 2. Train on the official Tiger-Pose dataset
# YOLO will auto-download this to your 'datasets' folder
results = model.train(
    data='tiger-pose.yaml', 
    epochs=10, 
    imgsz=320, 
    device='cpu',
    name='part_c_tiger_pose'
)