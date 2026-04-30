from ultralytics import YOLO

# 1. Load the OBB specialized model
model = YOLO('yolo11n-obb.pt') 

# 2. Train on the built-in DOTA8 dataset
# This will auto-download the dataset and start training
results = model.train(
    data='dota8.yaml', 
    epochs=5, 
    imgsz=320, 
    device='cpu',
    name='part_d_obb'
)