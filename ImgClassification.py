from ultralytics import YOLO

model = YOLO('yolo11n-cls.pt') # Use -cls suffix
model.train(data='/home/sakshi/vsCode/DeepLearning/YOLO/labAss03/birds_split/', epochs=10, imgsz=224, device='cpu')