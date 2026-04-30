from ultralytics import YOLO
model = YOLO('yolo11n.pt') # Load Nano detection model
model.train(data='cats-dogsv2.yolov11/data.yaml', epochs=10, imgsz=320, device='cpu')