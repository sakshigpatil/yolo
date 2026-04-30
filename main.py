import gradio as gr
from ultralytics import YOLO
import os

# 1. Update these paths to match your 'runs' folder results
# Use the 'best.pt' for each task
DET_MODEL = '/home/sakshi/vsCode/runs/detect/train-7/weights/best.pt'      # Cats/Dogs
CLS_MODEL = '/home/sakshi/vsCode/runs/classify/train-3/weights/best.pt'  # Birds
POSE_MODEL = '/home/sakshi/vsCode/runs/pose/part_c_tiger_pose/weights/best.pt'
OBB_MODEL = '/home/sakshi/vsCode/runs/obb/part_d_obb/weights/best.pt'

# Load models into a dictionary
models = {
    "Object Detection": YOLO(DET_MODEL),
    "Image Classification": YOLO(CLS_MODEL),
    "Pose Estimation": YOLO(POSE_MODEL),
    "Oriented Bounding Box": YOLO(OBB_MODEL)
}

def process_image(img, task):
    model = models[task]
    
    # Use a tiny confidence threshold so your custom detection boxes appear
    # This ensures that even if the model is only 1% sure, it shows the box.
    results = model.predict(img, conf=0.01) 
    
    if task == "Image Classification":
        print(f"Success: Classification completed.")
    else:
        num_boxes = len(results[0].boxes) if results[0].boxes is not None else 0
        print(f"Detected {num_boxes} objects for task: {task}")

    # Plot results on the image
    res_plotted = results[0].plot()
    return res_plotted

# 2. Build Gradio Interface
demo = gr.Interface(
    fn=process_image,
    inputs=[
        gr.Image(type="numpy", label="Upload Image"),
        gr.Dropdown(choices=list(models.keys()), label="Select Vision Task")
    ],
    outputs=gr.Image(type="numpy", label="Result"),
    title="Sakshi's Multi-Task Vision System",
    description="Select a task and upload an image to see the YOLO11 model in action."
)

if __name__ == "__main__":
    demo.launch()