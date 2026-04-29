import cv2
import os
from ultralytics import YOLO
import tensorflow as tf
import numpy as np


IMG_SIZE = (224, 224) 

def prepare_crop(crop_img):
    """Prepares a single crop for the ResNet model."""
    img = cv2.resize(crop_img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def run_scout_pipeline(detection_model_path, classification_model_path, image_path, output_dir="results"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    crop_dir = os.path.join(output_dir, "crops")
    if not os.path.exists(crop_dir):
        os.makedirs(crop_dir)

    model = YOLO(detection_model_path)
    
    classifier_model = tf.saved_model.load(classification_model_path)
    infer = classifier_model.signatures['serving_default']
    
    results = model.predict(source=image_path, imgsz=1280, conf=0.5,iou=0.45, save=False)

    img_orig = cv2.imread(image_path)
    
    for i, r in enumerate(results):
        annotated_img = r.plot()
        cv2.imwrite(os.path.join(output_dir, "annotated_detection.jpg"), annotated_img)
        
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()

        print(f"Found {len(boxes)} potential targets.")

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            score = confs[idx]
            cls_id = int(clss[idx])

            crop = img_orig[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            
            processed_crop = prepare_crop(crop)
            pred_dict = infer(tf.constant(processed_crop))
            predictions = list(pred_dict.values())[0].numpy()
            
            final_class_idx = np.argmax(predictions[0])
            final_conf = predictions[0][final_class_idx]

            if final_conf > 0.5:
                crop_name = f"obj_{idx}_cls{cls_id}_conf{score:.2f}.jpg"
                cv2.imwrite(os.path.join(crop_dir, crop_name), crop)
                
                print(f" mine detected | class_id: {final_class_idx} | Confidence score: {final_conf:.2f} | Loc: {x1},{y1}")
            else:
                print(f"  High detection ({score:.2f}) but low classification ({final_conf:.2f})")

    print(f"\nPipeline complete. Check '{output_dir}' for results.")

if __name__ == "__main__":
    DETECTION_MODEL_FILE = "detection/detection1.pt"
    CLASSIFICATION_MODEL_FILE = "classification/mine_resnet_directory"
    TEST_IMAGE = "stereo_0002.jpg"
    
    run_scout_pipeline(DETECTION_MODEL_FILE, CLASSIFICATION_MODEL_FILE, TEST_IMAGE)