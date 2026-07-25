import cv2
import numpy as np

def execute_object_detection(image_path, prototxt_path, model_path):
    print("Loading Machine Knowledge (MobileNet-SSD)...")
    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
               "sofa", "train", "tvmonitor"]

    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image.")
        return
    
    (h, w) = image.shape[:2]

    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5)

    net.setInput(blob)
    detections = net.forward()

    print("--- Execution Results ---")

    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence >= 0.80:
            idx = int(detections[0, 0, i, 1])
            
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            label = f"{CLASSES[idx]}: {confidence * 100:.2f}%"
            print(f"Detected: {label}")

            cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
            
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(image, label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Machine Optic Nerve: Object Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

execute_object_detection(
    r'sample_street.jpg', 
    r'MobileNetSSD_deploy.prototxt', 
    r'MobileNetSSD_deploy.caffemodel'
)