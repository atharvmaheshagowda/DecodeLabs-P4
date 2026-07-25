import cv2
import pytesseract
from pytesseract import Output
import sys
pytesseract.pytesseract.tesseract_cmd = r'C:/Program Files/Tesseract-OCR/tesseract.exe'

def execute_ocr_pipeline(image_path):
    if cv2 is None:
        print("Error: OpenCV (cv2) is not installed. Install with 'pip install opencv-python'.")
        return

    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image.")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    custom_config = r'--oem 3 --psm 11'
    results = pytesseract.image_to_data(thresh, config=custom_config, output_type=Output.DICT)

    print("--- Execution Results ---")
    
    for i in range(0, len(results["text"])):
        try:
            confidence = float(results["conf"][i])
        except Exception:
            confidence = -1.0
        text = results["text"][i].strip()

        if confidence >= 80.0 and text != "":
            x = results["left"][i]
            y = results["top"][i]
            w = results["width"][i]
            h = results["height"][i]

            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            print(f"Detected: '{text}' (Confidence: {confidence}%)")

    try:
        cv2.imshow("Machine Optic Nerve: OCR", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        out_path = "annotated_output.jpg"
        cv2.imwrite(out_path, image)
        print(f"Could not open display. Saved output to {out_path}")

execute_ocr_pipeline(r'sample.jpg')