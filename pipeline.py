import cv2
import torch
from detector.model import TextDetector
from recognizer.model import CNNRecognizer
from recognizer.utils import preprocess_crop, greedy_decode

class OCRPipeline:
    def __init__(self):
        # Load YOLO
        self.detector = TextDetector("runs/detector/best.pt")
        # Load CNN recognizer
        self.recognizer = CNNRecognizer(n_classes=36)  # adjust alphabet size
        self.recognizer.load_state_dict(torch.load("runs/recognizer/cnnocr.pth"))
        self.recognizer.eval()

    def run(self, image_path):
        image = cv2.imread(image_path)
        boxes = self.detector.detect(image)

        results = []
        for (x1, y1, x2, y2, _, _) in boxes:
            crop = image[int(y1):int(y2), int(x1):int(x2)]
            tensor = preprocess_crop(crop)

            with torch.no_grad():
                preds = self.recognizer(tensor)
                text = greedy_decode(preds)

            results.append({"bbox": (x1, y1, x2, y2), "text": text})
        return results
