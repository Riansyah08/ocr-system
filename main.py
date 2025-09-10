import sys, json
from pipeline import OCRPipeline

if __name__ == "__main__":
    image_path = sys.argv[1]
    pipeline = OCRPipeline()
    results = pipeline.run(image_path)
    print(json.dumps(results))  # send JSON back to Node.js
