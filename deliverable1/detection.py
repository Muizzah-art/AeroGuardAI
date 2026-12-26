from ultralytics import YOLO 
import cv2 as cv 
from pathlib import Path 

BASE_DIR = Path(__file__).resolve().parent
# Loading the pretrained model
model = YOLO("yolo11n.pt") 

# locating test image
image_path = BASE_DIR / "test_data" / "testData_2.jpg"

# Confirming image actually exists 
if not image_path.exists():
    print(f"Image path: {image_path} could not be found")
    raise SystemExit

results = model.predict( 
    source=str(image_path),
    classes=[0],
    conf=0.25, 
    verbose=False 
)

# Getting result 
result = results[0]

# Drawing boxes
annotated_image = result.plot()

#Saving resulting image
output_path = BASE_DIR / "results" / "detection_results2.jpg"
output_path.parent.mkdir(parents=True, exist_ok=True)

cv.imwrite(str(output_path), annotated_image)

# Displaying detection image
number_of_people = len(result.boxes)

print("YOLO detection completed")
print(f"Name of file inspected: {image_path}")
print(f"People detected: {number_of_people}")
print(f"Result saved to: {output_path}")



