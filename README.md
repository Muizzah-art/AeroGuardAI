# AeroGuard – AI Detection

This repository contains two AI detection deliverables developed for AeroGuard using Python, OpenCV, and YOLO11n.

## 1. Image Detection (`detection.py`)

- Loads a test image.
- Uses YOLO11n to detect people.
- Draws bounding boxes and confidence scores around detected people.
- Counts the number of people detected.
- Saves the annotated image in the `results/` folder.

**Run:**
```bash
python detection.py
```
Change the path to run the two files in the test data

```
image_path = BASE_DIR / "test_data" / "testData_1.jpg"
output_path = BASE_DIR / "results" / "detection_results1.jpg"

image_path = BASE_DIR / "test_data" / "testData_2.jpg"
output_path = BASE_DIR / "results" / "detection_results2.jpg"
```

## 2. Video Detection (`video_detection.py`)

- Processes a test video frame by frame.
- Detects people using YOLO11n.
- Uses ByteTrack to track detected people across frames.
- Displays bounding boxes and tracking IDs.
- Estimates the number of unique people detected.
- Saves the annotated video in the `results/` folder.

**Run:**
```bash
python video_detection.py
```
Change the path and `conf` value in `results` to run the two files in the test data

```
image_path = BASE_DIR / "test_data" / "testData_1.mp4"
output_path = output_dir / "annotatedVideo_testData 1.mp4"
conf = 0.25
```

```
image_path = BASE_DIR / "test_data" / "testData_2.mp4"
output_path = output_dir / "annotatedVideo_testData2(I).mp4"
conf = 0.25

output_path = output_dir / "annotatedVideo_testData2(II).mp4"
conf = 0.7
```

## Requirements

- Python 3.12
- Ultralytics
- OpenCV

Install dependencies:

```bash
pip install ultralytics opencv-python
```

The pretrained `yolo11n.pt` model is downloaded automatically when first loaded if it is not already available.

## Notes
### Test_Data

- The testDat_1 for both the image and video is a clear one, where the model performed perfectly
- The testData_2 for both image and video is a bit tricky and the model didn't perform as good. 
- The Model flagged 15 people in the testData_2 image, when there were at leats 18 people in the image
- The testData2 video, the model identified 6 people with a prediction confidence of 0.25, and with a confidence of 0.7 it was able to successfully predict the 3 people in the video.


