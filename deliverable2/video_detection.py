import cv2 as cv
from pathlib import Path
from ultralytics import YOLO


# Load YOLO model
model = YOLO("yolo11n.pt")

# Define paths
BASE_DIR = Path(__file__).resolve().parent
video_path = BASE_DIR / "test_data" / "testData_2.mp4"

output_dir = BASE_DIR / "results"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "annotatedVideo_testData2(II).mp4"


# Open original video
capture = cv.VideoCapture(str(video_path))

if not capture.isOpened():
    raise RuntimeError(f"Could not open video: {video_path}")


# Get original video properties
fps = capture.get(cv.CAP_PROP_FPS)
total_frames = int(capture.get(cv.CAP_PROP_FRAME_COUNT))

if fps <= 0 or total_frames <= 0:
    capture.release()
    raise RuntimeError("Invalid video properties.")

original_width = int(capture.get(cv.CAP_PROP_FRAME_WIDTH))
original_height = int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))

original_duration = total_frames / fps


# Set smaller output dimensions while preserving aspect ratio
resize_width = 720
resize_height = int(720 * original_height / original_width)

# Ensure dimensions are even for MP4 encoding
resize_height -= resize_height % 2

# Create video writer using original FPS
fourcc = cv.VideoWriter_fourcc(*"mp4v")

video_writer = cv.VideoWriter(
    str(output_path),
    fourcc,
    fps,
    (resize_width, resize_height)
)

if not video_writer.isOpened():
    capture.release()
    raise RuntimeError("Could not create output video.")


# Store unique tracking IDs
detected_people = set()

frame_idx = 0


try:
    while frame_idx < total_frames:

        ret, frame = capture.read()

        if not ret:
            break

        frame_idx += 1

        # Resize frame
        image = cv.resize(
            frame,
            (resize_width, resize_height),
            interpolation=cv.INTER_AREA
        )

        # Detect and track people
        results = model.track(
            source=image,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.7,
            imgsz=320,
            verbose=False
        )

        result = results[0]

        # Collect unique person IDs
        if result.boxes.id is not None:
            person_ids = result.boxes.id.int().cpu().tolist()
            detected_people.update(person_ids)

        # Draw bounding boxes and tracking IDs
        annotated_image = result.plot()

        # Save every processed frame
        video_writer.write(annotated_image)

        # Display detection
        cv.imshow("AeroGuard - Person Detection", annotated_image)
        cv.waitKey(1)

finally:
    capture.release()
    video_writer.release()
    cv.destroyAllWindows()


# Display final results
saved_duration = frame_idx / fps

print("\n========== AEROGUARD VIDEO RESULTS ==========")
print(f"Original duration: {original_duration:.2f} seconds")
print(f"Saved duration (calculated): {saved_duration:.2f} seconds")
print(f"Original frames: {total_frames}")
print(f"Processed frames: {frame_idx}")
print(f"Estimated unique people: {len(detected_people)}")
print(f"Saved video: {output_path}")
print("============================================")




