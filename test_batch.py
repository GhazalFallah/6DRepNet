from sixdrepnet import SixDRepNet
import cv2

# =====================================================
# Create model
# =====================================================

model = SixDRepNet()

# =====================================================
# Open input video
# =====================================================

video_path = "/path/to/video.mp4"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# =====================================================
# Read all frames
# =====================================================

frames = []

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frames.append(frame)

cap.release()

print(f"Loaded {len(frames)} frames")

# =====================================================
# Batch prediction
# =====================================================

pitchs, yaws, rolls = model.predict_batch(frames)

print("Inference done")

# =====================================================
# Create output video
# =====================================================

output_path = "output.mp4"

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

# =====================================================
# Draw predictions
# =====================================================

for i, frame in enumerate(frames):

    model.draw_axis(
        frame,
        yaws[i],
        pitchs[i],
        rolls[i]
    )

    writer.write(frame)

writer.release()

print(f"Saved result video to: {output_path}")