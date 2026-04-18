import cv2
import os


def get_video_info(video_path):
    """
    Get and print video information, including total frames and FPS.

    Args:
        video_path (str): Path to the .mov video file.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Unable to open video file {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"Video Path: {video_path}")
    print(f"Total Frames: {total_frames}")
    print(f"FPS: {fps}")
    print(f"Duration: {duration:.2f} seconds")

    cap.release()


def capture_frames(video_path, output_folder, frames_per_second=1):
    """
    Capture frames from a .mov video file at a specified number of frames per second.

    Args:
        video_path (str): Path to the .mov video file.
        output_folder (str): Path to the folder where images will be saved.
        frames_per_second (int): Number of frames to capture per second.
    """
    # Check if the output folder exists; create it if not
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Unable to open video file {video_path}")
        return

    # Get the frames per second (fps) of the video
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video FPS: {video_fps}")
    print(f"Total Frames: {total_frames}")

    if video_fps == 0:
        print(
            "Error: Unable to determine video FPS. Please check the video file."
        )
        return

    # Calculate frame interval based on frames_per_second
    frame_interval = int(video_fps / frames_per_second)
    if frame_interval <= 0:
        print("Error: frames_per_second value is too high for the video FPS.")
        return

    print(f"Frame Interval: {frame_interval}")  # Debugging output

    frame_count = 0
    saved_count = 1  # Start numbering from 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # Exit the loop if no more frames

        # Save frame if it's the correct interval
        if frame_count % frame_interval == 0:
            output_file = os.path.join(output_folder,
                                       f"frame_{saved_count:05d}.jpg")
            cv2.imwrite(output_file, frame)
            print(f"Saved {output_file}")
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Done! {saved_count - 1} frames saved to {output_folder}")


# Example usage
if __name__ == "__main__":
    video_path = r"D:\Python\NeuroSLAM_python\11.mp4"  # Path to your .mov file
    output_folder = r"D:\Python\NeuroSLAM_python\mydata_mov11"  # Folder to save frames

    # Print video info first
    get_video_info(video_path)

    # Capture frames
    capture_frames(video_path, output_folder, frames_per_second=30)
