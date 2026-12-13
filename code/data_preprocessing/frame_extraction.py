"""
Functions to calculate video length and determine quality of extracted frames using OpenCV and SceneDetect.
This script can be adapted to compute average video length of a directory of videos.
"""

from scenedetect import detect, AdaptiveDetector
from pathlib import Path
import os
from moviepy import VideoFileClip
import cv2 
import datetime 
from tqdm import tqdm
import numpy as np
import argparse

def video_length(video_path):
    # scenes = detect(video_path, AdaptiveDetector())
    data = cv2.VideoCapture(video_path)
    frames = data.get(cv2.CAP_PROP_FRAME_COUNT) 
    fps = data.get(cv2.CAP_PROP_FPS) 
    seconds = round(frames / fps) 
    video_time = datetime.timedelta(seconds=seconds)
    return seconds, video_time

def is_frame_blurry(frame, threshold=100.0):
    """Use variance of Laplacian to detect blur."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = lap.var()
    return variance < threshold

def sample_good_frames(video_path, num_frames=5, blur_thresh=100.0):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_extract = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)

    extracted = []

    for frame_no in frames_to_extract:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            continue
        if not is_frame_blurry(frame, blur_thresh):
            extracted.append((frame_no, frame))

    cap.release()
    return extracted  # List of (frame_number, frame) tuples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True, help="Path to the video file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store output")
    args = parser.parse_args()

    output_dir = args.output_dir
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Check if video file exists
    video_path = args.video_path
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} does not exist.")
    
    # Example usage
    video_seconds, vide_time = video_length(video_path)
    print(f"Video duration: {video_seconds} seconds")

    good_frames = sample_good_frames(video_path)
    for frame_no, frame in good_frames:
        frame_path = os.path.join(output_dir, f"frame_{frame_no}.jpg")
        cv2.imwrite(str(frame_path), frame)


