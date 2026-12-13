from scenedetect import detect, ContentDetector
from pathlib import Path
import os
from moviepy import VideoFileClip
import argparse

"""
Convert video files to mp4.
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", help="directory")
    
    args = parser.parse_args()

    print(f"Initial Number of Files: {args.dir}")

    # convert file to mp4
    for vid in os.listdir(args.dir):
        vid_path = os.path.join(args.dir, vid)
        if vid_path.split(".")[1] != "mp4":
            # Load the AVI file
            clip = VideoFileClip(vid_path)

            # Write it out as MP4
            clip.write_videofile(f"{vid_path.split(".")[0]}.mp4", codec="libx264")
    
    print(f"Converted all files to mp4.")

    # remove all non-mp4 files
    for vid in os.listdir(args.dir):
        vid_path = os.path.join(args.dir, vid)
        if vid_path.split(".")[1] != "mp4":
            os.remove(vid_path)

    print(f"Removed all non-mp4 files.")

    print(f"Number of Files After: {args.dir}")