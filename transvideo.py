import os
import shutil
from moviepy.editor import VideoFileClip
from faster_whisper import WhisperModel

def transcribe_video(video_path, model_size="medium.en", device="cpu", compute_type="float32"):
    """
    Transcribes a video file by first extracting its audio and then
    using the faster-whisper model for transcription.
    
    Args:
        video_path (str): The path to the input video file.
        model_size (str): The name of the Whisper model to use.
        device (str): The device to run the model on ('cpu' or 'cuda').
        compute_type (str): The compute type for the model.
    """
    
    # 1. Check if the video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        return

    # 2. Extract audio from the video
    audio_output_path = "extracted_audio.wav"
    try:
        print("Extracting audio from video...")
        video_clip = VideoFileClip(video_path)
        video_clip.audio.write_audiofile(audio_output_path, codec='pcm_s16le', fps=16000)
        video_clip.close()
        print(f"Audio extracted successfully to '{audio_output_path}'")
    except Exception as e:
        print(f"Error extracting audio: {e}")
        # Clean up the partial audio file if it was created
        if os.path.exists(audio_output_path):
            os.remove(audio_output_path)
        return

    # 3. Transcribe the extracted audio
    try:
        print(f"Loading Whisper model: {model_size}...")
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("Transcribing audio...")
        segments, info = model.transcribe(audio_output_path, beam_size=5)

        print("\nTranscription complete. Detected language '%s' with probability %f" % (info.language, info.language_probability))
        print("--- Transcription ---")
        for segment in segments:
            print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

    except Exception as e:
        print(f"An error occurred during transcription: {e}")
    finally:
        # 4. Clean up the extracted audio file
        print(f"\nCleaning up '{audio_output_path}'...")
        if os.path.exists(audio_output_path):
            os.remove(audio_output_path)

if __name__ == "__main__":
    # Specify the path to your video file
    video_file = "vid.mp4"
    transcribe_video(video_file)