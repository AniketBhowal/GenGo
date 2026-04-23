from faster_whisper import WhisperModel
modelsize="small"
model = WhisperModel(modelsize, device="cpu", compute_type="float32")  
segments, info = model.transcribe("audio.mp3", beam_size=5)

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))