import os
import io
import audioop
import numpy as np
import soundfile as sf
import torch
from pydub import AudioSegment
from transformers import pipeline
from transformers.utils import is_flash_attn_2_available
from fastapi import HTTPException
from scipy import signal # Keep scipy import here

# --- VAD Setup (From Section 5) ---
try:
    from silero_vad import load_silero_vad
    vad_model = load_silero_vad()
    VAD_AVAILABLE = True
    print("✓ VAD model loaded")
except ImportError:
    vad_model = None
    VAD_AVAILABLE = False
    print("⚠️ Silero VAD not available. VAD will be skipped.")

# --- Model Configuration (From Section 7) ---
KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"
WHISPER_MODEL = "openai/whisper-large-v3-turbo"

# --- Model Loading (From Section 7) ---
print("Loading Whisper Pipeline...")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

use_flash_attn = is_flash_attn_2_available()
model_kwargs = {"attn_implementation": "flash_attention_2"} if use_flash_attn else {"attn_implementation": "sdpa"}

print(f"  Device: {device}")
print(f"  Attention: {'Flash Attention 2' if use_flash_attn else 'SDPA'}")

whisper_pipeline = pipeline(
    "automatic-speech-recognition",
    model=WHISPER_MODEL,
    torch_dtype=torch_dtype,
    device=device,
    model_kwargs=model_kwargs,
)
print("✓ Whisper Pipeline loaded")

# Load Kokoro TTS
print("Loading Kokoro TTS...")
try:
    from kokoro import KPipeline
    tts_model = KPipeline(lang_code=KOKORO_LANG)
    print(f"✓ Kokoro loaded (voice: {KOKORO_VOICE}, lang: {KOKORO_LANG})")
except Exception as e:
    print(f"⚠️ Kokoro error: {e}. TTS will use silent fallback.")
    tts_model = None

# --- Audio Processing Functions (From Section 4) ---

def transcribe_audio(audio_bytes: bytes, source_format: str = "webm") -> str:
    """
    Convert audio bytes to text - supports WebM (browser) and μ-law (Vicidial)
    """
    try:
        if source_format == "mulaw":
            # Vicidial sends μ-law @ 8kHz
            pcm_data = audioop.ulaw2lin(audio_bytes, 2)  # 2 = 16-bit
            audio = AudioSegment(
                data=pcm_data,
                sample_width=2,  # 16-bit
                frame_rate=8000, # Vicidial rate
                channels=1
            )
        else:
            # Browser WebM/Opus
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))

        # Resample to 16kHz mono for Whisper
        audio = audio.set_frame_rate(16000).set_channels(1)

        # Export to WAV in memory
        wav_buffer = io.BytesIO()
        audio.export(wav_buffer, format="wav")
        wav_buffer.seek(0)

        # Read with soundfile
        audio_array, sample_rate = sf.read(wav_buffer)
        audio_array = audio_array.astype(np.float32)

        # Normalize
        max_val = np.abs(audio_array).max()
        if max_val > 0:
            audio_array = audio_array / max_val
        
        # This check is likely redundant now but safe to keep
        if sample_rate != 16000:
            num_samples = int(len(audio_array) * 16000 / sample_rate)
            audio_array = signal.resample(audio_array, num_samples)

        # Run Whisper pipeline
        result = whisper_pipeline(
            audio_array,
            return_timestamps=True,
            generate_kwargs={"language": "english", "task": "transcribe"}
        )
        return result["text"].strip()

    except Exception as e:
        print(f"✗ Transcription error: {e}")
        import traceback
        traceback.print_exc()
        # Don't raise HTTPException here, just return empty
        return ""


def synthesize_speech(text: str, voice: str = None, output_format: str = "wav") -> bytes:
    """
    Convert text to speech. Fallbacks to silence on error.
    """
    if voice is None:
        voice = KOKORO_VOICE

    try:
        if tts_model is None:
            raise Exception("TTS model is not loaded")

        generator = tts_model(text, voice=voice)
        audio_chunks = [chunk for _, _, chunk in generator]

        if audio_chunks:
            audio = np.concatenate(audio_chunks)
            sample_rate = 24000 # Kokoro default SR
        else:
            raise Exception("TTS generated no audio chunks")

    except Exception as e:
        print(f"✗ TTS Error: {e}, using silent fallback")
        sample_rate = 24000
        duration = max(1.0, len(text.split()) * 0.3) # Estimated duration
        samples = int(duration * sample_rate)
        audio = np.zeros(samples, dtype=np.float32) # Generate silence

    # --- Format Conversion ---
    try:
        if output_format == "mulaw":
            # Convert to μ-law for Vicidial
            # 1. Convert float32 to 16-bit PCM
            pcm_data = (audio * 32767).astype(np.int16).tobytes()
            
            # 2. Use AudioSegment to resample to 8kHz
            audio_seg = AudioSegment(
                data=pcm_data,
                sample_width=2,
                frame_rate=sample_rate,
                channels=1
            )
            audio_seg_8khz = audio_seg.set_frame_rate(8000)
            pcm_data_8khz = audio_seg_8khz.raw_data

            # 3. Encode 16-bit PCM @ 8kHz to μ-law
            mulaw_data = audioop.lin2ulaw(pcm_data_8khz, 2)
            return mulaw_data
        else:
            # WAV export for browser
            buffer = io.BytesIO()
            sf.write(buffer, audio, sample_rate, format='WAV')
            buffer.seek(0)
            return buffer.read()
            
    except Exception as e:
        print(f"✗ Audio format conversion error: {e}")
        # Return empty bytes if conversion fails
        return b""


# --- VAD Function (From Section 5) ---

# def detect_speech(audio_bytes: bytes, sample_rate: int = 8000) -> bool:
#     """
#     Detect if audio contains speech. Assumes 8kHz μ-law input.
#     """
#     if not VAD_AVAILABLE or vad_model is None:
#         return True  # Fallback: assume speech if VAD is broken

#     try:
#         # 1. Decode μ-law to 16-bit PCM
#         pcm_data = audioop.ulaw2lin(audio_bytes, 2)
#         audio_array = np.frombuffer(pcm_data, dtype=np.int16)

#         # 2. Normalize to float32
#         audio_float = audio_array.astype(np.float32) / 32768.0

#         # 3. Convert to tensor
#         audio_tensor = torch.from_numpy(audio_float)

#         # 4. Resample to 16kHz (VAD expects 16kHz)
#         # Note: This is slow. For production, you might batch this.
#         from torchaudio.transforms import Resample
#         resampler = Resample(orig_freq=sample_rate, new_freq=16000)
#         audio_tensor_16k = resampler(audio_tensor)

#         # 5. Get speech probability
#         speech_prob = vad_model(audio_tensor_16k, 16000).item()
        
#         return speech_prob > 0.5 # Threshold

#     except Exception as e:
#         print(f"✗ VAD error: {e}")
#         return True  # Fallback: assume speech


# In services.py, replace the entire detect_speech function with this:

def detect_speech(audio_bytes: bytes, sample_rate: int = 8000) -> bool:
    """
    Detect if audio contains speech. Assumes 8kHz μ-law input.
    
    FIXED: Iterates over the audio in 512-sample chunks for VAD.
    """
    if not VAD_AVAILABLE or vad_model is None:
        return True  # Fallback: assume speech if VAD is broken

    try:
        # 1. Decode μ-law to 16-bit PCM
        pcm_data = audioop.ulaw2lin(audio_bytes, 2)
        audio_array = np.frombuffer(pcm_data, dtype=np.int16)

        # 2. Normalize to float32
        audio_float = audio_array.astype(np.float32) / 32768.0

        # 3. Convert to tensor
        audio_tensor = torch.from_numpy(audio_float)

        # 4. Resample to 16kHz (VAD expects 16kHz)
        from torchaudio.transforms import Resample
        resampler = Resample(orig_freq=sample_rate, new_freq=16000)
        audio_tensor_16k = resampler(audio_tensor) # This is 8000 samples long

        # --- THIS IS THE FIX ---
        # The VAD model must be fed in chunks of 512 samples (for 16kHz)
        VAD_CHUNK_SIZE = 512
        
        # Iterate over the resampled audio tensor in 512-sample chunks
        for i in range(0, len(audio_tensor_16k), VAD_CHUNK_SIZE):
            chunk = audio_tensor_16k[i : i + VAD_CHUNK_SIZE]
            
            # Pad the last chunk if it's smaller than 512
            if chunk.shape[0] < VAD_CHUNK_SIZE:
                padding = torch.zeros(VAD_CHUNK_SIZE - chunk.shape[0])
                chunk = torch.cat([chunk, padding])
            
            # Get speech probability for this small chunk
            speech_prob = vad_model(chunk, 16000).item()

            # If speech is detected in *any* chunk, we can return True immediately
            if speech_prob > 0.5:
                return True
                
        # If we looped through all chunks and found no speech
        return False

    except Exception as e:
        print(f"✗ VAD error: {e}")
        return True  # Fallback: assume speech