import asyncio
import websockets
import pyaudio
import audioop
import base64
import json  # <-- FIX #1: Import json
import threading

# --- Config ---
WEBSOCKET_URL = "ws://localhost:8000/ws/voice-streaming/my-local-test"
CHUNK = 4000
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
TARGET_RATE = 8000

# --- PyAudio Setup ---
p = pyaudio.PyAudio()
audio_queue = asyncio.Queue()

def mic_callback(in_data, frame_count, time_info, status):
    resampled_data, _ = audioop.ratecv(in_data, 2, CHANNELS, RATE, TARGET_RATE, None)
    mulaw_data = audioop.lin2ulaw(resampled_data, 2)
    try:
        audio_queue.put_nowait(mulaw_data)
    except asyncio.QueueFull:
        pass
    return (in_data, pyaudio.paContinue)

stream_in = p.open(format=FORMAT,
                   channels=CHANNELS,
                   rate=RATE,
                   input=True,
                   frames_per_buffer=CHUNK * 2,
                   stream_callback=mic_callback)

stream_out = p.open(format=pyaudio.paInt16,
                    channels=CHANNELS,
                    rate=TARGET_RATE,
                    output=True)

# --- WebSocket Tasks ---

async def send_audio(websocket):
    """Task to send audio from the queue to the websocket."""
    print("✓ Send task started. Talk into your mic.")
    try:
        while True:
            mulaw_data = await audio_queue.get()
            encoded_audio = base64.b64encode(mulaw_data).decode('utf-8')
            
            message = {
                "type": "audio_in",
                "audio": encoded_audio
            }
            
            # --- FIX #1: Use await websocket.send(json.dumps(...)) ---
            await websocket.send(json.dumps(message))
            
            audio_queue.task_done()
            
    except asyncio.CancelledError:
        print("✓ Send task stopped.")
    except Exception as e:
        print(f"✗ Error in send_audio: {e}")


async def receive_audio(websocket):
    """Task to receive audio from the websocket and play it."""
    print("✓ Receive task started. Waiting for agent...")
    try:
        while True:
            message = await websocket.recv()
            data = json.loads(message)

            if data["type"] == "audio_chunk":
                print(f"[Agent]: {data['text']}")
                audio_b64 = data["audio"]
                mulaw_data = base64.b64decode(audio_b64)
                pcm_data = audioop.ulaw2lin(mulaw_data, 2)
                stream_out.write(pcm_data)
            
            elif data["type"] == "transcript":
                print(f"[You said]: {data['text']}")
                
            elif data["type"] == "stop_playback":
                print("-- [Agent Playback Interrupted] --")

    except websockets.exceptions.ConnectionClosed as e:
        print(f"✓ Connection closed: {e}")
    except asyncio.CancelledError:
        print("✓ Receive task stopped.")
    except Exception as e:
        print(f"✗ Error in receive_audio: {e}")


async def main():
    """Main function to connect and run tasks."""
    print(f"Connecting to {WEBSOCKET_URL}...")
    try:
        async with websockets.connect(WEBSOCKET_URL) as websocket:
            print("✓ Connected! Starting audio streams...")
            
            stream_in.start_stream()
            
            # --- FIX #2: Correctly create both tasks ---
            send_task = asyncio.create_task(send_audio(websocket))
            receive_task = asyncio.create_task(receive_audio(websocket))
            
            # Wait for both tasks to complete
            await asyncio.gather(send_task, receive_task)
            
    except Exception as e:
        print(f"✗ Failed to connect or run: {e}")
    finally:
        # Cleanup
        print("Cleaning up streams...")
        stream_in.stop_stream()
        stream_in.close()
        stream_out.stop_stream()
        stream_out.close()
        p.terminate()

if __name__ == "__main__":
    print("--- Starting Real-time Voice Client ---")
    print("--- Press CTRL+C to stop ---")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n✓ User stopped client.")