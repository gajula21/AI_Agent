from typing import Dict, Deque
from collections import deque
from fastapi import WebSocket

# --- WebSocket Management (From Section 6) ---

class PlaybackState:
    """Track agent playback state for interruption handling"""
    def __init__(self):
        self.is_playing = False
        # We can add more here later, e.g. a queue of audio chunks
        
class ConnectionManager:
    """Manages active WebSocket connections and their states."""
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        # Buffer for INCOMING audio chunks
        self.audio_buffers: Dict[str, Deque[bytes]] = {} 
        self.playback_states: Dict[str, PlaybackState] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        self.audio_buffers[session_id] = deque() # Buffer for user's speech
        self.playback_states[session_id] = PlaybackState()
        print(f"✓ WebSocket connected: {session_id}")

    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
        if session_id in self.audio_buffers:
            del self.audio_buffers[session_id]
        if session_id in self.playback_states:
            del self.playback_states[session_id]
        print(f"✓ WebSocket disconnected: {session_id}")

    async def interrupt_playback(self, session_id: str):
        """Signals the client to stop playing agent audio."""
        state = self.playback_states.get(session_id)
        websocket = self.active_connections.get(session_id)
        
        if state and state.is_playing and websocket:
            state.is_playing = False
            try:
                # Send a JSON message to tell the client to stop
                await websocket.send_json({
                    "type": "stop_playback"
                })
                print(f"✓ [{session_id}] Sent interruption signal.")
            except Exception as e:
                print(f"✗ [{session_id}] Error sending interruption: {e}")

# Create a single global instance
manager = ConnectionManager()

# --- Audio Buffer Config (From Section 6) ---
CHUNK_SIZE = 4000  # ~0.5s @ 8kHz μ-law
SILENCE_THRESHOLD = 3  # number of silent chunks before finalizing