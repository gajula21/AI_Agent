import io
import time
import base64
import re
from typing import Optional, List
from fastapi import (
    APIRouter, FastAPI, File, UploadFile, Form, HTTPException, 
    WebSocket, WebSocketDisconnect, Depends
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import func
import asyncio  # <-- ADD THIS IMPORT AT THE TOP

# Local Imports
from agent import MedicareAgent
from services import (
    transcribe_audio, synthesize_speech, detect_speech, 
    device, tts_model, VAD_AVAILABLE
)
from websocket_manager import manager, CHUNK_SIZE, SILENCE_THRESHOLD
from database import SessionLocal, Conversation

# --- API Router Setup ---
router = APIRouter()

# --- Agent Initialization ---
# This single agent instance is shared across all API calls
agent = MedicareAgent()

# --- Dependency for Database ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- API Models (From Section 7) ---
class MessageRequest(BaseModel):
    session_id: str
    message: str

class MessageResponse(BaseModel):
    session_id: str
    agent_response: str
    patient_info: dict

# --- Text Chunking (From Section 3) ---
def chunk_text_by_sentences(text: str, min_words: int = 10) -> list[str]:
    sentences = re.split(r'([.!?]+\s+)', text)
    chunks = []
    current_chunk = ""
    current_word_count = 0

    for i in range(0, len(sentences), 2):
        sentence = sentences[i] if i < len(sentences) else ""
        punctuation = sentences[i + 1] if i + 1 < len(sentences) else ""
        full_sentence = sentence + punctuation
        words = sentence.split()

        current_chunk += full_sentence
        current_word_count += len(words)

        if current_word_count >= min_words:
            chunks.append(current_chunk.strip())
            current_chunk = ""
            current_word_count = 0

    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks

# --- WebSocket Helper Function (NEW) ---
# async def stream_agent_with_tts(websocket: WebSocket, session_id: str, user_message: str):
#     """
#     Streams agent's LLM response, converting text chunks to audio chunks.
#     """
#     state = manager.playback_states.get(session_id)
#     if not state:
#         return

#     state.is_playing = True
#     chunk_id = 0
#     full_response = ""
#     chunk_buffer = ""

#     try:
#         async for text_chunk in agent.stream_response(session_id, user_message):
#             if not state.is_playing:
#                 print(f"✓ [{session_id}] Playback interrupted, stopping LLM stream.")
#                 break # Stop generating if interrupted

#             chunk_buffer += text_chunk
#             full_response += text_chunk

#             # Check if we have a natural sentence break or enough words
#             if any(p in text_chunk for p in ".!?") or len(chunk_buffer.split()) > 15:
                
#                 audio_chunk = synthesize_speech(chunk_buffer, output_format="mulaw")
                
#                 if not state.is_playing: break # Check again before sending

#                 await websocket.send_json({
#                     "type": "audio_chunk",
#                     "chunk_id": chunk_id,
#                     "text": chunk_buffer,
#                     "audio": base64.b64encode(audio_chunk).decode('utf-8'),
#                     "final": False
#                 })
                
#                 chunk_buffer = ""
#                 chunk_id += 1

#         # Send any remaining text
#         if chunk_buffer.strip() and state.is_playing:
#             audio_chunk = synthesize_speech(chunk_buffer, output_format="mulaw")
#             await websocket.send_json({
#                 "type": "audio_chunk",
#                 "chunk_id": chunk_id,
#                 "text": chunk_buffer,
#                 "audio": base64.b64encode(audio_chunk).decode('utf-8'),
#                 "final": True
#             })

#     except WebSocketDisconnect:
#         print(f"✓ [{session_id}] Client disconnected during TTS stream.")
#         state.is_playing = False
#     except Exception as e:
#         print(f"✗ [{session_id}] Error in TTS stream: {e}")
#         state.is_playing = False
    
#     state.is_playing = False

# In api.py

...

# Replace the old stream_agent_with_tts function with this:
async def stream_agent_with_tts(websocket: WebSocket, session_id: str, user_message: str):
    """
    Streams agent's LLM response, converting text chunks to audio chunks.
    
    FIXED: Runs blocking 'synthesize_speech' in a separate thread
    to prevent deadlocks.
    """
    state = manager.playback_states.get(session_id)
    if not state:
        return

    state.is_playing = True
    chunk_id = 0
    chunk_buffer = ""

    try:
        async for text_chunk in agent.stream_response(session_id, user_message):
            if not state.is_playing:
                print(f"✓ [{session_id}] Playback interrupted, stopping LLM stream.")
                break # Stop generating if interrupted

            chunk_buffer += text_chunk

            # Check if we have a natural sentence break or enough words
            if any(p in text_chunk for p in ".!?") or len(chunk_buffer.split()) > 15:
                
                text_to_speak = chunk_buffer
                chunk_buffer = "" # Clear buffer immediately

                # --- THIS IS THE FIX ---
                # Run the slow, blocking TTS in a separate thread
                audio_chunk = await asyncio.to_thread(
                    synthesize_speech, text_to_speak, output_format="mulaw"
                )
                
                if not state.is_playing: break # Check again before sending

                await websocket.send_json({
                    "type": "audio_chunk",
                    "chunk_id": chunk_id,
                    "text": text_to_speak,
                    "audio": base64.b64encode(audio_chunk).decode('utf-8'),
                    "final": False
                })
                
                chunk_id += 1

        # Send any remaining text
        if chunk_buffer.strip() and state.is_playing:
            
            # --- THIS IS THE FIX (applied here too) ---
            audio_chunk = await asyncio.to_thread(
                synthesize_speech, chunk_buffer, output_format="mulaw"
            )
            
            await websocket.send_json({
                "type": "audio_chunk",
                "chunk_id": chunk_id,
                "text": chunk_buffer,
                "audio": base64.b64encode(audio_chunk).decode('utf-8'),
                "final": True
            })

    except WebSocketDisconnect:
        print(f"✓ [{session_id}] Client disconnected during TTS stream.")
        state.is_playing = False
    except Exception as e:
        print(f"✗ [{session_id}] Error in TTS stream: {e}")
        state.is_playing = False
    
    state.is_playing = False
# --- API Endpoints (From Section 8, now using @router) ---

@router.get("/")
async def root():
    """Health check"""
    return {
        "status": "running",
        "services": {
            "whisper": "loaded",
            "device": device,
            "kokoro": "loaded" if tts_model else "fallback",
            "agent": "loaded",
            "vad": "loaded" if VAD_AVAILABLE else "not available",
            "database": "connected", # Simplified, DB check is on startup
            "streaming": "enabled"
        }
    }

# --- WebSocket Endpoint (Primary) ---
# @router.websocket("/ws/voice-streaming/{session_id}")
# async def websocket_voice_streaming(websocket: WebSocket, session_id: str):
#     """
#     Main WebSocket for real-time, streaming, interruptible voice conversation.
#     """
#     await manager.connect(session_id, websocket)
    
#     try:
#         # 1. Send Greeting
#         await stream_agent_with_tts(websocket, session_id, "")

#         # 2. Main Conversation Loop
#         audio_buffer = bytearray()
#         speech_buffer = manager.audio_buffers[session_id]
#         silence_counter = 0

#         while True:
#             data = await websocket.receive_bytes()
#             audio_buffer.extend(data)

#             # Process in defined chunks
#             while len(audio_buffer) >= CHUNK_SIZE:
#                 chunk = audio_buffer[:CHUNK_SIZE]
#                 audio_buffer = audio_buffer[CHUNK_SIZE:]

#                 has_speech = detect_speech(chunk)

#                 if has_speech:
#                     state = manager.playback_states.get(session_id)
#                     if state and state.is_playing:
#                         # User interrupted!
#                         await manager.interrupt_playback(session_id)
                    
#                     speech_buffer.append(chunk)
#                     silence_counter = 0
#                 else:
#                     silence_counter += 1

#                 # If silence threshold hit and we have speech, transcribe
#                 if silence_counter >= SILENCE_THRESHOLD and speech_buffer:
#                     combined_audio = b''.join(speech_buffer)
#                     speech_buffer.clear()
#                     silence_counter = 0

#                     transcript = transcribe_audio(combined_audio, source_format="mulaw")
                    
#                     if transcript.strip():
#                         print(f"✓ [{session_id}] User said: {transcript}")
#                         await websocket.send_json({
#                             "type": "transcript",
#                             "text": transcript
#                         })
#                         # 3. Get Agent's Streaming Response
#                         await stream_agent_with_tts(websocket, session_id, transcript)

#     except WebSocketDisconnect:
#         print(f"✓ [{session_id}] WebSocket disconnected.")
#     except Exception as e:
#         print(f"✗ [{session_id}] WebSocket Error: {e}")
#     finally:
#         # Save call to DB and clean up memory
#         agent.end_call(session_id, "completed")
#         manager.disconnect(session_id)
# In api.py, replace the whole websocket_voice_streaming function

# In api.py, replace your websocket_voice_streaming function with this:

@router.websocket("/ws/voice-streaming/{session_id}")
async def websocket_voice_streaming(websocket: WebSocket, session_id: str):
    """
    Main WebSocket for real-time, streaming, interruptible voice conversation.
    
    FIXED: Now uses an all-JSON communication protocol.
    """
    await manager.connect(session_id, websocket)
    
    try:
        # 1. Send Greeting
        await stream_agent_with_tts(websocket, session_id, "")


        # 2. Main Conversation Loop
        audio_buffer = bytearray()
        speech_buffer = manager.audio_buffers[session_id]
        silence_counter = 0

        while True:
            # Always receive JSON, never raw bytes
            data = await websocket.receive_json()
            
            if data["type"] == "audio_in":
                # Client sent us audio
                audio_bytes = base64.b64decode(data["audio"])
                audio_buffer.extend(audio_bytes)
            
            # (You could add other message types here, like "keep_alive")

            # Process in defined chunks
            while len(audio_buffer) >= CHUNK_SIZE:
                chunk = audio_buffer[:CHUNK_SIZE]
                audio_buffer = audio_buffer[CHUNK_SIZE:]

                has_speech = detect_speech(chunk)

                if has_speech:
                    state = manager.playback_states.get(session_id)
                    if state and state.is_playing:
                        await manager.interrupt_playback(session_id)
                    
                    speech_buffer.append(chunk)
                    silence_counter = 0
                else:
                    silence_counter += 1

                # If silence threshold hit and we have speech, transcribe
                if silence_counter >= SILENCE_THRESHOLD and speech_buffer:
                    combined_audio = b''.join(speech_buffer)
                    speech_buffer.clear()
                    silence_counter = 0

                    transcript = transcribe_audio(combined_audio, source_format="mulaw")
                    
                    if transcript.strip():
                        print(f"✓ [{session_id}] User said: {transcript}")
                        await websocket.send_json({
                            "type": "transcript",
                            "text": transcript
                        })
                        # 3. Get Agent's Streaming Response
                        await stream_agent_with_tts(websocket, session_id, transcript)

    except WebSocketDisconnect:
        print(f"✓ [{session_id}] WebSocket disconnected.")
    except Exception as e:
        print(f"✗ [{session_id}] WebSocket Error: {e}")
        import traceback
        traceback.print_exc() # Print full traceback
    finally:
        # Save call to DB and clean up memory
        agent.end_call(session_id, "completed")
        manager.disconnect(session_id)
# --- Other HTTP Endpoints ---

# @router.post("/api/text-message", response_model=MessageResponse)
# async def process_text_message(request: MessageRequest):
#     """Process a single text message (for debugging)"""
#     try:
#         # This is a non-streaming version, so we need a different agent method
#         # For simplicity, we'll just stream and collect
#         full_response = ""
#         async for chunk in agent.stream_response(request.session_id, request.message):
#             full_response += chunk
        
#         patient_info = agent.get_patient_info(request.session_id)

#         return MessageResponse(
#             session_id=request.session_id,
#             agent_response=full_response,
#             patient_info=patient_info
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# In api.py, replace the old process_text_message with this:

@router.post("/api/text-message", response_model=MessageResponse)
async def process_text_message(request: MessageRequest):
    """Process a single text message (for debugging)"""
    try:
        # Call the new synchronous method in the agent
        agent_response = agent.process_text(request.session_id, request.message)
        
        # Get the updated patient info
        patient_info = agent.get_patient_info(request.session_id)

        return MessageResponse(
            session_id=request.session_id,
            agent_response=agent_response,
            patient_info=patient_info
        )
    except Exception as e:
        print(f"✗ Error in /api/text-message: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/synthesize")
async def text_to_speech(text: str = Form(...), format: str = Form("wav")):
    """Convert text to speech"""
    try:
        audio_bytes = synthesize_speech(text, output_format=format)
        media_type = "audio/basic" if format == "mulaw" else "audio/wav"
        return StreamingResponse(io.BytesIO(audio_bytes), media_type=media_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/transcribe")
async def speech_to_text(audio: UploadFile = File(...), format: str = Form("webm")):
    """Convert speech to text"""
    try:
        audio_bytes = await audio.read()
        transcript = transcribe_audio(audio_bytes, source_format=format)
        return {"transcript": transcript}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/patient-info/{session_id}")
async def get_patient_info_endpoint(session_id: str):
    """Get patient information"""
    try:
        patient_info = agent.get_patient_info(session_id)
        if not patient_info:
             raise HTTPException(status_code=404, detail="Patient info not found")
        return {"session_id": session_id, "patient_info": patient_info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/end-call/{session_id}")
async def end_call_endpoint(session_id: str, reason: str = Form("manual")):
    """Manually end a call and save to database"""
    try:
        agent.end_call(session_id, reason)
        return {"status": "success", "session_id": session_id, "reason": reason}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Analytics Endpoints (FIXED) ---

@router.get("/api/analytics/active-calls")
async def get_active_calls():
    """Get list of active calls from agent's memory"""
    try:
        active_calls = agent.get_active_calls()
        return {"active_calls": active_calls, "count": len(active_calls)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/analytics/conversation/{session_id}")
async def get_conversation_history(session_id: str, db: Session = Depends(get_db)):
    """Get full conversation transcript from the DB"""
    try:
        convo = db.query(Conversation).filter_by(session_id=session_id).first()
        if not convo:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        return {
            "session_id": session_id,
            "status": convo.status,
            "started_at": convo.started_at,
            "ended_at": convo.ended_at,
            "turn_count": convo.total_turns,
            "turns": convo.conversation_json,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/analytics/stats")
async def get_stats(db: Session = Depends(get_db)):
    """Get overall statistics (FIXED to use Conversation table)"""
    try:
        total_calls = db.query(func.count(Conversation.session_id)).scalar()
        active_calls = len(agent.get_active_calls())
        
        completed_calls = db.query(func.count(Conversation.session_id)).filter(
            Conversation.status == "completed"
        ).scalar()
        
        transferred_calls = db.query(func.count(Conversation.session_id)).filter(
            Conversation.status == "transferred"
        ).scalar()

        # Count how many forms got a name AND interest
        complete_forms = db.query(func.count(Conversation.session_id)).filter(
            Conversation.customer_name.isnot(None),
            Conversation.interested == True
        ).scalar()

        completion_rate = (completed_calls / total_calls * 100) if total_calls > 0 else 0

        return {
            "total_calls": total_calls,
            "active_calls": active_calls,
            "completed_calls": completed_calls,
            "transferred_calls": transferred_calls,
            "complete_forms": complete_forms,
            "completion_rate": round(completion_rate, 1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))