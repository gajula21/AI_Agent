import os
import uvicorn
import nest_asyncio
import threading
from pyngrok import ngrok
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import dotenv

# --- Local Imports ---
# Import the router from api.py
from api import router as api_router 
# Import the database initializer
from database import create_db_and_tables
# Import models to log their status
from services import device, tts_model, VAD_AVAILABLE, WHISPER_MODEL

# --- Load Environment Variables ---
# This loads your .env file (GOOGLE_API_KEY, NGROK_TOKEN)
dotenv.load_dotenv()

# --- Create Database ---
# This runs the Base.metadata.create_all(engine)
create_db_and_tables()

# --- Create FastAPI App ---
app = FastAPI(title="Medicare Voice Agent API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Include API Routes ---
# This adds all the @router endpoints from api.py to your main app
app.include_router(api_router)

# --- Startup Event (From Section 8) ---
@app.on_event("startup")
async def startup_event():
    """Logs model status on server start."""
    print("\n" + "="*70)
    print("✓ Medicare Voice Agent Backend Started")
    print("="*70)
    print(f"  • Whisper: {WHISPER_MODEL}")
    print(f"  • Device: {device}")
    print(f"  • TTS: {'Kokoro' if tts_model else 'Fallback'}")
    print(f"  • VAD: {'Enabled' if VAD_AVAILABLE else 'Disabled'}")
    print(f"  • Database: Connected (using {os.getenv('DATABASE_URL', 'sqlite')})")
    print(f"  • Streaming: ENABLED")
    print("="*70 + "\n")

# --- Main Run Function (From Section 10) ---
if __name__ == "__main__":
    nest_asyncio.apply()

    # NGROK_TOKEN = os.getenv("NGROK_TOKEN")
    # if not NGROK_TOKEN:
    #     print("✗ ERROR: NGROK_TOKEN not found. Please add it to your .env file.")
    # else:
    #     ngrok.set_auth_token(NGROK_TOKEN)
        
    #     # Run Uvicorn in a separate thread
    #     def run_server():
    #         uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

    #     server_thread = threading.Thread(target=run_server, daemon=True)
    #     server_thread.start()

    #     # Start ngrok tunnel
    #     try:
    #         public_url = ngrok.connect(8000)
    #         ngrok_url = public_url.public_url
    # print("\n" + "="*70)
    # print("🚀 SERVER RUNNING LOCALLY")
    # print("="*70)
    # print(f"✅ Your server is live and public!")
    # print(f"🌐 PUBLIC URL: {ngrok_url}")
    # print(f"📡 WebSocket URL: {ngrok_url.replace('https://', 'wss://')}/ws/voice-streaming/{{session_id}}")
    # print(f"📚 API Docs: {ngrok_url}/docs")
    # print("="*70)
    print("\n" + "="*70)
    print("🚀 SERVER RUNNING LOCALLY (NO NGROK)")
    print("="*70)
    print(f"✅ Your server is live on your local machine.")
    print(f"📡 WebSocket URL: ws://localhost:8000/ws/voice-streaming/{{session_id}}")
    print(f"📚 API Docs: http://localhost:8000/docs")
    print("="*70)

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")  
        #     # Keep the main thread alive to listen for Ctrl+C
        #     server_thread.join()
        # except Exception as e:
        #     print(f"✗ Error starting ngrok or server: {e}")
        # finally:
        #     ngrok.disconnectall()