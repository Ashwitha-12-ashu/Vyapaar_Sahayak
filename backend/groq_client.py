
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize Groq client
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# ==========================================
# 1. AI CHAT
# ==========================================

def get_ai_response(message, system_prompt=None):

    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")

    messages = [
        {
            "role": "system",
            "content": system_prompt or
            "You are a helpful multilingual AI assistant. "
            "Respond clearly in the user's language."
        },
        {
            "role": "user",
            "content": message
        }
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.7,
        max_completion_tokens=1024
    )

    return response.choices[0].message.content


# ==========================================
# 2. SPEECH TO TEXT (WHISPER)
# ==========================================

def transcribe_audio(audio_file, filename="recording.webm", language=None):

    """
    Convert recorded audio into text.

    Supported language codes:
    English = en
    Hindi   = hi
    Telugu  = te

    language=None enables automatic language detection.
    """

    if not audio_file:
        raise ValueError("Audio file is empty.")

    params = {
        "file": (filename, audio_file),
        "model": "whisper-large-v3",
        "response_format": "json"
    }

    if language:
        params["language"] = language

    transcription = client.audio.transcriptions.create(**params)

    return transcription.text


# ==========================================
# 3. COMPLETE VOICE CHAT
# ==========================================

def voice_chat(audio_file, filename="recording.webm", language=None):

    # Convert audio into text
    transcript = transcribe_audio(
        audio_file,
        filename,
        language
    )

    # Generate AI response
    answer = get_ai_response(transcript)

    return {
        "transcript": transcript,
        "response": answer
    }


# ==========================================
# 4. TEST CONNECTION
# ==========================================

def test_groq_connection():

    try:
        response = get_ai_response("Say hello in one sentence.")
        print("Groq API connected successfully!")
        print("AI Response:", response)
        return True

    except Exception as error:
        print("Groq API connection failed:", str(error))
        return False
