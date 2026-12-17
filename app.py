import time
import os
import re
import sys
import uuid
import subprocess
import math
from collections import Counter
from pathlib import Path

import yt_dlp

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from faster_whisper import WhisperModel

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


# Keep non-ASCII transcription output from failing on Windows consoles
# that use a legacy code page. The web response remains full Unicode.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="backslashreplace")


# =========================================================
# FLASK CONFIGURATION
# =========================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


# =========================================================
# APPLICATION SETTINGS
# =========================================================

DEFAULT_LANGUAGE = "auto"

# Render's free instance has limited memory; larger models need a paid plan.
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL_NAME", "tiny")

SUPPORTED_LANGUAGES = {
    "auto", "en", "hi", "pa", "ur",
    "fr", "es", "de", "ta", "te",
    "bn", "mr", "gu"
}

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".mp4",
    ".mpeg", ".mpga", ".webm",
    ".ogg", ".flac", ".mov", ".mkv"
}


# =========================================================
# LOAD WHISPER MODEL
# =========================================================

print("\nLoading Whisper model...")

whisper_model = WhisperModel(
    WHISPER_MODEL_NAME,
    device="cpu",
    compute_type="int8",
    cpu_threads=2,
    num_workers=1
)

print("Whisper model loaded successfully!")


# =========================================================
# TEXT UTILITIES
# =========================================================

def clean_text(text):

    if not text:
        return ""

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def has_meaningful_text(text):

    if not text:
        return False

    return bool(re.search(r"[^\W\d_]", text, re.UNICODE))


def split_sentences(text):

    sentences = re.split(
        r"(?<=[.!?।॥])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# =========================================================
# HINDI TO ROMAN HINDI
# =========================================================

# This is approximate transliteration.
# It does not translate Hindi into English meaning.

COMMON_HINDI_WORDS = {
    "mai": "main",
    "mai.n": "main",
    "maiM": "main",
    "hai.n": "hain",
    "haim": "hain",
    "hUM": "hoon",
    "huun": "hoon",
    "nahIM": "nahi",
    "nahii": "nahi",
    "kyA": "kya",
    "kyaa": "kya",
    "kaise": "kaise",
    "kaisaa": "kaisa",
    "achchhA": "achha",
    "achchhaa": "achha",
    "bahU": "bahu",
    "bahuu": "bahu",
    "shAdI": "shaadi",
    "shaadii": "shaadi",
    "yakiin": "yakeen",
    "yakIn": "yakeen",
    "khaandaan": "khandaan",
    "kha.nDaan": "khandaan"
}


def normalize_roman_word(word):

    original = word

    lower_word = word.lower()

    replacements = {
        "mai.n": "main",
        "hai.n": "hain",
        "huu.n": "hoon",
        "nahii.n": "nahi",
        "kyaa": "kya",
        "shaadii": "shaadi",
        "bahuu": "bahu",
        "achchhaa": "achha",
        "achchhii": "achhi"
    }

    if lower_word in replacements:
        return replacements[lower_word]

    return original


def convert_to_roman_hindi(text):

    if not text:
        return ""

    def convert_match(match):

        hindi_text = match.group(0)

        try:

            roman = transliterate(
                hindi_text,
                sanscript.DEVANAGARI,
                sanscript.ITRANS
            )

            # Remove ITRANS technical capitalization.
            roman = roman.lower()

            roman = roman.replace("~", "")
            roman = roman.replace("^", "")

            # Normalize some common Hindi forms.
            roman = normalize_roman_word(roman)

            return roman

        except Exception as e:

            print("Roman Hindi conversion error:", e)

            return hindi_text

    return re.sub(
        r"[\u0900-\u097F]+",
        convert_match,
        text
    )


# =========================================================
# AUDIO PREPROCESSING
# =========================================================

def preprocess_audio(file_path):

    print("\nPreprocessing audio...")

    output_path = str(
        UPLOAD_FOLDER / f"processed_{uuid.uuid4().hex}.wav"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(file_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_path
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Audio preprocessing failed. "
            "Check FFmpeg installation. "
            + result.stderr[-500:]
        )

    if not os.path.exists(output_path):
        raise FileNotFoundError(
            "Processed audio file was not created."
        )

    print("Audio preprocessing completed.")

    return output_path


# =========================================================
# KEYWORD EXTRACTION
# =========================================================

HINDI_STOPWORDS = {
    "hai", "hain", "tha", "thi", "the",
    "aur", "ki", "ka", "ke", "ko",
    "se", "me", "mein", "main", "hum",
    "tum", "aap", "ye", "yeh", "wo",
    "woh", "to", "toh", "bhi", "nahi",
    "nahin", "kya", "jo", "par",
    "ek", "is", "us", "kar", "raha",
    "rahi", "rahe", "ho", "hoon"
}

ENGLISH_STOPWORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been",
    "before", "being", "but", "by", "can", "could", "did", "do",
    "does", "during", "each", "for", "from", "had", "has", "have",
    "he", "her", "here", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "may", "might", "more",
    "most", "my", "no", "not", "of", "on", "or", "our", "out",
    "over", "she", "should", "so", "some", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "up", "us", "was",
    "we", "were", "what", "when", "where", "which", "while", "who",
    "why", "will", "with", "would", "you", "your"
}


def tokenize_text(text):

    return re.findall(
        r"(?u)\b\w+\b",
        text.casefold()
    )


def extract_keywords(text, language="en", top_n=10):

    if not has_meaningful_text(text):
        return []

    if language == "en":
        stop_words = ENGLISH_STOPWORDS
    elif language == "hi":
        stop_words = HINDI_STOPWORDS
    else:
        stop_words = set()

    counts = Counter(
        word
        for word in tokenize_text(text)
        if word not in stop_words and len(word) > 1
    )

    return [
        word
        for word, _ in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0])
        )[:top_n]
    ]


# =========================================================
# EXTRACTIVE SUMMARIZATION
# =========================================================

def extractive_summary(text, max_sentences=3, language="en"):

    sentences = split_sentences(text)

    if not sentences:
        return "No summary available."

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    if language == "en":
        stop_words = ENGLISH_STOPWORDS
    elif language == "hi":
        stop_words = HINDI_STOPWORDS
    else:
        stop_words = set()

    sentence_tokens = [
        [
            word
            for word in tokenize_text(sentence)
            if word not in stop_words
        ]
        for sentence in sentences
    ]

    document_frequency = Counter()
    for words in sentence_tokens:
        document_frequency.update(set(words))

    sentence_count = len(sentences)
    scores = []
    for words in sentence_tokens:
        if not words:
            scores.append(0)
            continue

        score = sum(
            math.log(
                (sentence_count + 1)
                / (document_frequency[word] + 1)
            ) + 1
            for word in words
        )
        scores.append(score / math.sqrt(len(words)))

    if not any(scores):
        return " ".join(sentences[:max_sentences])

    selected = sorted(
        range(len(sentences)),
        key=lambda index: (-scores[index], index)
    )[:max_sentences]
    selected.sort()

    return " ".join(sentences[index] for index in selected)


# =========================================================
# SUMMARIZATION
# =========================================================

def summarize_text(text, language="en"):

    text = clean_text(text)

    if not has_meaningful_text(text):
        return "No meaningful speech was recognized."

    word_count = len(text.split())

    # Short clips should still get a summary.
    if word_count < 30:
        return extractive_summary(
            text,
            max_sentences=2,
            language=language
        )

    # Non-English: extractive summary in original language.
    if language != "en":

        print(
            "Generating non-English extractive summary..."
        )

        return extractive_summary(
            text,
            max_sentences=4,
            language=language
        )

    return extractive_summary(
        text,
        max_sentences=3,
        language=language
    )


# =========================================================
# FLASHCARD GENERATION
# =========================================================

def generate_flashcards(
    transcript,
    language="en",
    max_cards=5
):

    transcript = clean_text(transcript)

    if not has_meaningful_text(transcript):
        return []

    sentences = split_sentences(transcript)

    if not sentences:
        return []

    flashcards = []

    # Generate simple recall flashcards for all languages.
    # These are not conceptual AI-generated questions.

    if language == "hi":

        question_templates = [
            "Video mein kya kaha gaya?",
            "Agli baat kya kahi gayi?",
            "Speaker ne kya bataya?",
            "Is hissa mein kya bola gaya?",
            "Dialogue mein kya kaha gaya?"
        ]

    else:

        question_templates = [
            "What was said in the video?",
            "What was mentioned next?",
            "What did the speaker explain?",
            "What was stated in this part?",
            "What information was given?"
        ]

    for index, sentence in enumerate(
        sentences[:max_cards]
    ):

        question = question_templates[
            index % len(question_templates)
        ]

        flashcards.append(
            (question, sentence)
        )

    return flashcards


# =========================================================
# WHISPER TRANSCRIPTION
# =========================================================

def transcribe_audio(file_path, language=None):

    print("\n================================")
    print("STARTING AUDIO TRANSCRIPTION")
    print("================================")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "Audio file not found."
        )

    processed_audio = preprocess_audio(file_path)

    try:

        selected_language = (
            None
            if not language or language == "auto"
            else language
        )

        print(
            "Selected language:",
            selected_language or "Automatic"
        )

        # Faster Whisper transcription
        start_time = time.perf_counter()

        segments, info = whisper_model.transcribe(
    processed_audio,
    language=selected_language,
    task="transcribe",
    beam_size=5,
    best_of=5,
    temperature=0,
    vad_filter=True,
    condition_on_previous_text=False,
    without_timestamps=True,
    repetition_penalty=1.1,
    no_repeat_ngram_size=3
)

        print("\n========== AUDIO DIAGNOSTICS ==========")

        print("Detected language:", info.language)
        print(
            "Language probability:",
            info.language_probability
        )

        print("=======================================\n")

        transcript_parts = []

        for segment in segments:

            segment_text = segment.text.strip()

            print(
                "Segment:",
                repr(segment_text)
            )

            print(
                "No speech probability:",
                segment.no_speech_prob
            )

            if segment_text:
                transcript_parts.append(segment_text)

        original_transcript = clean_text(
            " ".join(transcript_parts)
        )

        print("\nORIGINAL TRANSCRIPT:")
        print(original_transcript[:1500])

        if not has_meaningful_text(original_transcript):
            raise ValueError(
                "No meaningful speech recognized. "
                "Try a clearer audio file or manually "
                "select the spoken language."
            )

        # ---------------------------------------------
        # ROMAN HINDI
        # ---------------------------------------------

        transcript = original_transcript
        roman_transcript = ""

        if info.language == "hi":

            roman_transcript = convert_to_roman_hindi(
                original_transcript
            )

        print("\nFINAL TRANSCRIPT:")
        print(transcript[:1500])

        # ---------------------------------------------
        # KEYWORDS
        # ---------------------------------------------

        keywords = extract_keywords(
            transcript,
            info.language
        )

        # ---------------------------------------------
        # SUMMARY
        # ---------------------------------------------

        summary = summarize_text(
            transcript,
            info.language
        )

        # ---------------------------------------------
        # FLASHCARDS
        # ---------------------------------------------

        flashcards = generate_flashcards(
            transcript,
            info.language
        )

        print("\nAll processing completed!")

        return (
            transcript,
            roman_transcript,
            keywords,
            summary,
            flashcards
        )

    finally:

        # Delete temporary processed WAV file.
        if os.path.exists(processed_audio):

            try:
                os.remove(processed_audio)
            except OSError:
                pass


# =========================================================
# DOWNLOAD YOUTUBE AUDIO
# =========================================================


def download_youtube_audio(url, output_dir=None):
    """Download audio with retries and clear network error reporting."""
    if output_dir is None:
        output_dir = str(UPLOAD_FOLDER)

    os.makedirs(output_dir, exist_ok=True)
    print("\n========== DOWNLOADING YOUTUBE AUDIO ==========")

    # A fresh extraction on each attempt avoids reusing expired media URLs.
    attempts = 3
    last_error = None

    for attempt in range(1, attempts + 1):
        unique_name = f"youtube_{uuid.uuid4().hex}"
        output_template = os.path.join(output_dir, unique_name + ".%(ext)s")
        mp3_file = os.path.join(output_dir, unique_name + ".mp3")

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": False,
            "no_warnings": False,
            "retries": 2,
            "fragment_retries": 2,
            "socket_timeout": 20,
            "js_runtimes": {"deno": {}},
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }],
        }

        try:
            print(f"YouTube download attempt {attempt}/{attempts}")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.extract_info(url, download=True)

            if not os.path.isfile(mp3_file):
                raise FileNotFoundError(
                    "Audio conversion did not create an MP3 file. "
                    "Check FFmpeg installation."
                )

            print("Audio downloaded successfully:", mp3_file)
            return mp3_file

        except (yt_dlp.utils.DownloadError, OSError) as exc:
            last_error = exc
            print(f"Download attempt {attempt} failed: {exc!r}")
            error_text = str(exc).lower()
            if any(term in error_text for term in (
                "429", "too many requests", "403", "forbidden"
            )):
                break
            if attempt < attempts:
                time.sleep(2 * attempt)

    error_text = str(last_error).lower()
    if "429" in error_text or "too many requests" in error_text:
        raise RuntimeError(
            "YouTube rate-limited this server. Wait and try again later, "
            "or upload the audio/video file directly."
        ) from last_error

    if any(term in error_text for term in (
        "getaddrinfo failed", "failed to resolve", "name resolution",
        "temporary failure in name resolution", "dns"
    )):
        raise RuntimeError(
            "Could not resolve the YouTube media server (DNS/network issue). "
            "Check your internet or DNS connection and retry. "
            "You can upload the audio/video file directly instead."
        ) from last_error

    if "403" in error_text or "forbidden" in error_text:
        raise RuntimeError(
            "YouTube refused this server's download request (HTTP 403). "
            "Try a publicly accessible video later, or upload the audio/video "
            "file directly."
        ) from last_error

    raise RuntimeError(
        "YouTube audio download failed. Check the VS Code terminal "
        "for the detailed error, or upload a file directly."
    ) from last_error


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template("home.html")


# =========================================================
# TRANSCRIBE PAGE
# =========================================================

@app.route("/transcribe", methods=["GET", "POST"])
def transcribe():

    transcript = ""
    roman_transcript = ""
    keywords = []
    summary = ""
    flashcards = []
    error = None
    file_path = None

    if request.method == "POST":

        try:

            language = request.form.get(
                "language",
                DEFAULT_LANGUAGE
            ).strip().lower()

            if language not in SUPPORTED_LANGUAGES:
                language = DEFAULT_LANGUAGE

            youtube_url = request.form.get(
                "youtube_url",
                ""
            ).strip()

            if youtube_url:

                if not re.match(
                    r"^https?://(www\.)?"
                    r"(youtube\.com|youtu\.be)/",
                    youtube_url
                ):

                    raise ValueError(
                        "Please enter a valid YouTube URL."
                    )

                file_path = download_youtube_audio(
                    youtube_url
                )

            elif (
                "file" in request.files
                and request.files["file"].filename
            ):

                uploaded_file = request.files["file"]

                original_filename = secure_filename(
                    uploaded_file.filename
                )

                extension = Path(
                    original_filename
                ).suffix.lower()

                if extension not in ALLOWED_EXTENSIONS:

                    raise ValueError(
                        "Unsupported audio/video format."
                    )

                unique_filename = (
                    uuid.uuid4().hex + extension
                )

                file_path = str(
                    UPLOAD_FOLDER / unique_filename
                )

                uploaded_file.save(file_path)

            else:

                raise ValueError(
                    "Please upload an audio/video file "
                    "or enter a YouTube URL."
                )

            (
                transcript,
                roman_transcript,
                keywords,
                summary,
                flashcards
            ) = transcribe_audio(
                file_path,
                language
            )

        except Exception as e:

            error = f"Error: {str(e)}"

            print("APPLICATION ERROR:", e)

        finally:
            if file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError as cleanup_error:
                    app.logger.warning(
                        "Could not remove temporary audio file %s: %s",
                        file_path,
                        cleanup_error
                    )

    return render_template(
        "index.html",
        transcript=transcript,
        roman_transcript=roman_transcript,
        keywords=keywords,
        summary=summary,
        flashcards=flashcards,
        error=error
    )


# =========================================================
# FILE SIZE ERROR
# =========================================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        transcript="",
        roman_transcript="",
        keywords=[],
        summary="",
        flashcards=[],
        error=(
            "Uploaded file is too large. "
            "Maximum size is 500 MB."
        )
    ), 413


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        use_reloader=False
    )
