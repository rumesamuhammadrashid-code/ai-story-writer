import io
import numpy as np
import scipy.io.wavfile as wavfile
import streamlit as st
import torch
from diffusers import AutoPipelineForText2Image
from transformers import pipeline

# ---------------------------------------------------------
# 1. PAGE SETUP
# Must be the very first Streamlit command in the script.
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Storyteller Studio",
    page_icon="📖",
    layout="wide",
)

st.title("📖 AI Storyteller Studio")
st.write(
    "Type your idea below, then choose which AI model to run: "
    "**Story (Qwen2.5)**, **Image (SD-Turbo)**, or **Voice (MMS-TTS)**."
)

import io
import numpy as np
import scipy.io.wavfile as wavfile
import streamlit as st
import torch
from diffusers import AutoPipelineForText2Image
from transformers import pipeline

# ---------------------------------------------------------
# 1. PAGE SETUP
# Must be the very first Streamlit command in the script.
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Storyteller Studio",
    page_icon="📖",
    layout="wide",
)

st.title("📖 AI Storyteller Studio")
st.write(
    "Type your idea below, then choose which AI model to run: "
    "**Story (Qwen2.5)**, **Image (SD-Turbo)**, or **Voice (MMS-TTS)**."
)


# ---------------------------------------------------------
# 2. INITIALIZE SESSION STATE
# Keeps generated story, image, and audio on screen when
# the user clicks another button.
# ---------------------------------------------------------
if "story_text" not in st.session_state:
    st.session_state.story_text = None
if "generated_image" not in st.session_state:
    st.session_state.generated_image = None
if "img_buffer" not in st.session_state:
    st.session_state.img_buffer = None
if "audio_data" not in st.session_state:
    st.session_state.audio_data = None  # (audio_array, sample_rate, wav_buffer)


# ---------------------------------------------------------
# 3. LOAD & CACHE MODELS
# @st.cache_resource loads each model only once when its
# button is clicked.
# ---------------------------------------------------------
@st.cache_resource
def load_story_model():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device=device,
    )


@st.cache_resource
def load_voice_model():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-to-speech",
        model="facebook/mms-tts-eng",
        device=device,
    )


@st.cache_resource
def load_image_model():
    # Use float16 on NVIDIA GPU; standard float32 on laptop CPU
    if torch.cuda.is_available():
        return AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16,
            variant="fp16",
        ).to("cuda")
    return AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo")


# ---------------------------------------------------------
# 4. HELPER FUNCTIONS
# ---------------------------------------------------------
def generate_story(chat_pipe, user_topic):
    """Uses Qwen2.5 (Decoder LLM) to write a 3-4 sentence story from the user's input."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a warm, creative storyteller. "
                "Write a cheerful 3 to 4 sentence story in simple, clear English."
            ),
        },
        {
            "role": "user",
            "content": f"Write a short story about: {user_topic}",
        },
    ]

    output = chat_pipe(
        messages,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7,
    )
    return output[0]["generated_text"][-1]["content"].strip()


def generate_illustration(img_pipe, prompt_text, art_style):
    """Uses SD-Turbo (Diffusion model) to paint an illustration."""
    image_prompt = f"{art_style} of {prompt_text}, warm lighting, high quality"
    image = img_pipe(
        prompt=image_prompt,
        num_inference_steps=2,
        guidance_scale=0.0,
    ).images[0]

    img_buffer = io.BytesIO()
    image.save(img_buffer, format="PNG")
    img_buffer.seek(0)
    return image, img_buffer


def generate_voice_wav(tts_pipe, text_to_speak):
    """Uses MMS-TTS to convert text into playable audio and downloadable WAV bytes."""
    speech = tts_pipe(text_to_speak)
    audio_array = speech["audio"].squeeze()
    sample_rate = speech["sampling_rate"]

    # Convert float32 waveform (-1.0 to 1.0) to 16-bit PCM WAV
    audio_int16 = (np.clip(audio_array, -1.0, 1.0) * 32767).astype(np.int16)
    wav_buffer = io.BytesIO()
    wavfile.write(wav_buffer, sample_rate, audio_int16)
    wav_buffer.seek(0)
    return audio_array, sample_rate, wav_buffer


# ---------------------------------------------------------
# 5. SIDEBAR (Optional Style & Device Info)
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Options")
    art_style = st.selectbox(
        "Image Art Style",
        [
            "Colorful storybook illustration",
            "Soft watercolor painting",
            "Cute 3D cartoon style",
            "Retro pixel art",
        ],
    )
    device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    st.caption(f"Running locally on: **{device_label}**")

    if st.button("🗑️ Clear Outputs"):
        st.session_state.story_text = None
        st.session_state.generated_image = None
        st.session_state.img_buffer = None
        st.session_state.audio_data = None


# ---------------------------------------------------------
# 6. USER INPUT & THREE ACTION BUTTONS
# ---------------------------------------------------------
user_input = st.text_area(
    "Enter your story topic or text:",
    placeholder="e.g., A curious little robot visiting a candy planet",
    height=100,
)

btn_col1, btn_col2, btn_col3 = st.columns(3)

with btn_col1:
    story_clicked = st.button("📝 Generate Story", type="primary", use_container_width=True)

with btn_col2:
    image_clicked = st.button("🎨 Generate Image", use_container_width=True)

with btn_col3:
    voice_clicked = st.button("🔊 Generate Voice", use_container_width=True)


# ---------------------------------------------------------
# 7. HANDLE BUTTON CLICKS
# ---------------------------------------------------------
if story_clicked:
    if not user_input.strip():
        st.warning("Please type a story topic first!")
    else:
        with st.spinner("Writing your story with Qwen2.5..."):
            chat_pipe = load_story_model()
            st.session_state.story_text = generate_story(chat_pipe, user_input.strip())

if image_clicked:
    if not user_input.strip():
        st.warning("Please type a topic or scene first!")
    else:
        with st.spinner("Painting illustration with SD-Turbo (30–60s on CPU)..."):
            img_pipe = load_image_model()
            img, buf = generate_illustration(img_pipe, user_input.strip(), art_style)
            st.session_state.generated_image = img
            st.session_state.img_buffer = buf

if voice_clicked:
    # Narrate the generated story if it exists; otherwise read the user's typed text directly
    text_for_voice = st.session_state.story_text or user_input.strip()
    if not text_for_voice:
        st.warning("Please type some text or generate a story first!")
    else:
        with st.spinner("Recording voice with MMS-TTS..."):
            tts_pipe = load_voice_model()
            st.session_state.audio_data = generate_voice_wav(tts_pipe, text_for_voice)


# ---------------------------------------------------------
# 8. DISPLAY SAVED OUTPUTS
# ---------------------------------------------------------
out_col1, out_col2 = st.columns([1.2, 1])

with out_col1:
    if st.session_state.story_text:
        st.subheader("📝 Generated Story")
        st.write(st.session_state.story_text)

    if st.session_state.audio_data is not None:
        audio_array, sample_rate, wav_buffer = st.session_state.audio_data
        st.subheader("🔊 AI Voice Narration")
        st.audio(audio_array, sample_rate=sample_rate)
        st.download_button(
            label="⬇️ Download Audio (.wav)",
            data=wav_buffer,
            file_name="ai_story_narration.wav",
            mime="audio/wav",
        )

with out_col2:
    if st.session_state.generated_image is not None:
        st.subheader("🎨 Generated Illustration")
        st.image(st.session_state.generated_image, caption=art_style, use_container_width=True)
        st.download_button(
            label="⬇️ Download Illustration (.png)",
            data=st.session_state.img_buffer,
            file_name="ai_story_cover.png",
            mime="image/png",
        )