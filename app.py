# Intellexa - Streamlit PDF assistant
# Accepts PDF, extracts text, and offers 3 actions:
# - Summarize PDF
# - Create Flash Cards
# - ELI5 mode
# Uses OpenAI API (>=1.0.0). Budget-friendly setup.

import os
import streamlit as st
from io import BytesIO
from typing import List
import textwrap
import json

# PDF extraction libs
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

# OpenAI (new SDK >=1.0.0)
from openai import OpenAI

# dotenv for .env loading
from dotenv import load_dotenv
load_dotenv()

# --------------------------- Configuration ---------------------------
DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_SUMMARY_MAX_TOKENS = 512
DEFAULT_FLASHCARD_MAX = 20
DEFAULT_ELI5_MAX_TOKENS = 512


# --------------------------- Helpers ---------------------------
def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment.")
    return OpenAI(api_key=api_key)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    text_pages = []
    if pdfplumber:
        try:
            with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                for page in pdf.pages:
                    txt = page.extract_text() or ""
                    text_pages.append(txt)
                return "\n\n".join(text_pages)
        except Exception:
            pass

    if PdfReader:
        try:
            reader = PdfReader(BytesIO(pdf_bytes))
            for p in reader.pages:
                try:
                    text_pages.append(p.extract_text() or "")
                except Exception:
                    text_pages.append("")
            return "\n\n".join(text_pages)
        except Exception:
            pass

    return ""


def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks, cur, cur_len = [], [], 0
    for p in paragraphs:
        if cur_len + len(p) + 2 <= max_chars:
            cur.append(p)
            cur_len += len(p) + 2
        else:
            if cur:
                chunks.append('\n\n'.join(cur))
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i:i+max_chars])
                cur, cur_len = [], 0
            else:
                cur, cur_len = [p], len(p)
    if cur:
        chunks.append('\n\n'.join(cur))
    return chunks


def call_openai_chat(system_prompt: str, user_prompt: str, model: str,
                     max_tokens: int = 512, temperature: float = 0.2, json_mode=False):
    client = get_openai_client()
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content.strip()


# --------------------------- High-level operations ---------------------------
def summarize_text_cost_aware(full_text: str, model: str, summary_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS) -> str:
    chunks = chunk_text(full_text, max_chars=3000)
    partial_summaries = []
    for i, c in enumerate(chunks):
        with st.spinner(f"Summarizing chunk {i+1}/{len(chunks)}..."):
            system = "You are a concise summarizer. Return a 3-6 sentence summary focusing on key points."
            user = f"Summarize the following content in 3-6 sentences:\n\n{c}"
            s = call_openai_chat(system, user, model=model, max_tokens=summary_tokens // 2)
            partial_summaries.append(s)
    joined = "\n\n".join(partial_summaries)
    system = "You are an expert summarizer. Combine the partial summaries into a coherent overall summary of the document. Keep it to 6-10 sentences."
    return call_openai_chat(system, f"Combine and refine these summaries:\n\n{joined}", model=model, max_tokens=summary_tokens)


def create_flashcards(full_text: str, model: str, max_cards: int = DEFAULT_FLASHCARD_MAX) -> List[dict]:
    system = "You are an assistant that creates clear study flashcards (question and concise answer). Return JSON with key 'cards' containing array of {q, a}."
    user = (
        f"Create up to {max_cards} high-quality Q&A flashcards that cover the most important facts and concepts from the following text. "
        "Keep questions short (10-20 words) and answers concise (20-50 words). Return strictly in JSON format with schema: {{'cards':[{{'q': str, 'a': str}}]}}.\n\n"
        f"Text:\n\n{full_text[:12000]}"
    )
    resp = call_openai_chat(system, user, model=model, max_tokens=1500, json_mode=True)
    try:
        parsed = json.loads(resp)
        cards = parsed.get("cards", [])
        return cards[:max_cards]
    except Exception:
        return []


def eli5_mode(full_text: str, model: str, max_tokens: int = DEFAULT_ELI5_MAX_TOKENS) -> str:
    system = "You are a patient teacher who explains complicated things simply (like to a curious 8-year-old). Use analogies and simple language."
    user = f"Explain the main ideas of the following text in simple, child-friendly language. Aim for clarity and brevity:\n\n{full_text[:20000]}"
    return call_openai_chat(system, user, model=model, max_tokens=max_tokens, temperature=0.3)


# --------------------------- Streamlit UI ---------------------------
def main():
    st.set_page_config(page_title="Intellexa", layout="wide", initial_sidebar_state="expanded")

    st.markdown(
        """
        <style>
        .stApp {background: linear-gradient(180deg, #0f172a 0%, #0b1220 100%); color: #e6eef8}
        .main .block-container{padding:1.5rem 2rem}
        .title {font-size: 2.6rem; font-weight:700; color: #fff}
        .subtitle {color:#cbd5e1}
        .card {background: rgba(255,255,255,0.05); padding:1rem; border-radius:12px; margin-bottom:1rem}
        .btn-primary{background:#06b6d4 !important; color:#021124}
        </style>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("<div class='title'>Intellexa</div>", unsafe_allow_html=True)
        st.markdown("<div class='subtitle'>Upload a PDF — get summaries, flashcards, or an ELI5 explanation.</div>", unsafe_allow_html=True)
    with col2:
        st.image("https://api.dicebear.com/6.x/thumbs/svg?seed=Intellexa", width=110)

    st.markdown("---")

    with st.sidebar:
        st.header("Settings")
        model = st.selectbox("Model (cost vs quality)", options=[DEFAULT_CHAT_MODEL, "gpt-4o", "gpt-3.5-turbo"], index=0)
        st.markdown("---")
        st.write("**Generation options**")
        max_summary_tokens = st.slider("Max tokens for summary", 128, 1024, DEFAULT_SUMMARY_MAX_TOKENS)
        max_flashcards = st.slider("Max flashcards", 5, 40, DEFAULT_FLASHCARD_MAX)
        max_eli5_tokens = st.slider("Max tokens for ELI5", 128, 1024, DEFAULT_ELI5_MAX_TOKENS)
        temp = st.slider("Temperature (creativity)", 0.0, 1.0, 0.2)

    uploaded = st.file_uploader("Upload PDF file", type=["pdf"], help="Upload the PDF you want Intellexa to read.")

    st.markdown("### Actions")
    colA, colB, colC = st.columns(3)
    do_summary = colA.button("Summarize PDF")
    do_flash = colB.button("Create Flash Cards")
    do_eli5 = colC.button("Eli5 mode")

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        with st.spinner("Extracting text from PDF..."):
            text = extract_text_from_pdf_bytes(raw_bytes)
        if not text:
            st.error("Couldn't extract text from this PDF. Try another file.")
            return

        st.markdown("### Document preview (first 2000 chars)")
        st.text_area("Preview", textwrap.shorten(text, width=2000, placeholder="..."), height=200)

        if do_summary:
            with st.spinner("Generating summary..."):
                try:
                    out = summarize_text_cost_aware(text, model=model, summary_tokens=max_summary_tokens)
                    st.success("Summary ready")
                    st.markdown("### Summary")
                    st.write(out)
                    st.download_button("Download summary as .txt", out, file_name="intellexa_summary.txt")
                except Exception as e:
                    st.error(f"Error: {e}")

        if do_flash:
            with st.spinner("Creating flashcards..."):
                try:
                    cards = create_flashcards(text, model=model, max_cards=max_flashcards)
                    if not cards:
                        st.warning("No flashcards could be generated.")
                    else:
                        st.success("Flashcards ready")
                        st.markdown("### Flashcards")
                        for i, c in enumerate(cards, 1):
                            st.markdown(f"<div class='card'><b>Q{i}: {c.get('q')}</b><br>{c.get('a')}</div>", unsafe_allow_html=True)
                        st.download_button("Download flashcards (JSON)", json.dumps(cards, indent=2), file_name="intellexa_flashcards.json")
                except Exception as e:
                    st.error(f"Error: {e}")

        if do_eli5:
            with st.spinner("Generating ELI5 explanation..."):
                try:
                    out = eli5_mode(text, model=model, max_tokens=max_eli5_tokens)
                    st.success("ELI5 ready")
                    st.markdown("### ELI5 Explanation")
                    st.write(out)
                    st.download_button("Download ELI5 as .txt", out, file_name="intellexa_eli5.txt")
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.warning("Upload a PDF to begin — Intellexa will read and process it.")

    st.markdown("---")
    st.markdown("Made with ❤️ by Intellexa — Streamlit demo.")


if __name__ == '__main__':
    main()
