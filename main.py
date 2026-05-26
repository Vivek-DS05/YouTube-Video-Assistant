import os
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_mistralai import ChatMistralAI


# =========================
# Load Environment Variables
# =========================
load_dotenv()

if not os.getenv("MISTRAL_API_KEY"):
    st.error("MISTRAL_API_KEY not found in .env file")
    st.stop()


# =========================
# Streamlit Config
# =========================
st.set_page_config(
    page_title="YouTube RAG Chat",
    page_icon="🎥",
    layout="wide",
)

st.title("🎥 YouTube Video Q&A")
st.markdown("Ask questions from any YouTube video's transcript using RAG.")


# =========================
# Extract Video ID
# =========================
def extract_video_id(url):
    parsed_url = urlparse(url)

    # youtu.be links
    if "youtu.be" in parsed_url.netloc:
        return parsed_url.path[1:]

    # youtube.com/watch?v=
    if "youtube.com" in parsed_url.netloc:
        return parse_qs(parsed_url.query).get("v", [None])[0]

    return None


# =========================
# Fetch Transcript
# =========================
def get_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()

        transcript_list = ytt_api.fetch(
            video_id,
            languages=["en"]
        )

        transcript = " ".join(
            chunk.text for chunk in transcript_list
        )

        return transcript

    except TranscriptsDisabled:
        st.error("Transcripts are disabled for this video.")
        return None

    except NoTranscriptFound:
        st.error("No English transcript found.")
        return None

    except Exception as e:
        st.error(f"Error fetching transcript: {e}")
        return None


# =========================
# Format Retrieved Docs
# =========================
def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


# =========================
# UI Inputs
# =========================
youtube_url = st.text_input(
    "Enter YouTube Video URL"
)

question = st.text_input(
    "Ask a question about the video"
)


# =========================
# Process
# =========================
if st.button("Get Answer"):

    if not youtube_url:
        st.warning("Please enter a YouTube URL")
        st.stop()

    if not question:
        st.warning("Please enter a question")
        st.stop()

    video_id = extract_video_id(youtube_url)

    if not video_id:
        st.error("Invalid YouTube URL")
        st.stop()

    with st.spinner("Fetching transcript..."):

        transcript = get_transcript(video_id)

        if not transcript:
            st.stop()

    with st.spinner("Processing transcript..."):

        # Split transcript
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.create_documents([transcript])

        # Embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Temporary vector DB (no persistence)
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        # LLM
        model = ChatMistralAI(
            model="mistral-small-latest"
        )

        # Prompt
        prompt = PromptTemplate(
            template="""
You are a helpful assistant.

Answer ONLY using the provided transcript context.

If the context does not contain the answer, say:
"I don't know based on the transcript."

Context:
{context}

Question:
{question}
""",
            input_variables=["context", "question"]
        )

        # LCEL Chain
        parallel_chain = RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )

        parser = StrOutputParser()

        main_chain = (
            parallel_chain
            | prompt
            | model
            | parser
        )

    with st.spinner("Generating answer..."):

        try:
            response = main_chain.invoke(question)

            st.subheader("Answer")
            st.write(response)

        except Exception as e:
            st.error(f"Error generating answer: {e}")