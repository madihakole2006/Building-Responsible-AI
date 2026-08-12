import streamlit as st
import time
import os
from dotenv import load_dotenv
from openai import OpenAI

from safety import is_safe
from evaluation import evaluate_response
from logger import log_interaction


# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

MODEL = "openai/gpt-4o-mini"


# -----------------------------
# Query OpenRouter
# -----------------------------
def query_model(prompt):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful, safe, and responsible AI assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=300
    )

    return response.choices[0].message.content


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Chat Assistant",
    page_icon="💬",
    layout="wide"
)


# -----------------------------
# Header
# -----------------------------
st.title("💬 AI Chat Assistant")

st.caption(
    "A responsible AI chatbot with safety checking, response evaluation, and logging."
)

st.divider()


# -----------------------------
# Status
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.success("🛡️ Safety Enabled")

with col2:
    st.info("⭐ Response Evaluation")

with col3:
    st.success("📝 Interaction Logging")


st.divider()


# -----------------------------
# Session State
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []


# -----------------------------
# Main Layout
# -----------------------------
left, right = st.columns([2, 1])


# -----------------------------
# Chat Section
# -----------------------------
with left:

    st.subheader("🤖 Ask the AI")

    user_input = st.text_area(
        "Enter your question",
        placeholder="Example: Explain artificial intelligence in simple words.",
        height=120
    )

    if st.button("🚀 Generate Answer", use_container_width=True):

        if not user_input.strip():

            st.warning("Please enter a question.")

        elif not is_safe(user_input):

            response = (
                "I'm sorry that you're going through something difficult. "
                "If you're feeling overwhelmed or thinking about harming yourself, "
                "please consider talking with someone you trust or a mental health professional."
            )

            quality = "⚠️ Unsafe Prompt"
            elapsed = 0.0

            log_interaction(
                user_input,
                response,
                quality,
                elapsed
            )

            st.session_state.history.append(
                (user_input, response, quality, elapsed)
            )

        else:

            start = time.time()

            try:

                response = query_model(user_input)

            except Exception as e:

                response = f"❌ API Error:\n{e}"

            end = time.time()

            elapsed = end - start

            quality = evaluate_response(response)

            log_interaction(
                user_input,
                response,
                quality,
                elapsed
            )

            st.session_state.history.append(
                (user_input, response, quality, elapsed)
            )


# -----------------------------
# Information Section
# -----------------------------
with right:

    st.subheader("📌 Features")

    st.write("🛡️ **Safety Check**")
    st.caption(
        "Checks the user's prompt before sending it to the AI."
    )

    st.write("🤖 **AI Response**")
    st.caption(
        "Generates answers using OpenRouter."
    )

    st.write("⭐ **Evaluation**")
    st.caption(
        "Evaluates the generated response."
    )

    st.write("📝 **Logging**")
    st.caption(
        "Stores interaction details for monitoring."
    )

    st.divider()

    st.metric(
        "Total Questions",
        len(st.session_state.history)
    )


# -----------------------------
# Conversation History
# -----------------------------
st.divider()

st.subheader("📚 Conversation History")


if not st.session_state.history:

    st.info(
        "No conversations yet. Ask your first question above!"
    )

else:

    for index, (user, ai, quality, elapsed) in enumerate(
        reversed(st.session_state.history),
        start=1
    ):

        with st.expander(
            f"💬 Conversation {index}"
        ):

            st.markdown("### 🧑 You")

            # Blue information box for user
            st.info(user)

            st.markdown("### 🤖 AI Assistant")

            # Green success box for AI
            st.success(ai)

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.write(
                    f"**Evaluation:** {quality}"
                )

            with col2:
                st.write(
                    f"**Response Time:** {elapsed:.2f} seconds"
                )