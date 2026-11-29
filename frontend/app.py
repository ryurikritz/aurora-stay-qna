"""
Streamlit front-end for the AuroraStay policy assistant.
Provides a lightweight staff UI for submitting guest-policy questions to the
Flask backend (`/v1/answer_with_relevant_chunks`), viewing the grounded
answer, and inspecting the retrieved policy passages used to form it.
"""

import os

import requests
import streamlit as st

# ------------------------------------------------------------------------------
# 1. BACKEND ENDPOINT CONFIGURATION
# ------------------------------------------------------------------------------
# Read `BACKEND_URL` from the runtime environment (e.g., Docker Compose, Space,
# or cloud service URL), defaulting to the local Flask/Gunicorn port 7860.
# Stripping trailing slashes avoids `//v1/...` URLs when joining paths.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

# ------------------------------------------------------------------------------
# 2. PAGE SETUP & HEADER COPY
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="AuroraStay Policy Assistant",
    page_icon="🏨",
    layout="centered",
)
st.title("🏨 AuroraStay Policy Assistant")
st.caption(
    "Ask a guest-policy question. Answers are generated only from the policy "
    "documents; always check the sources shown."
)

# ------------------------------------------------------------------------------
# 3. USER INPUT CONTROLS
# ------------------------------------------------------------------------------
query = st.text_area(
    "Guest question",
    placeholder="e.g. What is the pet fee at ASH-CHI Loop for a non-service dog?",
    height=100,
)

# Keep `k` within [1, 6] to match the backend's supported retrieval range while
# keeping UI latency and prompt size practical for interactive staff use.
k = st.slider(
    "Number of policy passages to retrieve",
    min_value=1,
    max_value=6,
    value=3,
)

# ------------------------------------------------------------------------------
# 4. QUERY SUBMISSION, ERROR HANDLING & RESULTS RENDERING
# ------------------------------------------------------------------------------
if st.button("Get answer", type="primary"):
    cleaned_query = query.strip()
    if not cleaned_query:
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Searching the policies..."):
            try:
                # Use a 120s timeout to match backend Gunicorn timeout and allow
                # for embedding lookup + LLM response generation.
                resp = requests.post(
                    f"{BACKEND_URL}/v1/answer_with_relevant_chunks",
                    json={"query": cleaned_query, "k": k},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Cannot reach the backend at {BACKEND_URL}. "
                    "Is the backend container running?"
                )
                st.stop()
            except requests.exceptions.RequestException as e:
                st.error(f"Backend error: {e}")
                st.stop()
            except ValueError:
                st.error("Backend returned an invalid JSON response.")
                st.stop()

        # Render the primary grounded response first for quick scanning by staff.
        st.subheader("Answer")
        st.write(data.get("answer", "(no answer returned)"))

        # Keep supporting policy chunks collapsed by default so the main answer
        # stays uncluttered while allowing on-demand source verification.
        with st.expander("Supporting policy passages", expanded=False):
            chunks = data.get("relevant_chunks", [])
            if not chunks:
                st.caption("No supporting policy passages were returned.")
            else:
                for idx, chunk in enumerate(chunks, start=1):
                    st.markdown(f"**Passage {idx}**")
                    st.text(chunk)
