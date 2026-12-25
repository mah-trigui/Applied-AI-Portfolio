# Container recipe for the chatbot API

FastAPI with in-memory sessions, a non-root Dockerfile and a liveness
probe. The build generates the fictional corpus and downloads MiniLM to
index it. The API does not serve the Streamlit UI. No deployment claimed.

See [local build and optional deployment](M12_STEPS.md). Use only synthetic
messages: feedback, generated responses and conversation state are private
runtime data. There is no authentication or persistent session storage.
