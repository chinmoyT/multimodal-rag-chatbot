import os
import pathlib
import streamlit as st
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# Set up page configurations
st.set_page_config(page_title="Multimodal RAG Assistant", layout="wide")
st.title("📂 Multi-Modal Enterprise RAG Assistant")
st.write("Upload corporate PDFs and chat with them using semantic vector routing.")

# Initialize API clients
client = genai.Client()
chroma_client = chromadb.PersistentClient(path="./my_local_vector_db")
collection = chroma_client.get_or_create_collection(name="company_policy_docs")

# Sidebar for Document Management
with st.sidebar:
    st.header("📥 Ingestion Control Panel")
    uploaded_file = st.file_uploader("Upload a PDF to Knowledge Base", type=["pdf"])

    if uploaded_file is not None:
        # Save uploaded file locally
        save_dir = "./knowledge_base"
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success(f"Saved {uploaded_file.name} locally!")

        # Ingest and embed automatically on upload
        with st.spinner("Generating Multimodal Embeddings..."):
            try:
                path_obj = pathlib.Path(file_path)
                pdf_bytes = path_obj.read_bytes()

                response = client.models.embed_content(
                    model="gemini-embedding-2",
                    contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")]
                )
                pdf_vector = response.embeddings[0].values

                collection.add(
                    ids=[f"ui_asset_{uploaded_file.name}"],
                    embeddings=[pdf_vector],
                    documents=[f"Source File Document Reference: {uploaded_file.name}"],
                    metadatas=[{"source_type": "pdf", "filename": uploaded_file.name}]
                )
                st.success("✓ Document safely indexed in Vector DB!")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

# Initialize chat history in state memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat elements
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User prompt handling
if user_query := st.chat_input("Ask a question about your documents..."):
    # Display user input immediately
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # Process RAG Inference
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge graph and analyzing assets..."):
            try:
                # 1. Embed user query
                response = client.models.embed_content(model="gemini-embedding-2", contents=user_query)
                query_vector = response.embeddings[0].values

                # 2. Query DB
                search_results = collection.query(query_embeddings=[query_vector], n_results=1)

                if not search_results['metadatas'] or not search_results['metadatas'][0]:
                    ans = "No matching document context found inside the vector store."
                else:
                    matched_metadata = search_results['metadatas'][0][0]
                    matched_filename = matched_metadata['filename']

                    st.caption(f"🎯 *Context located via semantic search inside: {matched_filename}*")

                    # 3. Read File Bytes
                    pdf_path = os.path.join("./knowledge_base", matched_filename)
                    pdf_bytes = pathlib.Path(pdf_path).read_bytes()

                    # 4. Synthesize prompt
                    prompt = f"""
                    You are an expert internal knowledge assistant. 
                    Answer the user's question using ONLY the explicit facts provided inside the attached PDF document.
                    If the document doesn't contain the answer, say "I cannot find that information in the provided document."

                    User Question: {user_query}
                    """

                    # 5. Multimodal generation
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), prompt]
                    )
                    ans = response.text

                st.markdown(ans)
                st.session_state.messages.append({"role": "assistant", "content": ans})

            except Exception as e:
                st.error(f"An error occurred: {e}")