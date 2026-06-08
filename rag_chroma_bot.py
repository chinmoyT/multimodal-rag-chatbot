import os
import pathlib
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

#Initialising
client = genai.Client()

#connecting to vector database
chroma_client = chromadb.PersistentClient(path="./my_local_vector_db")
collection = chroma_client.get_or_create_collection(name="company_policy_docs")

#chunking

def get_pdf_embedding_via_gemini(pdf_path: str) -> list:
    # response = client.models.embed_content(
    #     model="gemini-embedding-2",
    #     contents=text
    # )
    # return response.embeddings[0].values
    path_obj = pathlib.Path(pdf_path)
    pdf_bytes = path_obj.read_bytes() #read the file as clean binary bytes
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents = [
            types.Part.from_bytes(
                data=pdf_bytes,
                mime_type="application/pdf",
            )
        ]
    )

    return response.embeddings[0].values

def get_gemini_query_embedding(text: str) -> list:
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text
    )
    return response.embeddings[0].values


def split_text_into_chunks(text: str, chunk_size: int = 400, chunk_overlap: int = 50) -> list:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += (chunk_size - chunk_overlap)
    return chunks

def ingest_pdf_knowledge_base(folder_path: str = "./knowledge_base"):
    print(f"Phase 1 : Scanning {folder_path} for PDF assets")


    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created {folder_path} directory. Place your corporate PDFs here")
        return

    pdf_counter = 0
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            print(f"Processing PDF: {filename}...")
            # with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
            #     full_text = f.read()
            #     #split file into overlapping chunks
            #     file_chunks = split_text_into_chunks(full_text, chunk_size=400, chunk_overlap=50)
            #     print(f"→ Split {filename} into {len(file_chunks)} manageable chunks.")
            #
            #     # Embed and add each chunk to Chroma
            #     for i, chunk_text in enumerate(file_chunks):
            #         vector = get_gemini_embedding(chunk_text)
            #         unique_id = f"{filename}_chunk_{chunk_counter}"
            #
            #         collection.add(
            #             ids=[unique_id],
            #             embeddings=[vector],
            #             documents=[chunk_text],
            #             metadatas=[{"source": filename}]  # Metadata helps us track where the text came from!
            #         )
            #         chunk_counter += 1
            #convert the layout into vector space representation
            pdf_vector = get_pdf_embedding_via_gemini(full_path)
            collection.add(
                ids=[f"pdf_asset_${pdf_counter}"],
                embeddings=pdf_vector,
                documents=[
                    f"Source File Document Reference: {filename}. Please inspect this file for complete contextual inquiries."],
                metadatas=[{"source_type": "pdf", "filename": filename}]
            )
            pdf_counter += 1
    print(f"✓ Ingestion complete! Programmed {pdf_counter} complex corporate documents.\n")

#chtbot query loop
def run_rag_chatbot():
    print("Phase 2 : Launching Multimodal chatbot loop")
    print("Ask a question about your documents (Type 'exit' to quit)\n")
    while True:
        user_query = input("You: ")
        if user_query.lower() == 'exit':
            print("Goodbye!")
            break

        if not user_query.strip():
            continue

        # 1. Embed query
        query_vector = get_gemini_query_embedding(user_query)

        # 2. Retrieve top 2 closest matching chunks for richer context
        search_results = collection.query(
            query_embeddings=[query_vector],
            n_results=2
        )

        if not search_results['metadatas'] or not search_results['metadatas'][0]:
            print("\nAssisstant: The database appears to be empty or no relevant matching context could be calculated. Please check your ingestion pipeline.\n")
            continue

        # # Flatten the retrieved documents into a single context string
        # retrieved_chunks = search_results['documents'][0]
        # context_block = "\n---\n".join(retrieved_chunks)
        matched_metadata = search_results['metadatas'][0][0]
        if matched_metadata is None or 'filename' not in matched_metadata:
            print("\nAssistant: Context was located, but no structured filename metadata was indexed.\n")
            continue
        matched_filename = matched_metadata['filename']
        print(f"\n[System Retrieval Check -> Most relevant document: {matched_filename}]\n")

        pdf_path = os.path.join("./knowledge_base", matched_filename)
        path_obj = pathlib.Path(pdf_path)
        pdf_bytes = path_obj.read_bytes()

        # 3. Build Augmented Prompt
        prompt = f"""
                You are an expert internal knowledge assistant. 
                Answer the user's question using ONLY the facts provided inside the attached PDF document.
                If the document doesn't contain the answer, say "I cannot find that information in the provided document."

                User Question: {user_query}
                """

        # 4. Generate response
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(
                    data=pdf_bytes,
                    mime_type="application/pdf"
                ),
                prompt
            ]
        )

        print(f"\nAssistant: {response.text}\n")

if __name__ == "__main__":
    ingest_pdf_knowledge_base("./knowledge_base")
    run_rag_chatbot()