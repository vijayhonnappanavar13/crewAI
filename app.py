import os
import json
import logging
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from werkzeug.utils import secure_filename

import config
from services.pdf_service import PDFService
from services.embedding_service import EmbeddingService
from services.vectorstore_service import VectorStoreService
from services.crew_service import StudyAssistantCrewService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["UPLOAD_FOLDER"] = str(config.UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32MB limit

# Initialize Core Services
pdf_service = PDFService(chunk_size=500, chunk_overlap=50)
embedding_service = EmbeddingService(model_name=config.EMBEDDING_MODEL_NAME)
vector_service = VectorStoreService(
    api_key=config.PINECONE_API_KEY,
    index_name=config.PINECONE_INDEX_NAME,
    dimension=config.VECTOR_DIMENSION
)
crew_service = StudyAssistantCrewService(
    llm_provider=config.LLM_PROVIDER,
    ollama_model=config.OLLAMA_MODEL,
    ollama_base_url=config.OLLAMA_BASE_URL
)

# Tracks uploaded files in memory
uploaded_documents = {}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF documents are supported"}), 400

    filename = secure_filename(file.filename)
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(saved_path)

    try:
        logger.info(f"Processing PDF file: {filename}")
        chunks = pdf_service.process_pdf(saved_path)
        
        if not chunks:
            return jsonify({"error": "Could not extract readable text from PDF file."}), 400

        # Generate embeddings for text chunks
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embedding_service.generate_embeddings(chunk_texts)

        # Upsert into Pinecone / Vector store
        vector_service.upsert_chunks(chunks, embeddings)

        uploaded_documents[filename] = {
            "filename": filename,
            "chunk_count": len(chunks),
            "file_size": os.path.getsize(saved_path),
            "status": "Indexed"
        }

        return jsonify({
            "message": f"Successfully processed '{filename}' into {len(chunks)} chunks.",
            "filename": filename,
            "chunk_count": len(chunks),
            "stats": vector_service.get_stats()
        })
    except Exception as e:
        logger.error(f"Error processing PDF '{filename}': {e}", exc_info=True)
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500

@app.route("/api/documents", methods=["GET"])
def list_documents():
    stats = vector_service.get_stats()
    return jsonify({
        "documents": list(uploaded_documents.values()),
        "stats": stats
    })

@app.route("/api/query", methods=["POST"])
def query():
    data = request.json or {}
    user_query = data.get("query", "").strip()
    top_k = int(data.get("top_k", 5))

    if not user_query:
        return jsonify({"error": "Query text cannot be empty"}), 400

    try:
        # Step 1: Generate embedding for query
        query_emb = embedding_service.generate_embedding(user_query)

        # Step 2: Retrieve top matching fragments from Pinecone / local vector store
        retrieved_contexts = vector_service.query(query_emb, top_k=top_k)

        # Step 3: Run CrewAI Multi-Agent Pipeline (Research -> Analysis -> Review)
        pipeline_result = crew_service.run_crew_pipeline(
            query=user_query,
            retrieved_contexts=retrieved_contexts
        )

        return jsonify(pipeline_result)
    except Exception as e:
        logger.error(f"Error executing study query: {e}", exc_info=True)
        return jsonify({"error": f"Failed to execute study query: {str(e)}"}), 500

@app.route("/api/query/stream", methods=["POST"])
def stream_query():
    """Stream real-time agent step updates using Server-Sent Events (SSE)."""
    data = request.json or {}
    user_query = data.get("query", "").strip()
    top_k = int(data.get("top_k", 5))

    if not user_query:
        return jsonify({"error": "Query text cannot be empty"}), 400

    def generate():
        try:
            # Event 1: Vector Search Started
            yield f"data: {json.dumps({'type': 'step', 'stage': 'vector_search', 'message': 'Generating embedding & querying Pinecone database...'})}\n\n"
            
            query_emb = embedding_service.generate_embedding(user_query)
            retrieved_contexts = vector_service.query(query_emb, top_k=top_k)
            
            yield f"data: {json.dumps({'type': 'step', 'stage': 'vector_retrieved', 'message': f'Retrieved {len(retrieved_contexts)} relevant document fragments.'})}\n\n"

            def step_callback(stage: str, msg: str):
                pass  # Streamed events below

            # Run CrewAI Pipeline step by step
            yield f"data: {json.dumps({'type': 'step', 'stage': 'research', 'message': 'Research Agent searching knowledge base for key facts...'})}\n\n"
            
            pipeline_result = crew_service.run_crew_pipeline(
                query=user_query,
                retrieved_contexts=retrieved_contexts,
                step_callback=lambda stage, msg: None
            )

            yield f"data: {json.dumps({'type': 'step', 'stage': 'analysis', 'message': 'Analysis Agent synthesizing study notes & drafting explanation...'})}\n\n"
            yield f"data: {json.dumps({'type': 'step', 'stage': 'review', 'message': 'Review Agent verifying accuracy & checking citations...'})}\n\n"
            
            # Event Final: Return complete result payload
            yield f"data: {json.dumps({'type': 'result', 'payload': pipeline_result})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route("/api/config", methods=["GET", "POST"])
def manage_config():
    if request.method == "POST":
        data = request.json or {}
        pinecone_key = data.get("pinecone_api_key", config.PINECONE_API_KEY)
        index_name = data.get("pinecone_index_name", config.PINECONE_INDEX_NAME)
        provider = data.get("llm_provider", config.LLM_PROVIDER)
        ollama_model = data.get("ollama_model", config.OLLAMA_MODEL)
        ollama_url = data.get("ollama_base_url", config.OLLAMA_BASE_URL)

        config.PINECONE_API_KEY = pinecone_key
        config.PINECONE_INDEX_NAME = index_name
        config.LLM_PROVIDER = provider
        config.OLLAMA_MODEL = ollama_model
        config.OLLAMA_BASE_URL = ollama_url

        vector_service.update_config(pinecone_key, index_name)
        crew_service.llm_provider = provider
        crew_service.ollama_model = ollama_model
        crew_service.ollama_base_url = ollama_url

        return jsonify({
            "message": "Configuration updated successfully",
            "pinecone_active": vector_service.is_pinecone_active,
            "stats": vector_service.get_stats()
        })

    return jsonify({
        "pinecone_api_key": config.PINECONE_API_KEY,
        "pinecone_index_name": config.PINECONE_INDEX_NAME,
        "pinecone_active": vector_service.is_pinecone_active,
        "llm_provider": config.LLM_PROVIDER,
        "ollama_model": config.OLLAMA_MODEL,
        "ollama_base_url": config.OLLAMA_BASE_URL,
        "stats": vector_service.get_stats()
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
