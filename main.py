# main.py
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# --- LangChain / retriever imports ---
# adjust if your package versions require different import paths
from langchain_community.retrievers import ArxivRetriever, TavilySearchAPIRetriever, WikipediaRetriever
from langchain.chat_models import init_chat_model
from langchain.schema import HumanMessage  # used to build chat messages; adjust if your version differs

# CORS middleware import
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()  # loads .env into environment

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is not set in environment (.env).")
if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY is not set in environment (.env).")

# Initialize retrievers (parameters taken from your snippets / sensible defaults)
arxiv_retriever = ArxivRetriever(
    load_max_docs=2,
    get_ful_documents=True,
)

tavily_retriever = TavilySearchAPIRetriever(k=5)

wiki_retriever = WikipediaRetriever()

# Initialize Gemini LLM via LangChain helper (user provided pattern)
llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")


# FastAPI app
app = FastAPI(title="Multi-Retriever Q&A with Gemini")

# ----------------- CORS configuration -----------------
# Recommended: set ALLOWED_ORIGINS in your Render env (comma-separated), e.g.:
# ALLOWED_ORIGINS="https://your-frontend.com,https://www.your-frontend.com"
# If ALLOWED_ORIGINS is not set, this defaults to "*" (allow-all) but will disable credentials.
_allowed = os.getenv("ALLOWED_ORIGINS", "*").strip()
if _allowed == "*" or _allowed == "":
    _allow_origins = ["*"]
    _allow_credentials = False  # browsers block credentials with allow_origins ["*"]
else:
    # split comma-separated list, strip whitespace
    _allow_origins = [o.strip() for o in _allowed.split(",") if o.strip()]
    _allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
# -----------------------------------------------------

# Mount static files directory
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve the main page at root URL
@app.get("/")
async def read_root():
    return FileResponse('static/index.html')

# ThreadPoolExecutor for running blocking calls without blocking the event loop
executor = ThreadPoolExecutor(max_workers=8)


class AskRequest(BaseModel):
    question: str
    include_sources: Optional[bool] = True
    max_docs_per_retriever: Optional[int] = 5


class DocSummary(BaseModel):
    source: Optional[str]
    title: Optional[str]
    snippet: str
    metadata: Dict[str, Any] = {}


class AskResponse(BaseModel):
    answer: str
    docs: List[DocSummary] = []
    raw_llm_response: Optional[Dict[str, Any]] = None


# Helper: safely call retriever.get_relevant_documents (some retrievers have different method names)
def _safe_get_documents(retriever, query: str) -> List:
    """
    Try common retrieval method names (get_relevant_documents, get_documents) and
    return list of Document-like objects.
    """
    for method_name in ("get_relevant_documents", "get_relevant_document", "get_documents", "get_docs"):
        method = getattr(retriever, method_name, None)
        if callable(method):
            try:
                return method(query)
            except TypeError:
                # some methods require extra args (like k). Try without.
                try:
                    return method(query, k=getattr(retriever, "k", None))
                except Exception:
                    continue
            except Exception:
                # bubble up for visibility
                raise
    raise AttributeError(f"No usable retrieval method found on retriever {retriever!r}")


def format_docs_for_context(docs: List) -> str:
    """
    Create a context string for the LLM consisting of numbered document snippets.
    Also returns a list of doc metadata for results.
    """
    parts = []
    for i, d in enumerate(docs, start=1):
        text = getattr(d, "page_content", None) or getattr(d, "content", None) or str(d)
        metadata = getattr(d, "metadata", {}) or {}
        # include a header per doc with possible title/source
        title = metadata.get("title") or metadata.get("paper_title") or metadata.get("source") or metadata.get("id")
        header = f"[Doc {i}] Title: {title}" if title else f"[Doc {i}]"
        source = metadata.get("source") or metadata.get("url") or metadata.get("paper_id") or ""
        parts.append(f"{header}\nSource: {source}\n\n{text}")
    return "\n\n---\n\n".join(parts)


def summarize_doc_for_output(d) -> DocSummary:
    metadata = getattr(d, "metadata", {}) or {}
    text = getattr(d, "page_content", None) or getattr(d, "content", None) or str(d)
    snippet = text[:800] + ("..." if len(text) > 800 else "")
    return DocSummary(
        source=metadata.get("source") or metadata.get("url"),
        title=metadata.get("title") or metadata.get("paper_title"),
        snippet=snippet,
        metadata=metadata,
    )


def extract_text_from_llm_result(result) -> (str, Dict[str, Any]):
    """
    The shape of llm return values can vary between LangChain versions.
    Try a few common access patterns and also return the raw object as dict where possible.
    """
    # If the llm was called and returns a string directly
    if isinstance(result, str):
        return result, {"raw": str(result)}

    # If result is a list of messages (most common case for newer LangChain versions)
    if isinstance(result, (list, tuple)) and len(result) > 0:
        candidate = result[0]
        # Try to get content from the message
        text = getattr(candidate, "content", None) or getattr(candidate, "text", None)
        if text:
            return text, {"message_type": type(candidate).__name__}

    # If llm returned a ChatResult-like with .generations
    try:
        if hasattr(result, "generations"):
            gens = result.generations
            # gens could be nested lists: gens[0][0].text or .message.content
            try:
                first = gens[0][0]
                text = getattr(first, "text", None) or getattr(first, "message", None) and getattr(first.message, "content", None)
                if text:
                    return text, {"generations": "found"}
            except Exception:
                pass
    except Exception:
        pass

    # If result has direct content attribute (some LangChain message objects)
    if hasattr(result, "content"):
        return result.content, {"direct_content": True}

    # Try to handle single message objects directly
    if hasattr(result, "text"):
        return result.text, {"direct_text": True}

    # Fallback: convert to string and try to extract content
    result_str = str(result)
    # Try to extract content from string representation if it looks like a message object
    if "content='" in result_str:
        try:
            # Extract content between content=' and the next ' that's not escaped
            import re
            match = re.search(r"content='([^']*(?:\\'[^']*)*)'", result_str)
            if match:
                content = match.group(1).replace("\\'", "'")  # Unescape single quotes
                return content, {"extracted_from_str": True}
        except Exception:
            pass
    
    return result_str, {"raw": repr(result)}


async def call_llm_blocking(prompt_text: str):
    """
    Run the LLM call in a thread to avoid blocking the event loop.
    Adjust the actual call site depending on your langchain version.
    """
    def _call():
        # best-effort: call as a chat model with a single HumanMessage
        try:
            response = llm([HumanMessage(content=prompt_text)])
            return response
        except TypeError:
            # maybe llm.generate or llm.predict is the method
            try:
                return llm.generate([prompt_text])
            except Exception:
                # as a last resort, try llm.predict
                return llm.predict(prompt_text)

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, _call)


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question cannot be empty.")

    # run retrievers concurrently in threads (they are often blocking network calls)
    loop = asyncio.get_event_loop()

    async def run_retriever(retriever):
        return await loop.run_in_executor(executor, _safe_get_documents, retriever, question)

    # kick off tasks
    tasks = [
        asyncio.create_task(run_retriever(arxiv_retriever)),
        asyncio.create_task(run_retriever(tavily_retriever)),
        asyncio.create_task(run_retriever(wiki_retriever)),
    ]

    try:
        arxiv_docs, tavily_docs, wiki_docs = await asyncio.gather(*tasks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {e}")

    # flatten and limit documents (user param)
    all_docs = []
    limit = max(1, req.max_docs_per_retriever or 5)
    for docs in (arxiv_docs or [])[:limit]:
        all_docs.append(docs)
    for docs in (tavily_docs or [])[:limit]:
        all_docs.append(docs)
    for docs in (wiki_docs or [])[:limit]:
        all_docs.append(docs)

    # If retrievers returned Document-like objects directly or lists, flatten if nested
    # Sometimes each call returns a list of docs, sometimes a single doc object.
    flattened = []
    for item in all_docs:
        if isinstance(item, (list, tuple)):
            flattened.extend(item)
        else:
            flattened.append(item)

    if not flattened:
        # no docs found -> still call LLM but warn
        context_text = "No retrieved documents found for the query."
    else:
        context_text = format_docs_for_context(flattened)

    prompt = (
        "You are a helpful assistant. Answer the question based ONLY on the provided context. "
        "If the context does not contain enough information, say you don't have enough info. "
        "Cite doc numbers in square brackets like [Doc 1], [Doc 2] when you refer to them.\n\n"
        f"Context:\n{context_text}\n\nQuestion: {question}\n\nAnswer:"
    )

    # call LLM
    try:
        raw_llm_result = await call_llm_blocking(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calling LLM: {e}")

    answer_text, llm_meta = extract_text_from_llm_result(raw_llm_result)

    # prepare doc summaries for response
    doc_summaries = [summarize_doc_for_output(d) for d in flattened]

    return AskResponse(answer=answer_text, docs=doc_summaries, raw_llm_response=llm_meta)
