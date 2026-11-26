import os
import re
import zlib
import json
import time
import threading
import tkinter as tk
from tkinter import filedialog, scrolledtext
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

# 1. Load your Gemini API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found! Make sure .env is saved in the same folder as app.py.")

client = genai.Client(api_key=api_key)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(_file_)), "faiss_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

DIM = 2048
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "its", "as", "if", "not", "can",
    "will", "we", "you", "they", "their", "which", "have", "has", "had"
}

index = None
chunks = []
idf_weights = None

def tokenize(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return words + bigrams

def compute_idf_weights(all_tokens_list):
    n_docs = len(all_tokens_list)
    df = np.zeros(DIM, dtype="float32")
    for tokens in all_tokens_list:
        seen = set()
        for t in tokens:
            idx = zlib.crc32(t.encode("utf-8")) % DIM
            if idx not in seen:
                df[idx] += 1.0
                seen.add(idx)
    return (np.log((n_docs + 1.0) / (df + 1.0)) + 1.0).astype("float32")

def embed_texts_local(texts, idf, precomputed_tokens=None):
    vectors = np.zeros((len(texts), DIM), dtype="float32")
    for row, text in enumerate(texts):
        tokens = precomputed_tokens[row] if precomputed_tokens is not None else tokenize(text)
        if not tokens:
            continue
        for t in tokens:
            idx = zlib.crc32(t.encode("utf-8")) % DIM
            vectors[row, idx] += 1.0
        nz = vectors[row] > 0
        vectors[row, nz] = (1.0 + np.log(vectors[row, nz])) * idf[nz]
        norm = np.linalg.norm(vectors[row])
        if norm > 0:
            vectors[row] /= norm
    return vectors

def split_into_chunks(text, chunk_size=2000, overlap=250):
    result = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            result.append(chunk)
        start += chunk_size - overlap
    return result

def load_pdf_file():
    file_path = filedialog.askopenfilename(
        title="Select a PDF file",
        filetypes=[("PDF files", "*.pdf")]
    )
    if not file_path:
        return

    file_name = os.path.basename(file_path)
    file_size = os.path.getsize(file_path)
    cache_key = f"local_{file_name}_{file_size}"
    faiss_path = os.path.join(CACHE_DIR, f"{cache_key}.faiss")
    json_path = os.path.join(CACHE_DIR, f"{cache_key}.json")

    status_label.config(text=f"Loading: {file_name}...")
    load_button.config(state="disabled")
    send_button.config(state="disabled")
    entry_box.config(state="disabled")
    append_message("System", f"Reading and indexing '{file_name}' locally... Please wait.", "sys")

    def worker():
        global index, chunks, idf_weights
        try:
            # Load instantly from disk if already indexed before
            if os.path.exists(faiss_path) and os.path.exists(json_path):
                new_index = faiss.read_index(faiss_path)
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                chunks = data["chunks"]
                idf_weights = np.array(data["idf"], dtype="float32")
                index = new_index
                root.after(0, lambda n=file_name, c=len(chunks): on_pdf_loaded(n, c, from_cache=True))
                return

            reader = PdfReader(file_path)
            full_text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"

            new_chunks = split_into_chunks(full_text)
            if not new_chunks:
                raise ValueError("No readable text found in this PDF (it might be a scanned image).")

            # Build local embeddings + FAISS index (0 API calls!)
            tokenized_chunks = [tokenize(c) for c in new_chunks]
            new_idf = compute_idf_weights(tokenized_chunks)
            vectors = embed_texts_local(new_chunks, new_idf, precomputed_tokens=tokenized_chunks)

            new_index = faiss.IndexFlatIP(DIM)
            new_index.add(vectors)

            # Save cache to disk
            faiss.write_index(new_index, faiss_path)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"chunks": new_chunks, "idf": new_idf.tolist()}, f, ensure_ascii=False)

            chunks = new_chunks
            idf_weights = new_idf
            index = new_index
            root.after(0, lambda n=file_name, c=len(new_chunks): on_pdf_loaded(n, c, from_cache=False))
        except Exception as e:
            err = str(e)
            root.after(0, lambda m=err: on_pdf_error(m))

    threading.Thread(target=worker, daemon=True).start()

def on_pdf_loaded(file_name, num_chunks, from_cache=False):
    tag_text = "from cache" if from_cache else "indexed locally"
    status_label.config(text=f"Loaded: {file_name} ({num_chunks} chunks, {tag_text})")
    load_button.config(state="normal")
    send_button.config(state="normal")
    entry_box.config(state="normal")
    entry_box.focus()
    append_message("AI", f"Ready! Loaded '{file_name}' ({num_chunks} sections). Ask me anything!", "ai")

def on_pdf_error(err_msg):
    status_label.config(text="Failed to load PDF")
    load_button.config(state="normal")
    append_message("System", f"Error: {err_msg}", "sys")

def ask_assistant(question):
    words = question.lower().split()
    wants_whole_pdf = any(w in words for w in ["all", "every", "entire", "whole", "summarize", "summary"])

    if wants_whole_pdf and len(chunks) <= 15:
        context = "\n\n---\n\n".join(chunks)
    else:
        q_vector = embed_texts_local([question], idf_weights)
        k = min(6, len(chunks))
        distances, indices = index.search(q_vector, k=k)
        context = "\n\n---\n\n".join([chunks[i] for i in indices[0] if i != -1])

    prompt = f"""You are a helpful assistant answering questions based on a PDF document.
Use the PDF excerpts below to answer the user's question clearly and accurately.
If the answer is not in the excerpts, say so honestly. (If they are just greeting you, reply politely.)

PDF Excerpts:
{context}

Question: {question}"""

    models_to_try = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    last_error = None
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            return response.text
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e) or "429" in str(e):
                time.sleep(1)
                continue
            raise e

    raise last_error

# --- GUI Functions ---
def append_message(sender, message, tag):
    chat_box.config(state="normal")
    chat_box.insert(tk.END, f"{sender}: ", tag)
    chat_box.insert(tk.END, f"{message}\n\n")
    chat_box.config(state="disabled")
    chat_box.see(tk.END)

def send_message(event=None):
    question = entry_box.get().strip()
    if not question or index is None:
        return

    entry_box.delete(0, tk.END)
    append_message("You", question, "user")

    send_button.config(state="disabled", text="Thinking...")
    entry_box.config(state="disabled")
    load_button.config(state="disabled")

    def worker():
        try:
            answer = ask_assistant(question)
        except Exception as e:
            answer = f"Error: {e}"
        root.after(0, lambda ans=answer: show_reply(ans))

    threading.Thread(target=worker, daemon=True).start()

def show_reply(answer):
    append_message("AI", answer, "ai")
    send_button.config(state="normal", text="Send")
    entry_box.config(state="normal")
    load_button.config(state="normal")
    entry_box.focus()

# --- Build the Window ---
root = tk.Tk()
root.title("PDF AI Assistant (FAISS + Gemini)")
root.geometry("680x550")
root.configure(bg="#1e1e2e")

top_frame = tk.Frame(root, bg="#1e1e2e")
top_frame.pack(side=tk.TOP, padx=12, pady=(12, 6), fill=tk.X)

load_button = tk.Button(
    top_frame, text="Load PDF", command=load_pdf_file,
    bg="#a6e3a1", fg="#1e1e2e", font=("Segoe UI", 10, "bold"),
    relief="flat", padx=14, pady=6, cursor="hand2"
)
load_button.pack(side=tk.LEFT)

status_label = tk.Label(
    top_frame, text="No PDF loaded yet",
    bg="#1e1e2e", fg="#cdd6f4", font=("Segoe UI", 10), padx=10
)
status_label.pack(side=tk.LEFT)

bottom_frame = tk.Frame(root, bg="#1e1e2e")
bottom_frame.pack(side=tk.BOTTOM, padx=12, pady=(6, 12), fill=tk.X)

entry_box = tk.Entry(
    bottom_frame, font=("Segoe UI", 11),
    bg="#313244", fg="#ffffff", insertbackground="#ffffff",
    disabledbackground="#252535", disabledforeground="#6c7086",
    highlightthickness=2, highlightbackground="#585b70", highlightcolor="#89b4fa",
    relief="flat", state="disabled"
)
entry_box.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
entry_box.bind("<Return>", send_message)

send_button = tk.Button(
    bottom_frame, text="Send", command=send_message,
    bg="#89b4fa", fg="#1e1e2e", font=("Segoe UI", 10, "bold"),
    relief="flat", padx=16, pady=6, state="disabled", cursor="hand2"
)
send_button.pack(side=tk.RIGHT)

chat_box = scrolledtext.ScrolledText(
    root, wrap=tk.WORD, state="disabled", height=10,
    bg="#2b2b3c", fg="#ffffff", font=("Segoe UI", 11),
    padx=12, pady=12, relief="flat"
)
chat_box.pack(padx=12, pady=6, fill=tk.BOTH, expand=True)

chat_box.tag_config("user", foreground="#89b4fa", font=("Segoe UI", 11, "bold"))
chat_box.tag_config("ai", foreground="#a6e3a1", font=("Segoe UI", 11, "bold"))
chat_box.tag_config("sys", foreground="#f9e2af", font=("Segoe UI", 11, "bold"))

append_message("System", "Click 'Load PDF' at the top left to choose a PDF file.", "sys")

root.mainloop()