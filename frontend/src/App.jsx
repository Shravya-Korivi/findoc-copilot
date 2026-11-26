import { useRef, useState } from "react";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");
const API_KEY = import.meta.env.VITE_API_KEY || "";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const fileInputRef = useRef(null);

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    setUploadStatus(`Uploading ${file.name}...`);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE_URL}/upload`, {
        method: "POST",
        headers: { "X-API-Key": API_KEY },
        body: formData,
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (${res.status})`);
      }

      setUploadStatus(`Indexed ${data.filename} (${data.chunks} chunks)`);
    } catch (err) {
      setUploadStatus(`Error: ${err.message}`);
    } finally {
      setIsUploading(false);
      event.target.value = "";
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isStreaming) return;

    // Append the user message and an empty assistant placeholder we stream into.
    const assistantIndex = messages.length + 1;
    setMessages((prev) => [
      ...prev,
      { role: "user", text: trimmed, sources: [] },
      { role: "assistant", text: "", sources: [] },
    ]);
    setQuestion("");
    setIsStreaming(true);

    try {
      const res = await fetch(`${API_BASE_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-API-Key": API_KEY,
        },
        body: JSON.stringify({ question: trimmed }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Request failed (${res.status})`);
      }
      if (!res.body) {
        throw new Error("Streaming response body is unavailable");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      const handleEventBlock = (block) => {
        for (const line of block.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const payload = JSON.parse(line.slice(6));

          if (payload.type === "token") {
            setMessages((prev) =>
              prev.map((msg, i) =>
                i === assistantIndex
                  ? { ...msg, text: msg.text + payload.text }
                  : msg
              )
            );
          } else if (payload.type === "sources") {
            setMessages((prev) =>
              prev.map((msg, i) =>
                i === assistantIndex
                  ? { ...msg, sources: payload.sources || [] }
                  : msg
              )
            );
          } else if (payload.type === "error") {
            setMessages((prev) =>
              prev.map((msg, i) =>
                i === assistantIndex
                  ? { ...msg, text: msg.text || payload.message }
                  : msg
              )
            );
          }
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";
        for (const block of blocks) {
          handleEventBlock(block);
        }
      }

      if (buffer.trim()) {
        handleEventBlock(buffer);
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((msg, i) =>
          i === assistantIndex ? { ...msg, text: `Error: ${err.message}` } : msg
        )
      );
    } finally {
      setIsStreaming(false);
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>FinDoc Copilot</h1>
          <p className="subtitle">
            Upload financial PDFs and ask grounded questions with citations.
          </p>
        </div>

        <div className="upload-controls">
          <input
            ref={fileInputRef}
            type="file"
            accept="application/pdf,.pdf"
            onChange={handleFileChange}
            hidden
          />
          <button
            type="button"
            className="upload-btn"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {isUploading ? "Uploading..." : "Upload PDF"}
          </button>
          {uploadStatus && <span className="upload-status">{uploadStatus}</span>}
        </div>
      </header>

      <main className="chat-list">
        {messages.length === 0 ? (
          <p className="empty-state">
            Upload an invoice, bank statement, or financial report to begin.
          </p>
        ) : (
          messages.map((msg, idx) => (
            <div key={idx} className={`message message-${msg.role}`}>
              <div className="message-role">
                {msg.role === "user" ? "You" : "FinDoc Copilot"}
              </div>
              <div className="message-text">
                {msg.text || (isStreaming && msg.role === "assistant" ? "..." : "")}
              </div>
              {msg.sources?.length > 0 && (
                <div className="citations">
                  <span className="citations-label">Sources:</span>
                  {msg.sources.map((src, sIdx) => (
                    <span key={sIdx} className="citation-pill">
                      {src.filename} (p. {src.page})
                    </span>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </main>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about your uploaded documents..."
          disabled={isStreaming}
        />
        <button type="submit" disabled={isStreaming || !question.trim()}>
          {isStreaming ? "Streaming..." : "Send"}
        </button>
      </form>
    </div>
  );
}
