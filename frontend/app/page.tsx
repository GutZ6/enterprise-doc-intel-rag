"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  FileText,
  Loader2,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

type RetrievalMode = "hybrid_rerank" | "hybrid" | "dense";

interface DocItem {
  id: string;
  filename: string;
  file_type: string;
  status: "pending" | "processing" | "ready" | "failed";
  error_message: string | null;
  chunk_count: number;
  deduplicated?: boolean;
}

interface Citation {
  citation_number: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  section_title: string | null;
  snippet: string;
  score: number;
}

interface Faithfulness {
  grounded_score: number | null;
  verdict: "grounded" | "partial" | "unsupported" | "unverified";
  unsupported_claims: string[];
}

interface Turn {
  id: string;
  question: string;
  answer: string;
  mode: string;
  retrieval_latency_ms: number | null;
  used_citation_numbers: number[];
  citations: Citation[];
  faithfulness: Faithfulness | null;
  streaming: boolean;
}

const MODE_OPTIONS: { value: RetrievalMode; label: string; hint: string }[] = [
  { value: "hybrid_rerank", label: "Hybrid + Rerank", hint: "Dense + BM25 + RRF + Cross-Encoder" },
  { value: "hybrid", label: "Hybrid (RRF)", hint: "pgvector + Postgres tsvector" },
  { value: "dense", label: "Dense Only", hint: "pgvector cosine similarity" },
];

export default function Home() {
  const [docs, setDocs] = useState<DocItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [querying, setQuerying] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [activeCitation, setActiveCitation] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const citationRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const fetchDocs = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (res.ok) {
        const data: DocItem[] = await res.json();
        setDocs(data);
      }
    } catch {
      // Backend might still be starting
    }
  }, []);

  useEffect(() => {
    fetchDocs();
  }, [fetchDocs]);

  useEffect(() => {
    const hasPending = docs.some((d) => d.status === "pending" || d.status === "processing");
    if (!hasPending) return;
    const timer = setInterval(fetchDocs, 2000);
    return () => clearInterval(timer);
  }, [docs, fetchDocs]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    setUploadNotice(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(`${API_URL}/documents/upload`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Upload failed" }));
        throw new Error(err.detail || "Upload failed");
      }
      const data: DocItem = await res.json();
      if (data.deduplicated) {
        setUploadNotice(`Already indexed (${data.filename}) — skipped duplicate.`);
      }
      await fetchDocs();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDelete = async (id: string) => {
    await fetch(`${API_URL}/documents/${id}`, { method: "DELETE" });
    setSelectedDocIds((prev) => prev.filter((item) => item !== id));
    await fetchDocs();
  };

  const toggleDocSelect = (id: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const runQuery = async (e?: React.FormEvent, overrideQuestion?: string) => {
    if (e) e.preventDefault();
    const q = (overrideQuestion ?? question).trim();
    if (q.length < 2 || querying) return;
    setQuestion("");

    const turnId = crypto.randomUUID();
    const newTurn: Turn = {
      id: turnId,
      question: q,
      answer: "",
      mode,
      retrieval_latency_ms: null,
      used_citation_numbers: [],
      citations: [],
      faithfulness: null,
      streaming: true,
    };

    setTurns((prev) => [newTurn, ...prev]);
    setQuerying(true);
    setQueryError(null);

    try {
      const res = await fetch(`${API_URL}/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          top_k: 5,
          mode,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          verify: true,
        }),
      });
      if (!res.ok || !res.body) {
        throw new Error("Streaming query failed");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          const eventMatch = block.match(/^event:\s*(.+)$/m);
          const dataMatch = block.match(/^data:\s*(.+)$/m);
          if (!eventMatch || !dataMatch) continue;
          const eventName = eventMatch[1].trim();
          const payload = JSON.parse(dataMatch[1]);

          if (eventName === "citations") {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? {
                      ...t,
                      mode: payload.mode,
                      retrieval_latency_ms: payload.retrieval_latency_ms,
                      citations: payload.citations,
                    }
                  : t
              )
            );
          } else if (eventName === "token") {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId ? { ...t, answer: t.answer + payload.delta } : t
              )
            );
          } else if (eventName === "done") {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? {
                      ...t,
                      used_citation_numbers: payload.used_citation_numbers || [],
                      faithfulness: payload.faithfulness || null,
                      streaming: false,
                    }
                  : t
              )
            );
          }
        }
      }
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query failed");
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, streaming: false } : t))
      );
    } finally {
      setQuerying(false);
    }
  };

  const jumpToCitation = (turnId: string, num: number) => {
    const key = `${turnId}:${num}`;
    setActiveCitation(key);
    citationRefs.current[key]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const renderAnswerWithCitations = (turnId: string, text: string) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = part.match(/^\[(\d+)\]$/);
      if (!match) return <span key={idx}>{part}</span>;
      const num = Number(match[1]);
      const isActive = activeCitation === `${turnId}:${num}`;
      return (
        <button
          key={idx}
          type="button"
          onClick={() => jumpToCitation(turnId, num)}
          className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 text-xs font-semibold transition ${
            isActive
              ? "bg-indigo-500 text-white ring-2 ring-indigo-300"
              : "bg-indigo-500/20 text-indigo-300 hover:bg-indigo-500/40"
          }`}
        >
          [{num}]
        </button>
      );
    });
  };

  const readyCount = docs.filter((d) => d.status === "ready").length;

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside className="flex w-80 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60 p-4">
        <div className="mb-4 flex items-center gap-2">
          <BookOpen className="h-5 w-5 text-indigo-400" />
          <h1 className="text-base font-semibold tracking-tight">DocIntel RAG</h1>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx,.txt"
          onChange={handleUpload}
          className="hidden"
        />
        <button
          type="button"
          disabled={uploading}
          onClick={() => fileInputRef.current?.click()}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
        >
          {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
          {uploading ? "Uploading..." : "Upload PDF / DOCX / TXT"}
        </button>

        {uploadNotice && (
          <p className="mt-2 rounded bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
            {uploadNotice}
          </p>
        )}
        {uploadError && (
          <p className="mt-2 rounded bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300">
            {uploadError}
          </p>
        )}

        <div className="mt-5 mb-2 flex items-center justify-between text-xs font-medium text-slate-400">
          <span>DOCUMENTS ({docs.length})</span>
          {selectedDocIds.length > 0 && (
            <button
              type="button"
              onClick={() => setSelectedDocIds([])}
              className="text-indigo-400 hover:underline"
            >
              Clear filter ({selectedDocIds.length})
            </button>
          )}
        </div>

        <div className="flex-1 space-y-2 overflow-y-auto pr-1">
          {docs.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
              No documents uploaded yet.
            </div>
          ) : (
            docs.map((doc) => {
              const checked = selectedDocIds.includes(doc.id);
              return (
                <div
                  key={doc.id}
                  className={`group rounded-lg border p-2.5 transition ${
                    checked
                      ? "border-indigo-500/60 bg-indigo-950/30"
                      : "border-slate-800 bg-slate-900 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      disabled={doc.status !== "ready"}
                      onChange={() => toggleDocSelect(doc.id)}
                      className="mt-1 h-3.5 w-3.5 accent-indigo-500"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <FileText className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                        <p className="truncate text-xs font-medium text-slate-200" title={doc.filename}>
                          {doc.filename}
                        </p>
                      </div>
                      <div className="mt-1.5 flex items-center gap-2 text-[11px]">
                        {doc.status === "ready" && (
                          <span className="inline-flex items-center gap-1 text-emerald-400">
                            <CheckCircle2 className="h-3 w-3" /> {doc.chunk_count} chunks
                          </span>
                        )}
                        {(doc.status === "pending" || doc.status === "processing") && (
                          <span className="inline-flex items-center gap-1 text-amber-400">
                            <Loader2 className="h-3 w-3 animate-spin" /> {doc.status}
                          </span>
                        )}
                        {doc.status === "failed" && (
                          <span className="inline-flex items-center gap-1 text-rose-400" title={doc.error_message || "Failed"}>
                            <AlertCircle className="h-3 w-3" /> failed
                          </span>
                        )}
                        <span className="uppercase text-slate-500">{doc.file_type}</span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDelete(doc.id)}
                      className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-slate-800 hover:text-rose-400 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      <main className="flex flex-1 flex-col p-6 md:p-8">
        <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col">
          <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-semibold text-white">Enterprise Document Intelligence</h2>
              <p className="text-xs text-slate-400">
                {selectedDocIds.length > 0
                  ? `Searching ${selectedDocIds.length} selected document(s)`
                  : `Searching all ${readyCount} indexed document(s)`}
              </p>
            </div>

            <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 p-1">
              {MODE_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setMode(opt.value)}
                  title={opt.hint}
                  className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                    mode === opt.value
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={runQuery} className="mb-4 flex gap-2">
            <div className="relative flex-1">
              <Search className="absolute top-3 left-3.5 h-4 w-4 text-slate-500" />
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a question about your uploaded documents..."
                className="w-full rounded-xl border border-slate-800 bg-slate-900 py-2.5 pr-4 pl-10 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={querying || readyCount === 0}
              className="flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              {querying ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Ask
            </button>
          </form>

          {turns.length === 0 && readyCount > 0 && (
            <div className="mb-6 flex flex-wrap gap-2">
              {[
                "What skills or technologies are mentioned?",
                "Summarize the main experience or key findings.",
                "What education or certifications are listed?",
              ].map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => runQuery(undefined, sample)}
                  className="rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 text-xs text-slate-300 transition hover:border-indigo-500/60 hover:text-white"
                >
                  {sample}
                </button>
              ))}
            </div>
          )}

          {queryError && (
            <div className="mb-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-300">
              {queryError}
            </div>
          )}

          <div className="space-y-8">
            {turns.map((turn) => (
              <div key={turn.id} className="space-y-4 rounded-2xl border border-slate-800/80 bg-slate-900/30 p-5">
                <p className="text-sm font-medium text-white">{turn.question}</p>

                <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold uppercase tracking-wider text-indigo-400">
                        Grounded Answer
                      </span>
                      {turn.streaming && (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-400" />
                      )}
                      {turn.faithfulness && turn.faithfulness.verdict !== "unverified" && (
                        <span
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium ${
                            turn.faithfulness.verdict === "grounded"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : turn.faithfulness.verdict === "partial"
                              ? "bg-amber-500/15 text-amber-300"
                              : "bg-rose-500/15 text-rose-300"
                          }`}
                        >
                          <ShieldCheck className="h-3 w-3" />
                          {turn.faithfulness.verdict}
                          {turn.faithfulness.grounded_score !== null &&
                            ` • ${Math.round(turn.faithfulness.grounded_score * 100)}%`}
                        </span>
                      )}
                    </div>
                    <span>
                      {turn.mode}
                      {turn.retrieval_latency_ms !== null && ` • ${turn.retrieval_latency_ms} ms`}
                    </span>
                  </div>

                  <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
                    {renderAnswerWithCitations(turn.id, turn.answer || (turn.streaming ? "" : "No answer generated."))}
                  </div>

                  {turn.faithfulness && turn.faithfulness.unsupported_claims.length > 0 && (
                    <div className="mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
                      Unsupported claims flagged: {turn.faithfulness.unsupported_claims.join("; ")}
                    </div>
                  )}
                </section>

                {turn.citations.length > 0 && (
                  <section>
                    <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Verifiable Sources ({turn.citations.length})
                    </h3>
                    <div className="space-y-2">
                      {turn.citations.map((c) => {
                        const key = `${turn.id}:${c.citation_number}`;
                        const isUsed = turn.used_citation_numbers.includes(c.citation_number);
                        const isActive = activeCitation === key;
                        return (
                          <div
                            key={c.chunk_id}
                            ref={(el) => {
                              citationRefs.current[key] = el;
                            }}
                            onClick={() => setActiveCitation(key)}
                            className={`cursor-pointer rounded-xl border p-3 transition ${
                              isActive
                                ? "border-indigo-500 bg-indigo-950/30 ring-1 ring-indigo-500/50"
                                : "border-slate-800 bg-slate-900/50 hover:border-slate-700"
                            }`}
                          >
                            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                              <div className="flex items-center gap-2">
                                <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-semibold text-indigo-300">
                                  [{c.citation_number}]
                                </span>
                                <span className="font-medium text-slate-200">{c.filename}</span>
                                {c.page_number && (
                                  <span className="text-slate-400">Page {c.page_number}</span>
                                )}
                                {c.section_title && (
                                  <span className="truncate text-slate-500">• {c.section_title}</span>
                                )}
                              </div>
                              <div className="flex items-center gap-2">
                                {isUsed && (
                                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[11px] text-emerald-300">
                                    Cited
                                  </span>
                                )}
                                <span className="text-[11px] text-slate-500">
                                  score: {c.score.toFixed(3)}
                                </span>
                              </div>
                            </div>
                            <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
                              {c.snippet}
                            </p>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                )}
              </div>
            ))}
          </div>
        </div>
      </main>
    </div>
  );
}