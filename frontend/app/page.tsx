"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  CloudUpload,
  CodeXml,
  Copy,
  ExternalLink,
  FileText,
  Loader2,
  Menu,
  MessageSquareText,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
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
  warmingUp?: boolean;
}

const MODE_OPTIONS: { value: RetrievalMode; label: string; hint: string }[] = [
  { value: "hybrid_rerank", label: "Hybrid + Rerank", hint: "Dense + BM25 + RRF + Cross-Encoder" },
  { value: "hybrid", label: "Hybrid (RRF)", hint: "pgvector + Postgres tsvector" },
  { value: "dense", label: "Dense Only", hint: "pgvector cosine similarity" },
];

const STARTER_PROMPTS = [
  { icon: Search, label: "Find key themes", question: "What are the key themes and takeaways in these documents?" },
  { icon: FileText, label: "Summarize a document", question: "Give me a concise summary of the most relevant document." },
  { icon: ShieldCheck, label: "Test abstention", question: "What is the company's refund policy?" },
  { icon: CircleHelp, label: "Compare details", question: "What important details appear across multiple documents?" },
];

function formatLatency(milliseconds: number) {
  if (milliseconds < 1000) return `${Math.round(milliseconds)} ms`;
  const totalSeconds = Math.floor(milliseconds / 1000);
  if (totalSeconds >= 60) {
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}m ${seconds}s`;
  }
  return `${(milliseconds / 1000).toFixed(1)}s`;
}

export default function Home() {
  const [docs, setDocs] = useState<DocItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadName, setUploadName] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deletingDocIds, setDeletingDocIds] = useState<string[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [querying, setQuerying] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [activeCitation, setActiveCitation] = useState<string | null>(null);
  const [sourcesOpen, setSourcesOpen] = useState<Record<string, boolean>>({});
  const [copiedTurnId, setCopiedTurnId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const deletingDocIdsRef = useRef(new Set<string>());
  const citationRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const latestTurnRef = useRef<HTMLElement | null>(null);
  const pendingScrollTurnIdRef = useRef<string | null>(null);

  const fetchDocs = useCallback(async () => {
    try {
      const res = await fetch(`${API_URL}/documents`);
      if (!res.ok) throw new Error("Unable to load documents.");
      const data: DocItem[] = await res.json();
      setDocs(data.filter((doc) => !deletingDocIdsRef.current.has(doc.id)));
    } catch (error) {
      console.error("Document list refresh failed:", error);
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => void fetchDocs(), 0);
    return () => window.clearTimeout(timer);
  }, [fetchDocs]);

  useEffect(() => {
    const hasPending = docs.some((doc) => doc.status === "pending" || doc.status === "processing");
    if (!hasPending) return;
    const timer = window.setInterval(() => void fetchDocs(), 2000);
    return () => window.clearInterval(timer);
  }, [docs, fetchDocs]);

  useEffect(() => {
    const pendingTurnId = pendingScrollTurnIdRef.current;
    if (!pendingTurnId || turns[0]?.id !== pendingTurnId || !latestTurnRef.current) return;
    latestTurnRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
    pendingScrollTurnIdRef.current = null;
  }, [turns]);

  const uploadOne = (file: File) =>
    new Promise<DocItem>((resolve, reject) => {
      const request = new XMLHttpRequest();
      const formData = new FormData();
      formData.append("file", file);
      setUploadName(file.name);
      setUploadProgress(0);
      request.open("POST", `${API_URL}/documents/upload`);
      request.upload.onprogress = (event) => {
        if (event.lengthComputable) setUploadProgress(Math.round((event.loaded / event.total) * 100));
      };
      request.onerror = () => reject(new Error("Upload failed. Check your connection and try again."));
      request.onload = () => {
        let payload: DocItem | { detail?: string };
        try {
          payload = JSON.parse(request.responseText);
        } catch {
          reject(new Error("The server returned an invalid upload response."));
          return;
        }
        if (request.status < 200 || request.status >= 300) {
          reject(new Error("detail" in payload ? payload.detail || "Upload failed." : "Upload failed."));
          return;
        }
        resolve(payload as DocItem);
      };
      request.send(formData);
    });

  const handleFiles = async (files: FileList | File[]) => {
    const accepted = Array.from(files).filter((file) => /\.(pdf|docx|txt)$/i.test(file.name));
    if (!accepted.length) {
      setUploadError("Choose a PDF, DOCX, or TXT file to upload.");
      return;
    }
    setUploading(true);
    setUploadError(null);
    setUploadNotice(null);
    const duplicates: string[] = [];
    try {
      for (const file of accepted) {
        const data = await uploadOne(file);
        if (data.deduplicated) duplicates.push(data.filename);
      }
      if (duplicates.length) {
        setUploadNotice(`Already indexed (SHA-256 match): ${duplicates.join(", ")}. Duplicate upload skipped.`);
      }
      await fetchDocs();
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : "Upload failed.");
      await fetchDocs();
    } finally {
      setUploading(false);
      setUploadProgress(0);
      setUploadName("");
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDelete = async (id: string) => {
    const docIndex = docs.findIndex((doc) => doc.id === id);
    const doc = docs[docIndex];
    if (!doc || deletingDocIdsRef.current.has(id)) return;

    const wasSelected = selectedDocIds.includes(id);
    deletingDocIdsRef.current.add(id);
    setDeletingDocIds((prev) => [...prev, id]);
    setDeleteError(null);
    setDocs((prev) => prev.filter((item) => item.id !== id));
    setSelectedDocIds((prev) => prev.filter((item) => item !== id));
    try {
      const res = await fetch(`${API_URL}/documents/${id}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`Could not delete document (${res.status}).`);
      await fetchDocs();
    } catch (error) {
      setDocs((prev) => {
        if (prev.some((item) => item.id === id)) return prev;
        const restored = [...prev];
        restored.splice(Math.min(docIndex, restored.length), 0, doc);
        return restored;
      });
      if (wasSelected) setSelectedDocIds((prev) => prev.includes(id) ? prev : [...prev, id]);
      setDeleteError(`${doc.filename}: ${error instanceof Error ? error.message : "Document delete failed."}`);
    } finally {
      deletingDocIdsRef.current.delete(id);
      setDeletingDocIds((prev) => prev.filter((item) => item !== id));
    }
  };

  const toggleDocSelect = (id: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  const runQuery = async (event?: React.FormEvent, overrideQuestion?: string) => {
    if (event) event.preventDefault();
    const queryText = (overrideQuestion ?? question).trim();
    if (queryText.length < 2 || querying) return;
    setQuestion("");

    const turnId = crypto.randomUUID();
    const newTurn: Turn = {
      id: turnId,
      question: queryText,
      answer: "",
      mode,
      retrieval_latency_ms: null,
      used_citation_numbers: [],
      citations: [],
      faithfulness: null,
      streaming: true,
    };
    pendingScrollTurnIdRef.current = turnId;
    setTurns((prev) => [newTurn, ...prev]);
    setQuerying(true);
    setQueryError(null);
    const warmupTimer = window.setTimeout(() => {
      setTurns((prev) => prev.map((turn) => turn.id === turnId ? { ...turn, warmingUp: true } : turn));
    }, 8000);

    try {
      const res = await fetch(`${API_URL}/query/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: queryText,
          top_k: 5,
          mode,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
          verify: true,
        }),
      });
      if (!res.ok || !res.body) {
        const detail = await res.text().catch(() => "");
        throw new Error(detail || `Streaming query failed (${res.status || "network error"}).`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedDone = false;
      let receivedFirstToken = false;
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
            setTurns((prev) => prev.map((turn) => turn.id === turnId
              ? { ...turn, mode: payload.mode, retrieval_latency_ms: payload.retrieval_latency_ms, citations: payload.citations }
              : turn));
          } else if (eventName === "token") {
            if (!receivedFirstToken) {
              receivedFirstToken = true;
              window.clearTimeout(warmupTimer);
            }
            setTurns((prev) => prev.map((turn) => turn.id === turnId
              ? { ...turn, answer: turn.answer + payload.delta, warmingUp: false }
              : turn));
          } else if (eventName === "done") {
            receivedDone = true;
            setTurns((prev) => prev.map((turn) => turn.id === turnId
              ? {
                  ...turn,
                  used_citation_numbers: payload.used_citation_numbers || [],
                  faithfulness: payload.faithfulness || null,
                  streaming: false,
                  warmingUp: false,
                }
              : turn));
          }
        }
      }
      if (!receivedDone) throw new Error("The answer stream ended before completion. Please try again.");
    } catch (error) {
      setQueryError(error instanceof Error ? error.message : "Query failed. Please try again.");
      setTurns((prev) => prev.map((turn) => turn.id === turnId ? { ...turn, streaming: false, warmingUp: false } : turn));
    } finally {
      window.clearTimeout(warmupTimer);
      setQuerying(false);
    }
  };

  const jumpToCitation = (turnId: string, citationNumber: number) => {
    const key = `${turnId}:${citationNumber}`;
    setActiveCitation(key);
    setSourcesOpen((prev) => ({ ...prev, [turnId]: true }));
    window.setTimeout(() => citationRefs.current[key]?.scrollIntoView({ behavior: "smooth", block: "center" }), 80);
  };

  const renderInline = (turnId: string, text: string, keyPrefix: string) => {
    const renderCitationTokens = (value: string, prefix: string) =>
      value.split(/(\[\d+\])/g).map((token, index) => {
        const key = `${prefix}-citation-${index}`;
        const citation = token.match(/^\[(\d+)\]$/);
        if (!citation) return <React.Fragment key={key}>{token}</React.Fragment>;
        const number = Number(citation[1]);
        const isActive = activeCitation === `${turnId}:${number}`;
        return (
          <button key={key} type="button" onClick={() => jumpToCitation(turnId, number)}
            aria-label={`Jump to source ${number}`}
            className={`mx-0.5 inline-flex items-center rounded-md border px-1.5 py-0.5 align-baseline text-[11px] font-semibold transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-300 ${
              isActive ? "border-indigo-400/50 bg-indigo-400/20 text-indigo-200" : "border-indigo-400/20 bg-indigo-400/10 text-indigo-300 hover:bg-indigo-400/20"
            }`}>
            [{number}]
          </button>
        );
      });
    const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
    return tokens.map((token, index) => {
      const key = `${keyPrefix}-${index}`;
      if (token.startsWith("**") && token.endsWith("**")) return <strong key={key} className="font-semibold text-zinc-50">{renderCitationTokens(token.slice(2, -2), key)}</strong>;
      if (token.startsWith("`") && token.endsWith("`")) return <code key={key} className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[0.9em] text-indigo-200">{token.slice(1, -1)}</code>;
      if (token.startsWith("*") && token.endsWith("*")) return <em key={key}>{renderCitationTokens(token.slice(1, -1), key)}</em>;
      return <React.Fragment key={key}>{renderCitationTokens(token, key)}</React.Fragment>;
    });
  };

  const renderAnswer = (turnId: string, text: string) => {
    const lines = text.split(/\r?\n/);
    const output: React.ReactNode[] = [];
    let listItems: string[] = [];
    const flushList = () => {
      if (!listItems.length) return;
      output.push(
        <ul key={`list-${output.length}`} className="my-3 list-disc space-y-1.5 pl-5 marker:text-indigo-300">
          {listItems.map((item, index) => <li key={index}>{renderInline(turnId, item, `li-${output.length}-${index}`)}</li>)}
        </ul>,
      );
      listItems = [];
    };
    lines.forEach((line, index) => {
      const bullet = line.match(/^\s*(?:[-*]|\d+\.)\s+(.+)$/);
      if (bullet) {
        listItems.push(bullet[1]);
        return;
      }
      flushList();
      if (!line.trim()) return;
      const heading = line.match(/^#{1,3}\s+(.+)$/);
      if (heading) {
        output.push(<h3 key={`heading-${index}`} className="mb-2 mt-4 text-sm font-semibold text-zinc-100">{renderInline(turnId, heading[1], `h-${index}`)}</h3>);
      } else {
        output.push(<p key={`paragraph-${index}`} className="my-2 leading-7">{renderInline(turnId, line, `p-${index}`)}</p>);
      }
    });
    flushList();
    return output;
  };

  const copyAnswer = async (turn: Turn) => {
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopiedTurnId(turn.id);
      window.setTimeout(() => setCopiedTurnId((current) => current === turn.id ? null : current), 1800);
    } catch {
      setQueryError("Could not copy the answer. Check your browser clipboard permissions.");
    }
  };

  const clearConversation = () => {
    setTurns([]);
    setQueryError(null);
    setActiveCitation(null);
    setSourcesOpen({});
  };

  const readyCount = docs.filter((doc) => doc.status === "ready").length;
  const totalChunks = docs.reduce((sum, doc) => sum + (doc.status === "ready" ? doc.chunk_count : 0), 0);
  const filteredReadyCount = selectedDocIds.length > 0 ? selectedDocIds.length : readyCount;
  const apiDocsUrl = `${API_URL.replace(/\/$/, "")}/docs`;

  return (
    <div className="relative min-h-screen bg-[#09090b] text-zinc-100 selection:bg-indigo-400/30">
      {sidebarOpen && <button aria-label="Close document sidebar" onClick={() => setSidebarOpen(false)} className="fixed inset-0 z-30 bg-black/65 backdrop-blur-sm lg:hidden" />}
      <aside className={`fixed inset-y-0 left-0 z-40 flex w-[min(88vw,340px)] shrink-0 flex-col border-r border-zinc-800/80 bg-[#0d0d10] transition-transform duration-300 lg:w-[300px] lg:translate-x-0 ${
        sidebarOpen ? "translate-x-0" : "-translate-x-full"
      }`}>
        <div className="flex h-[72px] items-center justify-between border-b border-zinc-800/80 px-5">
          <div className="flex items-center gap-3">
            <div className="grid h-9 w-9 place-items-center rounded-xl border border-indigo-400/20 bg-indigo-400/10 text-indigo-300">
              <BookOpen className="h-[18px] w-[18px]" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">DocIntel</h1>
              <p className="mt-0.5 text-[10px] font-medium uppercase tracking-[0.16em] text-zinc-500">Knowledge workspace</p>
            </div>
          </div>
          <button onClick={() => setSidebarOpen(false)} aria-label="Close sidebar" className="rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 lg:hidden"><X className="h-4 w-4" /></button>
        </div>

        <div className="px-4 pt-5">
          <input ref={fileInputRef} type="file" accept=".pdf,.docx,.txt" multiple onChange={(event) => event.target.files && void handleFiles(event.target.files)} className="hidden" />
          <button type="button" disabled={uploading} onClick={() => fileInputRef.current?.click()}
            onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(event) => { event.preventDefault(); setIsDragging(false); if (event.dataTransfer.files.length) void handleFiles(event.dataTransfer.files); }}
            className={`group w-full rounded-xl border border-dashed p-4 text-left transition duration-200 ${
              isDragging ? "border-indigo-400 bg-indigo-400/10" : "border-zinc-700 bg-zinc-900/40 hover:border-zinc-500 hover:bg-zinc-900/80"
            } disabled:cursor-wait disabled:opacity-70`}>
            <span className="flex items-center gap-3">
              <span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg border border-zinc-700 bg-zinc-800/80 text-zinc-300 group-hover:text-indigo-300">
                {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <CloudUpload className="h-4 w-4" />}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block text-xs font-medium text-zinc-200">{uploading ? `Uploading ${uploadName}` : "Drop files to index"}</span>
                <span className="mt-1 block text-[11px] text-zinc-500">{uploading ? `${uploadProgress}% uploaded` : "or click to browse · PDF, DOCX, TXT"}</span>
              </span>
              {!uploading && <Upload className="h-4 w-4 text-zinc-500 transition group-hover:text-indigo-300" />}
            </span>
            {uploading && <span className="mt-3 block h-1 overflow-hidden rounded-full bg-zinc-800"><span className="block h-full rounded-full bg-indigo-400 transition-all duration-200" style={{ width: `${uploadProgress}%` }} /></span>}
          </button>
          {uploadNotice && <div role="status" className="mt-3 flex gap-2 rounded-lg border border-amber-400/20 bg-amber-400/[0.06] p-2.5 text-[11px] leading-5 text-amber-200"><AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />{uploadNotice}</div>}
          {uploadError && <div role="alert" className="mt-3 flex items-start gap-2 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] p-2.5 text-[11px] leading-5 text-rose-200"><AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span className="min-w-0 flex-1">{uploadError}</span><button type="button" aria-label="Dismiss upload error" onClick={() => setUploadError(null)} className="text-rose-200/60 transition hover:text-rose-100"><X className="h-3.5 w-3.5" /></button></div>}
          {deleteError && <div role="alert" className="mt-3 flex items-start gap-2 rounded-lg border border-rose-400/20 bg-rose-400/[0.06] p-2.5 text-[11px] leading-5 text-rose-200"><AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span className="min-w-0 flex-1"><span className="font-medium">Delete failed. </span>{deleteError}</span><button type="button" aria-label="Dismiss delete error" onClick={() => setDeleteError(null)} className="text-rose-200/60 transition hover:text-rose-100"><X className="h-3.5 w-3.5" /></button></div>}
        </div>

        <div className="mt-7 flex items-center justify-between px-5">
          <div>
            <h2 className="text-[10px] font-semibold uppercase tracking-[0.16em] text-zinc-500">Document library</h2>
            <p className="mt-1.5 text-xs text-zinc-400">{readyCount} indexed <span className="px-1 text-zinc-700">·</span>{totalChunks} chunks</p>
          </div>
          {selectedDocIds.length > 0 && <button onClick={() => setSelectedDocIds([])} className="text-[10px] font-medium text-indigo-300 hover:text-indigo-200">Clear filter</button>}
        </div>
        <div className="mx-4 mt-4 flex items-center justify-between border-y border-zinc-800/70 py-2.5 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
          <span>{docs.length} {docs.length === 1 ? "document" : "documents"}</span>
          <span>{selectedDocIds.length ? `${selectedDocIds.length} selected` : "All searchable"}</span>
        </div>
        {deletingDocIds.length > 0 && (
          <div role="status" className="mx-4 mt-2 flex items-center gap-2 rounded-md border border-zinc-800/80 bg-zinc-900/50 px-2.5 py-2 text-[10px] text-zinc-400">
            <Loader2 className="h-3 w-3 animate-spin text-indigo-300" />
            Removing {deletingDocIds.length === 1 ? "document" : `${deletingDocIds.length} documents`}…
          </div>
        )}
        <div className="min-h-0 flex-1 space-y-1 overflow-y-auto px-3 py-2">
          {docs.length === 0 ? (
            <div className="mx-1 mt-2 rounded-xl border border-dashed border-zinc-800 p-5 text-center">
              <FileText className="mx-auto h-5 w-5 text-zinc-600" />
              <p className="mt-2 text-xs text-zinc-400">Your library is empty</p>
              <p className="mt-1 text-[11px] leading-5 text-zinc-600">Add a document to start asking grounded questions.</p>
            </div>
          ) : docs.map((doc) => {
            const checked = selectedDocIds.includes(doc.id);
            const statusClass = doc.status === "ready" ? "border-emerald-400/20 bg-emerald-400/[0.07] text-emerald-300"
              : doc.status === "failed" ? "border-rose-400/20 bg-rose-400/[0.07] text-rose-300"
              : doc.status === "processing" ? "border-indigo-400/20 bg-indigo-400/[0.07] text-indigo-200"
              : "border-zinc-700/70 bg-zinc-800/50 text-zinc-400";
            return (
              <div key={doc.id} className={`group rounded-lg border px-2.5 py-2 transition ${checked ? "border-indigo-400/20 bg-indigo-400/[0.06]" : "border-transparent hover:border-zinc-800 hover:bg-zinc-900/70"}`}>
                <div className="flex items-start gap-2.5">
                  <input aria-label={`Include ${doc.filename} in search`} type="checkbox" checked={checked} disabled={doc.status !== "ready"} onChange={() => toggleDocSelect(doc.id)} className="mt-1 h-3.5 w-3.5 shrink-0 accent-indigo-400 disabled:opacity-40" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <FileText className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                      <p className="truncate text-xs font-medium text-zinc-300" title={doc.filename}>{doc.filename}</p>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5 pl-[22px]">
                      <span className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-medium capitalize ${statusClass}`}>
                        {doc.status === "processing" && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
                        {doc.status === "ready" && <CheckCircle2 className="h-2.5 w-2.5" />}
                        {doc.status === "failed" && <AlertCircle className="h-2.5 w-2.5" />}
                        {doc.status}
                      </span>
                      <span className="text-[9px] uppercase tracking-wide text-zinc-600">{doc.file_type}</span>
                      {doc.status === "ready" && <span className="text-[9px] text-zinc-500">{doc.chunk_count} chunks</span>}
                    </div>
                    {doc.status === "failed" && doc.error_message && <p className="mt-1 pl-[22px] text-[10px] leading-4 text-rose-300/80">{doc.error_message}</p>}
                  </div>
                  <button type="button" onClick={() => void handleDelete(doc.id)} aria-label={`Delete ${doc.filename}`} title="Delete document" className="rounded-md p-1 text-zinc-600 opacity-100 transition hover:bg-rose-400/10 hover:text-rose-300 sm:opacity-0 sm:group-hover:opacity-100">
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
        <div className="border-t border-zinc-800/80 p-4">
          <div className="grid grid-cols-2 gap-2">
            <a href="https://github.com/GutZ6/enterprise-doc-intel-rag" target="_blank" rel="noreferrer" className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-[11px] text-zinc-500 transition hover:bg-zinc-800/70 hover:text-zinc-200">
              <CodeXml className="h-3.5 w-3.5" /> GitHub <ExternalLink className="ml-auto h-3 w-3 opacity-60" />
            </a>
            <a href={apiDocsUrl} target="_blank" rel="noreferrer" className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-[11px] text-zinc-500 transition hover:bg-zinc-800/70 hover:text-zinc-200">
              <BookOpen className="h-3.5 w-3.5" /> API Docs <ExternalLink className="ml-auto h-3 w-3 opacity-60" />
            </a>
          </div>
          <p className="mt-2 px-2 text-[9px] tracking-wide text-zinc-700">SECURE DOCUMENT INTELLIGENCE</p>
        </div>
      </aside>

      <main className="flex min-h-screen min-w-0 flex-col lg:ml-[300px]">
        <header className="sticky top-0 z-20 border-b border-zinc-800/70 bg-[#09090b]/90 backdrop-blur-xl">
          <div className="mx-auto flex min-h-[72px] max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:flex-nowrap sm:gap-4 sm:px-7 sm:py-0">
            <div className="flex min-w-0 flex-1 items-center gap-3">
              <button onClick={() => setSidebarOpen(true)} aria-label="Open document library" className="rounded-lg border border-zinc-800 p-2 text-zinc-400 transition hover:bg-zinc-800 lg:hidden"><Menu className="h-4 w-4" /></button>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <MessageSquareText className="hidden h-4 w-4 text-indigo-300 sm:block" />
                  <h2 className="truncate text-sm font-semibold tracking-tight text-zinc-100">Document Intelligence</h2>
                </div>
                <p className="mt-1 truncate text-[11px] text-zinc-500">
                  Searching <span className="font-medium text-zinc-300">{filteredReadyCount} {selectedDocIds.length ? "selected" : "indexed"} {filteredReadyCount === 1 ? "document" : "documents"}</span>
                </p>
              </div>
            </div>
            <div role="group" aria-label="Retrieval mode" className="flex w-full items-center gap-0.5 rounded-lg border border-zinc-800/90 bg-zinc-900/70 p-1 sm:w-auto">
              {MODE_OPTIONS.map((option) => (
                <button key={option.value} type="button" onClick={() => setMode(option.value)} title={option.hint}
                  className={`min-w-0 flex-1 rounded-md px-2 py-1.5 text-[10px] font-medium transition sm:flex-none sm:px-3 sm:text-[11px] ${
                    mode === option.value ? "border border-indigo-400/20 bg-indigo-400/[0.10] text-indigo-100 shadow-sm" : "border border-transparent text-zinc-500 hover:text-zinc-300"
                  }`}>
                  {option.label}
                </button>
              ))}
            </div>
          </div>
        </header>

        <div className="mx-auto flex w-full max-w-[930px] flex-1 flex-col px-4 pb-8 pt-8 sm:px-7 sm:pt-10">
          <div className="mb-7">
            <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-indigo-400/15 bg-indigo-400/[0.06] px-2.5 py-1 text-[10px] font-medium text-indigo-200/90">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-300 shadow-[0_0_8px_rgba(165,180,252,0.6)]" /> GROUNDED RESEARCH
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-100 sm:text-[28px]">Ask your documents.</h1>
            <p className="mt-2 max-w-xl text-xs leading-5 text-zinc-500 sm:text-sm">Get precise, verifiable answers from your knowledge base, with source citations you can inspect.</p>
          </div>

          <form onSubmit={(event) => void runQuery(event)} className="sticky top-[82px] z-10 mb-6 rounded-2xl border border-zinc-700/80 bg-[#111114]/95 p-2 shadow-[0_16px_50px_rgba(0,0,0,0.3)] backdrop-blur-xl transition focus-within:border-indigo-400/40">
            <div className="flex items-end gap-2">
              <Search className="mb-3 ml-2.5 h-4 w-4 shrink-0 text-zinc-500" />
              <textarea value={question} onChange={(event) => setQuestion(event.target.value)} rows={1}
                onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void runQuery(); } }}
                placeholder="Ask a question about your documents..."
                className="max-h-32 min-h-10 flex-1 resize-y bg-transparent py-2.5 text-sm text-zinc-100 outline-none placeholder:text-zinc-600" />
              <button type="submit" disabled={querying || readyCount === 0 || question.trim().length < 2} aria-label="Send question" className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-300 text-zinc-950 transition hover:bg-indigo-200 disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-600">
                {querying ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
              </button>
            </div>
            <div className="flex items-center justify-between border-t border-zinc-800/70 px-2 pt-2">
              <span className="text-[10px] text-zinc-600">Enter to ask <span className="px-1">·</span> Shift + Enter for a new line</span>
              {querying && <span className="inline-flex items-center gap-1.5 text-[10px] font-medium text-indigo-200"><Loader2 className="h-3 w-3 animate-spin" /> Generating</span>}
            </div>
          </form>

          {queryError && <div role="alert" className="mb-5 flex items-start gap-2.5 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] px-3.5 py-3 text-xs leading-5 text-rose-200"><AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /><span>{queryError}</span><button type="button" aria-label="Dismiss error" onClick={() => setQueryError(null)} className="ml-auto text-rose-200/60 hover:text-rose-100"><X className="h-4 w-4" /></button></div>}

          {turns.length === 0 ? (
            <div className="mt-2">
              {readyCount > 0 ? <>
                <div className="mb-3 flex items-center gap-2 text-[10px] font-medium uppercase tracking-[0.13em] text-zinc-600"><Sparkles className="h-3.5 w-3.5" /> Get started with a prompt</div>
                <div className="grid gap-2.5 sm:grid-cols-2">
                  {STARTER_PROMPTS.map(({ icon: Icon, label, question: prompt }) => (
                    <button key={label} type="button" disabled={querying} onClick={() => void runQuery(undefined, prompt)} className="group flex min-h-[92px] items-start gap-3 rounded-xl border border-zinc-800/90 bg-zinc-900/30 p-4 text-left transition duration-200 hover:-translate-y-0.5 hover:border-zinc-700 hover:bg-zinc-900/70 disabled:opacity-50">
                      <span className="mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-400 transition group-hover:border-indigo-400/20 group-hover:text-indigo-300"><Icon className="h-4 w-4" /></span>
                      <span>
                        <span className="block text-xs font-medium text-zinc-200">{label}</span>
                        <span className="mt-1.5 block text-[11px] leading-[1.65] text-zinc-500">{prompt}</span>
                      </span>
                      <ChevronRight className="ml-auto mt-1 h-3.5 w-3.5 shrink-0 text-zinc-700 transition group-hover:translate-x-0.5 group-hover:text-zinc-400" />
                    </button>
                  ))}
                </div>
              </> : (
                <div className="mt-8 rounded-2xl border border-zinc-800/80 bg-zinc-900/20 px-5 py-9 text-center">
                  <div className="mx-auto grid h-11 w-11 place-items-center rounded-xl border border-zinc-800 bg-zinc-900 text-zinc-500"><CloudUpload className="h-5 w-5" /></div>
                  <h3 className="mt-4 text-sm font-medium text-zinc-200">Start with your first document</h3>
                  <p className="mx-auto mt-2 max-w-sm text-xs leading-5 text-zinc-500">Upload a PDF, DOCX, or TXT file from the library to build a searchable, cited knowledge base.</p>
                  <button type="button" onClick={() => { setSidebarOpen(true); window.setTimeout(() => fileInputRef.current?.click(), 250); }} className="mt-4 inline-flex items-center gap-2 rounded-lg border border-zinc-700 bg-zinc-800/70 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700"><Upload className="h-3.5 w-3.5" /> Upload a document</button>
                </div>
              )}
            </div>
          ) : (
            <>
            <div className="mb-3 flex items-center justify-between px-1">
              <p className="text-[10px] font-medium uppercase tracking-[0.13em] text-zinc-600">Conversation <span className="ml-1 text-zinc-500">{turns.length}</span></p>
              <button type="button" onClick={clearConversation} className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-[10px] text-zinc-600 transition hover:bg-zinc-800/70 hover:text-zinc-300">
                <X className="h-3 w-3" /> Clear
              </button>
            </div>
            <div className="space-y-5">
              {turns.map((turn) => {
                const verdict = turn.faithfulness?.verdict;
                const badgeStyle = verdict === "grounded" ? "border-emerald-400/20 bg-emerald-400/[0.07] text-emerald-300"
                  : verdict === "partial" ? "border-amber-400/20 bg-amber-400/[0.07] text-amber-200"
                  : "border-rose-400/20 bg-rose-400/[0.07] text-rose-300";
                return (
                  <article
                    key={turn.id}
                    ref={turn.id === turns[0]?.id ? latestTurnRef : null}
                    className="scroll-mt-24 overflow-hidden rounded-2xl border border-zinc-800/90 bg-[#0d0d10]"
                  >
                    <div className="border-b border-zinc-800/70 px-4 py-4 sm:px-5">
                      <div className="flex items-start gap-3">
                        <span className="mt-0.5 grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-zinc-800/80 text-zinc-400"><MessageSquareText className="h-3.5 w-3.5" /></span>
                        <h3 className="min-w-0 flex-1 pt-1 text-sm font-medium leading-6 text-zinc-200">{turn.question}</h3>
                      </div>
                    </div>
                    <section className="px-4 py-4 sm:px-5">
                      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.13em] text-zinc-500">Answer</span>
                          {turn.streaming && <span className="inline-flex items-center gap-1.5 text-[10px] text-indigo-200"><span className="h-1.5 w-1.5 animate-pulse rounded-full bg-indigo-300" /> Streaming</span>}
                          {turn.faithfulness && verdict !== "unverified" && (
                            <span className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-1 text-[10px] font-medium capitalize ${badgeStyle}`}>
                              <ShieldCheck className="h-3 w-3" /> {verdict}
                              {turn.faithfulness.grounded_score !== null && ` · ${Math.round(turn.faithfulness.grounded_score * 100)}%`}
                            </span>
                          )}
                        </div>
                        <span className="text-[10px] text-zinc-600">{turn.mode.replace("_", " ")}{turn.retrieval_latency_ms !== null && ` · ${formatLatency(turn.retrieval_latency_ms)}`}</span>
                      </div>

                      {turn.streaming && !turn.answer ? (
                        <div className="space-y-2.5 py-1" aria-label="Answer loading">
                          <div className="h-3 w-[92%] animate-pulse rounded bg-zinc-800/70" />
                          <div className="h-3 w-[76%] animate-pulse rounded bg-zinc-800/70" />
                          <div className="h-3 w-[55%] animate-pulse rounded bg-zinc-800/70" />
                          {turn.warmingUp && <p className="pt-1 text-[11px] text-zinc-500">Warming up model on first request… your answer will appear shortly.</p>}
                        </div>
                      ) : (
                        <div className="break-words text-[13px] leading-7 text-zinc-300">
                          {turn.answer ? renderAnswer(turn.id, turn.answer) : <p className="text-zinc-500">No answer generated.</p>}
                          {turn.streaming && <span className="ml-1 inline-block h-4 w-1 animate-pulse rounded-full bg-indigo-300 align-middle" />}
                        </div>
                      )}
                      {turn.faithfulness && turn.faithfulness.unsupported_claims.length > 0 && (
                        <div className="mt-4 rounded-lg border border-amber-400/15 bg-amber-400/[0.05] p-3 text-[11px] leading-5 text-amber-200/80">
                          <span className="font-medium text-amber-200">Claims to verify: </span>{turn.faithfulness.unsupported_claims.join("; ")}
                        </div>
                      )}
                    </section>

                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/70 px-4 py-2.5 sm:px-5">
                      <div className="flex items-center gap-1">
                        <button type="button" onClick={() => void copyAnswer(turn)} disabled={!turn.answer} className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 text-[10px] text-zinc-500 transition hover:bg-zinc-800/70 hover:text-zinc-200 disabled:opacity-40">
                          {copiedTurnId === turn.id ? <Check className="h-3.5 w-3.5 text-emerald-300" /> : <Copy className="h-3.5 w-3.5" />}
                          {copiedTurnId === turn.id ? "Copied" : "Copy answer"}
                        </button>
                        {turn.citations.length > 0 && (
                          <button type="button" onClick={() => setSourcesOpen((prev) => ({ ...prev, [turn.id]: !prev[turn.id] }))} aria-expanded={Boolean(sourcesOpen[turn.id])} aria-controls={`sources-${turn.id}`} className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 text-[10px] text-zinc-500 transition hover:bg-zinc-800/70 hover:text-zinc-200">
                            {sourcesOpen[turn.id] ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                            Sources <span className="text-zinc-600">{turn.citations.length}</span>
                          </button>
                        )}
                      </div>
                    </div>

                    {turn.citations.length > 0 && (
                      <section id={`sources-${turn.id}`} hidden={!sourcesOpen[turn.id]} className="border-t border-zinc-800/70 bg-zinc-900/20 p-4 sm:px-5">
                        <div className="mb-3 flex items-center justify-between">
                          <div>
                            <h4 className="text-[11px] font-semibold text-zinc-300">Verifiable sources</h4>
                            <p className="mt-1 text-[10px] text-zinc-600">Retrieved passages used to ground this answer</p>
                          </div>
                          <span className="rounded-full border border-zinc-800 px-2 py-1 text-[9px] text-zinc-500">{turn.citations.length} chunks</span>
                        </div>
                        <div className="space-y-2">
                          {turn.citations.map((citation) => {
                            const key = `${turn.id}:${citation.citation_number}`;
                            const isUsed = turn.used_citation_numbers.includes(citation.citation_number);
                            const isActive = activeCitation === key;
                            return (
                              <div key={citation.chunk_id} ref={(element) => { citationRefs.current[key] = element; }} className={`rounded-xl border p-3 transition duration-300 ${isActive ? "border-indigo-400/40 bg-indigo-400/[0.06] ring-1 ring-indigo-400/15" : "border-zinc-800/80 bg-[#0b0b0e] hover:border-zinc-700"}`}>
                                <div className="mb-2 flex flex-wrap items-center gap-2">
                                  <span className="grid h-5 min-w-5 place-items-center rounded-md border border-indigo-400/20 bg-indigo-400/[0.08] px-1 text-[9px] font-semibold text-indigo-200">[{citation.citation_number}]</span>
                                  <span className="min-w-0 flex-1 truncate text-[11px] font-medium text-zinc-300" title={citation.filename}>{citation.filename}</span>
                                  {isUsed && <span className="rounded-full border border-emerald-400/15 bg-emerald-400/[0.06] px-1.5 py-0.5 text-[9px] text-emerald-300">Cited</span>}
                                  <span className="text-[9px] tabular-nums text-zinc-600">score {citation.score.toFixed(3)}</span>
                                </div>
                                {(citation.page_number || citation.section_title) && (
                                  <p className="mb-2 pl-7 text-[10px] text-zinc-500">
                                    {citation.page_number ? `Page ${citation.page_number}` : ""}{citation.page_number && citation.section_title ? " · " : ""}{citation.section_title || ""}
                                  </p>
                                )}
                                <p className="whitespace-pre-wrap pl-7 text-[11px] leading-[1.7] text-zinc-400">{citation.snippet}</p>
                              </div>
                            );
                          })}
                        </div>
                      </section>
                    )}
                  </article>
                );
              })}
            </div>
            </>
          )}
          <footer className="mt-auto pt-10 text-center text-[10px] text-zinc-700">
            Answers are generated from your indexed documents. Verify important details against the cited sources.
          </footer>
        </div>
      </main>
    </div>
  );
}
