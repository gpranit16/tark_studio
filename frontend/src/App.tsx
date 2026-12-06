import { useState, useEffect, useRef, useCallback } from 'react';
import {
  MessageSquare,
  Plus,
  Zap,
  Paperclip,
  Send,
  Square,
  Sparkles,
  ExternalLink,
  Trash2,
  Copy,
  Check,
  Edit2,
  X,
  RotateCcw,
  Search,
  Archive,
  ArchiveRestore,
  Pencil,
  Loader2,
  AlertCircle,
  FileText,
  UploadCloud,
  CheckSquare,
  BookOpen,
  Shield,
  Globe,
  Menu,
  ChevronDown,
  GitBranch,
  KeyRound,
} from 'lucide-react';
import { MarkdownRenderer } from './components/MarkdownRenderer';
import { CitationDrawer } from './components/CitationDrawer';

export interface BackendHealth {
  status: string;
  app_env: string;
  database: {
    connected: boolean;
    version: string | null;
    has_vector_extension: boolean;
    vector_version: string | null;
    error: string | null;
  };
  groq_configured?: boolean;
  providers?: {
    groq_configured: boolean;
    gemini_configured: boolean;
    ollama_base_url: string;
  };
}

export interface CitationItem {
  document_id: string;
  document_name: string;
  viewer_page: number;
  book_page?: string | null;
  citation_label: string;
  heading?: string | null;
  excerpt?: string | null;
  url?: string;
  domain?: string;
  title?: string;
  published_date?: string | null;
  source_type?: 'web' | 'pdf' | 'github' | string;
}

export type WebSearchMode = 'auto' | 'on' | 'off';

export interface AgentStatus {
  phase:
    | 'checking_intent'
    | 'searching_web'
    | 'routing_github_mcp'
    | 'calling_github_mcp'
    | 'synthesizing'
    | 'direct_llm'
    | 'search_empty'
    | string;
  queries?: string[];
  repo?: string;
  tools?: string[];
  step?: number;
  reason?: string;
}

export interface ToolApprovalRequest {
  type: string;
  tool: string;
  repo: string;
  arguments: {
    owner?: string;
    repo?: string;
    title?: string;
    body?: string;
    [key: string]: any;
  };
  thread_id?: string;
  conversation_id?: string;
}

export interface GitHubIntegrationStatus {
  connected: boolean;
  enabled?: boolean;
  login?: string | null;
  name?: string | null;
  avatar_url?: string | null;
  scopes?: string[];
  session_token?: string | null;
}

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  embedding_model: string;
  status: string;
  error_message?: string | null;
  created_at: string;
}

export interface MemoryStatus {
  active: boolean;
  summary_status: 'Available' | 'Updated' | 'Not required';
  recent_tokens: number;
  summary_turns: number;
  recall_used: 'Used' | 'Not used';
  prompt_tokens: number;
}

export interface RateLimitStatus {
  status: 'waiting' | 'rate_limited' | 'ready';
  reason: string;
  wait_sec?: number;
  retry_after_sec?: number;
  remaining_tokens?: number;
  limit_tokens?: number;
}

export interface BackendTimings {
  retrieval_ms: number;
  rerank_ms: number;
  tok_ms: number;
  inf_ms: number;
  memory_ms?: number;
  queue_wait_ms?: number;
  prompt_tokens?: number;
  provider_ttft_ms?: number;
  llm_generation_ms: number;
  llm_total_ms?: number;
  backend_total_ms: number;
  intent_ms?: number;
  web_search_ms?: number;
  web_search_used?: boolean;
  github_mcp_ms?: number;
  github_mcp_used?: boolean;
  cached?: boolean;
  cache_tier?: string;
  rate_limit?: Record<string, any>;
}

export interface RagStatus {
  retrieval: string;
  reranker: 'OFF' | 'ONNX' | string;
  candidates_count: number;
  reranked_count: number;
  retrieval_latency_ms?: number;
  rerank_latency_ms: number;
  tok_ms?: number;
  inf_ms?: number;
  web_search?: boolean;
  cached?: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  latencyMs?: number;
  ttftMs?: number;
  backendTimings?: BackendTimings;
  memoryStatus?: MemoryStatus;
  rateLimitStatus?: RateLimitStatus;
  agentStatus?: AgentStatus;
  citations?: CitationItem[];
  ragStatus?: RagStatus;
  pendingApproval?: ToolApprovalRequest | null;
}

export interface ModelOption {
  id: string;
  name: string;
  provider: string;
}

export interface ConversationItem {
  id: string;
  title: string;
  model_id: string;
  provider: string;
  is_archived?: boolean;
  created_at: string;
  updated_at: string;
  message_count: number;
  last_message_preview?: string | null;
}

const isPagesDev = typeof window !== 'undefined' && window.location.hostname.includes('pages.dev');

export const CLOUD_API_BASE_URL = isPagesDev
  ? 'https://tark-studio.onrender.com'
  : (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
export const LOCAL_API_BASE_URL = 'http://127.0.0.1:8000';

const DEFAULT_CLOUD_MODELS: ModelOption[] = [
  { id: 'openai/gpt-oss-20b', name: 'GPT-OSS 20B (Groq Fast)', provider: 'groq' },
  { id: 'openai/gpt-oss-120b', name: 'GPT-OSS 120B (Groq)', provider: 'groq' },
  { id: 'qwen/qwen3.8-27b', name: 'Qwen 3.8 27B (Groq)', provider: 'groq' },
  { id: 'llama-3.3-70b-versatile', name: 'Llama 3.3 70B (Groq)', provider: 'groq' },
];

const DEFAULT_LOCAL_MODELS: ModelOption[] = [
  { id: 'llama3.2', name: 'Llama 3.2 (Local RTX 3050)', provider: 'ollama' },
  { id: 'qwen2.5', name: 'Qwen 2.5 (Local RTX 3050)', provider: 'ollama' },
];

export function resolveSystemStatus(health: BackendHealth | null, loading: boolean) {
  const isGroqReady = health?.providers?.groq_configured ?? health?.groq_configured;
  return {
    apiStatus: loading ? 'Checking...' : health ? 'Online' : 'Disconnected',
    dbStatus: health?.database?.connected ? 'Connected' : 'Docker / Local',
    vectorStatus: health?.database?.has_vector_extension ? 'Active' : 'Ready (768d)',
    groqStatus: isGroqReady ? 'Ready' : 'Missing Key',
  };
}

export function resolveEffectiveWebSearchMode(
  engineMode: 'cloud' | 'local',
  selectedDocCount: number,
  webSearchMode: WebSearchMode
): WebSearchMode {
  if (engineMode === 'local' || selectedDocCount > 0) {
    return 'off';
  }
  return webSearchMode;
}

export function formatAgentStatusLabel(
  agentStatus?: AgentStatus,
  rateLimitStatus?: RateLimitStatus
): string {
  if (rateLimitStatus && rateLimitStatus.status !== 'ready') {
    return 'Awaiting Groq token bucket capacity...';
  }
  const phase = agentStatus?.phase;
  if (phase === 'checking_intent') return 'Analyzing query intent...';
  if (phase === 'searching_web') {
    return `Searching the web${agentStatus?.queries?.[0] ? `: "${agentStatus.queries[0]}"` : '...'}`;
  }
  if (phase === 'routing_github_mcp') {
    return `Routing to GitHub MCP${agentStatus?.repo ? `: ${agentStatus.repo}` : '...'}`;
  }
  if (phase === 'calling_github_mcp') {
    return `Running GitHub tools${agentStatus?.tools?.length ? `: ${agentStatus.tools.join(', ')}` : '...'}`;
  }
  if (phase === 'synthesizing') return 'Synthesizing grounded answer...';
  return 'Orchestrating via LangGraph...';
}

const STARTER_PROMPTS = [
  'Explain async generators in Python with a clean code example',
  'What are the key differences between HNSW and IVFFlat in pgvector?',
  'Draft a high-throughput streaming architecture with Server-Sent Events',
  'Write a Python script using AsyncGroq to stream chat completions',
];

export default function App() {
  // Dual-Engine Mode: 'cloud' (Groq LPU) vs 'local' (RTX 3050 GPU)
  const [engineMode, setEngineMode] = useState<'cloud' | 'local'>(() => {
    const saved = localStorage.getItem('tark_engine_mode');
    if (saved === 'cloud' || saved === 'local') return saved;
    if (typeof window !== 'undefined' && window.location.hostname.includes('pages.dev')) {
      return 'cloud';
    }
    return 'local';
  });

  const API_BASE_URL = engineMode === 'local' ? LOCAL_API_BASE_URL : CLOUD_API_BASE_URL;

  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [loading, setLoading] = useState(true);
  const [models, setModels] = useState<ModelOption[]>(engineMode === 'local' ? DEFAULT_LOCAL_MODELS : DEFAULT_CLOUD_MODELS);
  const [selectedModel, setSelectedModel] = useState<string>(engineMode === 'local' ? 'llama3.2' : 'openai/gpt-oss-20b');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [sessionTitle, setSessionTitle] = useState<string>('New Session');
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);

  // Persistent conversation states
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(() => {
    return localStorage.getItem('tark_active_conversation_id');
  });
  const [editingConvId, setEditingConvId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');

  // Search, Archive, Loading & Error states
  const [searchQuery, setSearchQuery] = useState('');
  const [viewTab, setViewTab] = useState<'active' | 'archived'>('active');
  const [isLoadingConversations, setIsLoadingConversations] = useState(false);
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Message inline edit states
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [editingMessageContent, setEditingMessageContent] = useState('');

  // RAG Document Intelligence states
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [isDocDrawerOpen, setIsDocDrawerOpen] = useState(false);
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [isUploadingDoc, setIsUploadingDoc] = useState(false);
  const [selectedReranker, setSelectedReranker] = useState<'onnx' | 'baseline'>('onnx');
  const [webSearchMode, setWebSearchMode] = useState<WebSearchMode>(() => {
    const saved = localStorage.getItem('tark_web_search_mode');
    if (saved === 'auto' || saved === 'on' || saved === 'off') return saved;
    return 'auto';
  });
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Per-user GitHub MCP PAT session state (only opaque session token held client-side)
  const [githubSessionToken, setGithubSessionToken] = useState<string>(() => {
    return localStorage.getItem('tark_gh_session_token') || '';
  });
  const [githubStatus, setGithubStatus] = useState<GitHubIntegrationStatus>({
    connected: false,
    enabled: true,
  });
  const [isGitHubModalOpen, setIsGitHubModalOpen] = useState(false);
  const [githubPatInput, setGithubPatInput] = useState('');
  const [githubConnectError, setGithubConnectError] = useState<string | null>(null);
  const [isConnectingGitHub, setIsConnectingGitHub] = useState(false);
  const [approvalTitleDraft, setApprovalTitleDraft] = useState('');
  const [approvalBodyDraft, setApprovalBodyDraft] = useState('');

  const buildGitHubHeaders = useCallback(
    (extra: Record<string, string> = {}): Record<string, string> => {
      const headers: Record<string, string> = { ...extra };
      if (githubSessionToken) {
        headers['X-GitHub-Session'] = githubSessionToken;
      }
      return headers;
    },
    [githubSessionToken]
  );

  const fetchGitHubStatus = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/integrations/github/status`, {
        headers: buildGitHubHeaders(),
        credentials: 'include',
      });
      if (res.ok) {
        const data: GitHubIntegrationStatus = await res.json();
        setGithubStatus(data);
        if (!data.connected && githubSessionToken) {
          localStorage.removeItem('tark_gh_session_token');
          setGithubSessionToken('');
        }
      }
    } catch {
      // Ignore transient offline status
    }
  }, [API_BASE_URL, buildGitHubHeaders, githubSessionToken]);

  const handleConnectGitHub = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const cleaned = githubPatInput.trim();
    if (!cleaned || isConnectingGitHub) return;
    setIsConnectingGitHub(true);
    setGithubConnectError(null);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/integrations/github/connect`, {
        method: 'POST',
        headers: buildGitHubHeaders({ 'Content-Type': 'application/json' }),
        credentials: 'include',
        body: JSON.stringify({ pat: cleaned }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setGithubConnectError(data.detail || 'Failed to verify Personal Access Token.');
        return;
      }
      if (data.session_token) {
        localStorage.setItem('tark_gh_session_token', data.session_token);
        setGithubSessionToken(data.session_token);
      }
      setGithubStatus({
        connected: true,
        enabled: true,
        login: data.login,
        name: data.name,
        avatar_url: data.avatar_url,
        scopes: data.scopes || [],
      });
      setGithubPatInput('');
      setIsGitHubModalOpen(false);
    } catch (err: any) {
      setGithubConnectError(err?.message || 'Network error while connecting GitHub.');
    } finally {
      setIsConnectingGitHub(false);
    }
  };

  const handleDisconnectGitHub = async () => {
    try {
      await fetch(`${API_BASE_URL}/api/v1/integrations/github`, {
        method: 'DELETE',
        headers: buildGitHubHeaders(),
        credentials: 'include',
      });
    } catch {
      // Clear local session state even if offline
    } finally {
      localStorage.removeItem('tark_gh_session_token');
      setGithubSessionToken('');
      setGithubStatus({ connected: false, enabled: true });
    }
  };

  const cycleWebSearchMode = () => {
    if (engineMode === 'local' || selectedDocIds.length > 0) return;
    const next: WebSearchMode =
      webSearchMode === 'auto' ? 'on' : webSearchMode === 'on' ? 'off' : 'auto';
    setWebSearchMode(next);
    localStorage.setItem('tark_web_search_mode', next);
  };

  // Citation Evidence Drawer states
  const [previewDrawerOpen, setPreviewDrawerOpen] = useState(false);
  const [previewCitations, setPreviewCitations] = useState<CitationItem[]>([]);
  const [previewInitialIndex, setPreviewInitialIndex] = useState(0);

  const handleOpenCitationPreview = useCallback(
    (targetLabel: string, messageCitations?: CitationItem[]) => {
      let citationsToUse =
        messageCitations && messageCitations.length > 0 ? [...messageCitations] : [];

      if (citationsToUse.length === 0) {
        // Look in other messages in the thread if available
        for (const m of messages) {
          if (m.citations && m.citations.length > 0) {
            citationsToUse = [...m.citations];
            break;
          }
        }
      }

      if (citationsToUse.length === 0) {
        // Fallback placeholder if citations metadata wasn't attached
        const pageMatch = targetLabel.match(/(\d+)/);
        const viewerPage = pageMatch ? parseInt(pageMatch[1], 10) : 1;
        citationsToUse = [
          {
            document_id: 'doc',
            document_name: documents[0]?.filename || 'Uploaded Document',
            viewer_page: viewerPage,
            book_page: pageMatch ? pageMatch[1] : null,
            citation_label: targetLabel,
            heading: 'Document Grounding Reference',
            excerpt: `Grounded reference for [${targetLabel}].\n\nThis citation is referencing the indexed knowledge base. Select a document or ask a specific question to view live verified passages.`,
          },
        ];
      }

      // Find matching citation by label or page number
      const normalizedTarget = targetLabel.toLowerCase().replace(/[^a-z0-9]/g, '');
      const pageMatch = targetLabel.match(/(\d+)/);
      const targetPage = pageMatch ? pageMatch[1] : null;

      let foundIdx = citationsToUse.findIndex((c) => {
        const normLabel = (c.citation_label || '').toLowerCase().replace(/[^a-z0-9]/g, '');
        if (normLabel && (normLabel.includes(normalizedTarget) || normalizedTarget.includes(normLabel))) {
          return true;
        }
        if (targetPage && (String(c.book_page) === targetPage || String(c.viewer_page) === targetPage)) {
          return true;
        }
        return false;
      });

      if (foundIdx === -1) {
        foundIdx = 0;
      }

      setPreviewCitations(citationsToUse);
      setPreviewInitialIndex(foundIdx);
      setPreviewDrawerOpen(true);
    },
    [messages, documents]
  );

  const sysStatus = resolveSystemStatus(health, loading);

  // Filter models based on active engine mode
  const availableModels = models.filter((m) => {
    if (engineMode === 'local') {
      return m.provider === 'ollama';
    }
    return m.provider !== 'ollama';
  });

  const displayModels = availableModels.length > 0
    ? availableModels
    : engineMode === 'local'
    ? DEFAULT_LOCAL_MODELS
    : DEFAULT_CLOUD_MODELS;

  const abortControllerRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Fetch ingested documents list
  const fetchDocuments = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents`);
      if (res.ok) {
        const data: DocumentItem[] = await res.json();
        setDocuments(data);
        setSelectedDocIds((prev) => {
          if (prev.length === 0 && data.length > 0) {
            return [data[0].id];
          }
          return prev;
        });
      }
    } catch (err) {
      console.error('Failed to load documents:', err);
    }
  }, [API_BASE_URL]);

  // Auto-poll documents when any document is still 'processing'
  useEffect(() => {
    const isAnyProcessing = documents.some((d) => d.status === 'processing');
    if (!isAnyProcessing) return;

    const interval = setInterval(() => {
      fetchDocuments();
    }, 1500);

    return () => clearInterval(interval);
  }, [documents, fetchDocuments]);

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsUploadingDoc(true);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/upload`, {
        method: 'POST',
        body: formData,
      });
      if (res.ok) {
        const uploadedDoc = await res.json();
        // Immediately register in documents list and attach to active chat grounding
        setDocuments((prev) => [uploadedDoc, ...prev.filter((d) => d.id !== uploadedDoc.id)]);
        setSelectedDocIds((prev) => [...prev.filter((id) => id !== uploadedDoc.id), uploadedDoc.id]);
        await fetchDocuments();
      } else {
        const err = await res.json();
        setGlobalError(`Upload failed: ${err.detail || res.statusText}`);
      }
    } catch (err: any) {
      setGlobalError(`Upload error: ${err.message}`);
    } finally {
      setIsUploadingDoc(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/${docId}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
        await fetchDocuments();
      }
    } catch (err) {
      console.error('Failed to delete document:', err);
    }
  };

  const toggleDocSelection = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  // Fetch conversations list from PostgreSQL with search & archive filter
  const fetchConversations = useCallback(
    async (query = searchQuery, tab = viewTab) => {
      setIsLoadingConversations(true);
      try {
        const isArchived = tab === 'archived';
        const url = new URL(`${API_BASE_URL}/api/v1/conversations`, window.location.origin);
        url.searchParams.set('is_archived', String(isArchived));
        if (query.trim()) {
          url.searchParams.set('q', query.trim());
        }
        const res = await fetch(url.toString());
        if (res.ok) {
          const data: ConversationItem[] = await res.json();
          setConversations(data);
          return data;
        }
      } catch (err) {
        console.error('Failed to load conversations:', err);
      } finally {
        setIsLoadingConversations(false);
      }
      return [];
    },
    [searchQuery, viewTab, API_BASE_URL]
  );

  // Load a specific conversation and all its messages
  const loadConversation = useCallback(async (id: string) => {
    setIsMobileSidebarOpen(false);
    // Abort any ongoing stream before switching threads
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
      setIsGenerating(false);
    }

    setIsLoadingMessages(true);
    setGlobalError(null);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${id}`);
      if (res.ok) {
        const data = await res.json();
        setActiveConversationId(data.id);
        localStorage.setItem('tark_active_conversation_id', data.id);
        setSessionTitle(data.title);
        if (data.model_id) {
          setSelectedModel(data.model_id);
        }
        setMessages(
          data.messages.map((m: any) => ({
            id: m.id,
            role: m.role,
            content: m.content,
            latencyMs: m.latency_ms,
            citations: m.citations || [],
          }))
        );
        return;
      }
    } catch (err) {
      console.error('Failed to load conversation messages:', err);
      setGlobalError('Failed to load conversation messages.');
    } finally {
      setIsLoadingMessages(false);
    }
    // Fallback if not found
    localStorage.removeItem('tark_active_conversation_id');
    setActiveConversationId(null);
    setMessages([]);
    setSessionTitle('New Session');
  }, [API_BASE_URL]);

  // Poll backend health & models list, restore saved conversation on engine switch or startup
  useEffect(() => {
    setLoading(true);
    fetch(`${API_BASE_URL}/api/v1/health`)
      .then((res) => res.json())
      .then((data: BackendHealth) => {
        setHealth(data);
        setLoading(false);
      })
      .catch(() => {
        setHealth(null);
        setLoading(false);
      });

    fetch(`${API_BASE_URL}/api/v1/models`)
      .then((res) => res.json())
      .then((data) => {
        if (data.models && data.models.length > 0) {
          setModels(data.models);
        }
      })
      .catch(() => {});

    fetchDocuments();
    fetchGitHubStatus();

    // Restore active conversation after page refresh or switch
    fetchConversations().then((list) => {
      const savedId = localStorage.getItem('tark_active_conversation_id');
      if (savedId && list && list.some((c) => c.id === savedId)) {
        loadConversation(savedId);
      } else {
        handleNewChat();
      }
    });
  }, [engineMode, API_BASE_URL, fetchConversations, loadConversation, fetchDocuments, fetchGitHubStatus]);

  // Trigger search & tab filter with debounce
  useEffect(() => {
    const timer = setTimeout(() => {
      fetchConversations(searchQuery, viewTab);
    }, 200);
    return () => clearTimeout(timer);
  }, [searchQuery, viewTab, fetchConversations]);

  // Auto-scroll: use instant scroll during active generation to prevent animation stutter
  useEffect(() => {
    if (isGenerating) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'auto' });
    } else {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isGenerating]);

  const handleTextareaInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 140)}px`;
    }
  };

  const handleStop = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
      setIsGenerating(false);
    }
  };

  const handleCopyResponse = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMessageId(id);
      setTimeout(() => setCopiedMessageId(null), 2000);
    } catch {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
      setCopiedMessageId(id);
      setTimeout(() => setCopiedMessageId(null), 2000);
    }
  };

  const handleNewChat = () => {
    setIsMobileSidebarOpen(false);
    if (isGenerating) {
      handleStop();
    }
    setActiveConversationId(null);
    localStorage.removeItem('tark_active_conversation_id');
    setMessages([]);
    setSessionTitle('New Session');
  };

  const handleSwitchEngine = (mode: 'cloud' | 'local') => {
    if (mode === engineMode) return;
    handleNewChat();
    setSelectedDocIds([]);
    setEngineMode(mode);
    localStorage.setItem('tark_engine_mode', mode);
    setGlobalError(null);
    if (mode === 'local') {
      setSelectedModel('llama3.2');
    } else {
      setSelectedModel('openai/gpt-oss-20b');
    }
  };

  const handleStartRename = (e: React.MouseEvent, conv: ConversationItem) => {
    e.stopPropagation();
    setEditingConvId(conv.id);
    setEditingTitle(conv.title);
  };

  const handleSaveRename = async (id: string) => {
    const trimmed = editingTitle.trim();
    if (!trimmed) {
      setEditingConvId(null);
      return;
    }

    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: trimmed }),
      });
      if (res.ok) {
        if (activeConversationId === id) {
          setSessionTitle(trimmed);
        }
        fetchConversations();
      }
    } catch (err) {
      console.error('Failed to rename conversation:', err);
    } finally {
      setEditingConvId(null);
    }
  };

  const handleDeleteConversation = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${id}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        if (activeConversationId === id) {
          handleNewChat();
        }
        fetchConversations();
      }
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    }
  };

  const handleArchiveConversation = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${id}/archive`, {
        method: 'POST',
      });
      if (res.ok) {
        if (activeConversationId === id) {
          handleNewChat();
        }
        fetchConversations();
      }
    } catch (err) {
      console.error('Failed to archive conversation:', err);
    }
  };

  const handleUnarchiveConversation = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${id}/unarchive`, {
        method: 'POST',
      });
      if (res.ok) {
        fetchConversations();
      }
    } catch (err) {
      console.error('Failed to unarchive conversation:', err);
    }
  };

  const handleGenerateTitle = async (convId = activeConversationId) => {
    if (!convId) return;
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${convId}/generate-title`, {
        method: 'POST',
      });
      if (res.ok) {
        const data = await res.json();
        setSessionTitle(data.title);
        fetchConversations();
      }
    } catch (err) {
      console.error('Failed to generate title:', err);
    }
  };

  const consumeSSEStream = async (
    response: Response,
    assistantMsgId: string,
    startTime: number,
    initialText: string = ''
  ) => {
    if (!response.ok || !response.body) {
      throw new Error(`Streaming failed with status: ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let accumulatedText = initialText;
    let buffer = '';
    let updateTimeout: any = null;
    let hasPendingUpdate = false;

    const flushUpdate = () => {
      if (hasPendingUpdate) {
        hasPendingUpdate = false;
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, content: accumulatedText } : m
          )
        );
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          clearTimeout(updateTimeout);
          flushUpdate();
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split('\n\n');
        buffer = blocks.pop() || '';

        for (const block of blocks) {
          const lines = block.trim().split('\n');
          let eventType = '';
          let dataStr = '';

          for (const line of lines) {
            if (line.startsWith('event: ')) {
              eventType = line.slice(7).trim();
            } else if (line.startsWith('data: ')) {
              dataStr = line.slice(6).trim();
            }
          }

          if (eventType === 'meta' && dataStr) {
            try {
              const meta = JSON.parse(dataStr);
              if (meta.conversation_id && meta.conversation_id !== activeConversationId) {
                setActiveConversationId(meta.conversation_id);
                localStorage.setItem('tark_active_conversation_id', meta.conversation_id);
              }
            } catch {}
          } else if (eventType === 'token' && dataStr) {
            try {
              const parsed = JSON.parse(dataStr);
              if (parsed.delta) {
                const isFirstToken = accumulatedText === '';
                if (isFirstToken) {
                  const measuredTtft = Math.round(performance.now() - startTime);
                  setMessages((prev) =>
                    prev.map((m) =>
                      m.id === assistantMsgId ? { ...m, ttftMs: measuredTtft } : m
                    )
                  );
                }
                accumulatedText += parsed.delta;
                hasPendingUpdate = true;
                if (isFirstToken) {
                  flushUpdate();
                } else if (!updateTimeout) {
                  updateTimeout = setTimeout(() => {
                    flushUpdate();
                    updateTimeout = null;
                  }, 20);
                }
              }
            } catch {}
          } else if (eventType === 'memory_status' && dataStr) {
            try {
              const parsed = JSON.parse(dataStr);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, memoryStatus: parsed } : m
                )
              );
            } catch {}
          } else if (eventType === 'agent_status' && dataStr) {
            try {
              const parsed: AgentStatus = JSON.parse(dataStr);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, agentStatus: parsed } : m
                )
              );
            } catch {}
          } else if (eventType === 'rate_limit' && dataStr) {
            try {
              const parsed: RateLimitStatus = JSON.parse(dataStr);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, rateLimitStatus: parsed } : m
                )
              );
            } catch {}
          } else if (eventType === 'sources' && dataStr) {
            try {
              const parsed = JSON.parse(dataStr);
              if (parsed.citations && Array.isArray(parsed.citations)) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          citations: parsed.citations,
                          ragStatus: parsed.rag_status,
                        }
                      : m
                  )
                );
              }
            } catch {}
          } else if (eventType === 'tool_approval_required' && dataStr) {
            try {
              const parsed: ToolApprovalRequest = JSON.parse(dataStr);
              if (parsed.conversation_id && parsed.conversation_id !== activeConversationId) {
                setActiveConversationId(parsed.conversation_id);
                localStorage.setItem('tark_active_conversation_id', parsed.conversation_id);
              }
              setApprovalTitleDraft(String(parsed.arguments?.title || ''));
              setApprovalBodyDraft(String(parsed.arguments?.body || ''));
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, pendingApproval: parsed } : m
                )
              );
            } catch {}
          } else if (eventType === 'done') {
            clearTimeout(updateTimeout);
            flushUpdate();
            const totalWallClock = Math.round(performance.now() - startTime);
            let parsedBackendTimings: BackendTimings | undefined;
            let parsedMemoryStatus: MemoryStatus | undefined;
            try {
              const donePayload = JSON.parse(dataStr);
              if (donePayload.timings) {
                parsedBackendTimings = donePayload.timings;
              }
              if (donePayload.memory_status) {
                parsedMemoryStatus = donePayload.memory_status;
              }
            } catch {}
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      latencyMs: totalWallClock,
                      backendTimings: parsedBackendTimings,
                      memoryStatus: parsedMemoryStatus || m.memoryStatus,
                    }
                  : m
              )
            );
            fetchConversations();
          } else if (eventType === 'error' && dataStr) {
            clearTimeout(updateTimeout);
            flushUpdate();
            try {
              const err = JSON.parse(dataStr);
              const errMsg = err.error || 'Failed to complete generation';
              accumulatedText = accumulatedText
                ? `${accumulatedText}\n\n*[Error: ${errMsg}]*`
                : `*[Error: ${errMsg}]*`;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: accumulatedText } : m
                )
              );
            } catch {
              accumulatedText = accumulatedText || '*[Error: An unexpected error occurred]*';
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: accumulatedText } : m
                )
              );
            }
          }
        }
      }
    } catch (err: any) {
      clearTimeout(updateTimeout);
      if (err.name === 'AbortError' || err.name === 'DOMException' || String(err.message).toLowerCase().includes('abort')) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? {
                  ...m,
                  content: accumulatedText
                    ? `${accumulatedText}\n\n*[Generation stopped]*`
                    : '*[Generation stopped]*',
                }
              : m
          )
        );
      } else {
        throw err;
      }
    }
  };

  const handleToolApprovalResume = async (
    assistantMsgId: string,
    approval: ToolApprovalRequest,
    approved: boolean
  ) => {
    if (isGenerating) return;
    const convId = approval.conversation_id || activeConversationId;
    if (!convId) return;

    setMessages((prev) =>
      prev.map((m) => (m.id === assistantMsgId ? { ...m, pendingApproval: null } : m))
    );
    setIsGenerating(true);
    setGlobalError(null);
    abortControllerRef.current = new AbortController();

    try {
      const startTime = performance.now();
      const response = await fetch(`${API_BASE_URL}/api/v1/chat/resume`, {
        method: 'POST',
        headers: buildGitHubHeaders({ 'Content-Type': 'application/json' }),
        credentials: 'include',
        body: JSON.stringify({
          conversation_id: convId,
          approved,
          arguments: approved
            ? {
                ...approval.arguments,
                title: approvalTitleDraft.trim() || approval.arguments?.title || '',
                body: approvalBodyDraft,
              }
            : undefined,
          model: selectedModel,
          temperature: 0.7,
        }),
        signal: abortControllerRef.current.signal,
      });
      await consumeSSEStream(response, assistantMsgId, startTime);
    } catch (err: any) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? { ...m, content: `*[Error resuming GitHub action: ${err.message}]*` }
            : m
        )
      );
      setGlobalError(`GitHub action resume error: ${err.message}`);
    } finally {
      setIsGenerating(false);
      abortControllerRef.current = null;
      fetchConversations();
    }
  };

  const executeStream = async (history: ChatMessage[], saveUserMessage: boolean = true) => {
    if (isGenerating || history.length === 0) return;

    const assistantMsgId = `assistant-${Date.now()}`;

    const newAssistantMsg: ChatMessage = {
      id: assistantMsgId,
      role: 'assistant',
      content: '',
    };

    setMessages([...history, newAssistantMsg]);
    setIsGenerating(true);
    setGlobalError(null);

    abortControllerRef.current = new AbortController();

    try {
      const startTime = performance.now();
      const response = await fetch(`${API_BASE_URL}/api/v1/chat/stream`, {
        method: 'POST',
        headers: buildGitHubHeaders({ 'Content-Type': 'application/json' }),
        credentials: 'include',
        body: JSON.stringify({
          conversation_id: activeConversationId || undefined,
          messages: history.map((m) => ({
            role: m.role,
            content: m.content,
          })),
          model: selectedModel,
          temperature: 0.7,
          save_user_message: saveUserMessage,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
          reranker_type: selectedDocIds.length > 0 ? selectedReranker : undefined,
          web_search_mode: resolveEffectiveWebSearchMode(engineMode, selectedDocIds.length, webSearchMode),
        }),
        signal: abortControllerRef.current.signal,
      });

      await consumeSSEStream(response, assistantMsgId, startTime);
    } catch (err: any) {
      const errorText = engineMode === 'local'
        ? `*[Local Sovereign Engine is offline. To use your RTX 3050 GPU, start backend in terminal: \`cd backend && python run.py\`]*`
        : `*[Error connecting to TARK inference engine: ${err.message}]*`;
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? { ...m, content: errorText }
            : m
        )
      );
      setGlobalError(
        engineMode === 'local'
          ? 'Local engine offline — start backend: cd backend && python run.py'
          : `Inference connection error: ${err.message}`
      );
    } finally {
      setIsGenerating(false);
      abortControllerRef.current = null;
      fetchConversations();
    }
  };

  const handleSend = (customPrompt?: string) => {
    const promptText = (customPrompt ?? input).trim();
    if (!promptText || isGenerating) return;

    // Update optimistic session title on first turn
    if (messages.length === 0) {
      const generatedTitle =
        promptText.length > 28 ? promptText.slice(0, 25) + '...' : promptText;
      setSessionTitle(generatedTitle);
    }

    const userMsgId = `user-${Date.now()}`;
    const newUserMsg: ChatMessage = {
      id: userMsgId,
      role: 'user',
      content: promptText,
    };

    const nextHistory = [...messages, newUserMsg];
    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }

    executeStream(nextHistory, true);
  };

  const handleRegenerate = async (assistantMsgIdx: number) => {
    if (isGenerating) return;
    const assistantMsg = messages[assistantMsgIdx];
    if (!assistantMsg) return;

    const historyBefore = messages.slice(0, assistantMsgIdx);
    if (historyBefore.length === 0) return;

    // Truncate from this assistant message onwards in PostgreSQL
    if (activeConversationId) {
      try {
        await fetch(`${API_BASE_URL}/api/v1/conversations/${activeConversationId}/truncate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ from_message_id: assistantMsg.id }),
        });
      } catch (err) {
        console.error('Failed to truncate on regenerate:', err);
      }
    }

    executeStream(historyBefore, false);
  };

  const handleRetry = async (assistantMsgIdx: number) => {
    if (isGenerating) return;
    const historyBefore = messages.slice(0, assistantMsgIdx);
    if (historyBefore.length === 0) return;

    if (activeConversationId) {
      const assistantMsg = messages[assistantMsgIdx];
      try {
        await fetch(`${API_BASE_URL}/api/v1/conversations/${activeConversationId}/truncate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ from_message_id: assistantMsg.id }),
        });
      } catch {}
    }

    executeStream(historyBefore, false);
  };

  const handleSaveEditedMessage = async (msgId: string, newContent: string) => {
    const trimmed = newContent.trim();
    if (!trimmed || isGenerating) return;

    const msgIdx = messages.findIndex((m) => m.id === msgId);
    if (msgIdx === -1) return;

    if (activeConversationId) {
      try {
        await fetch(`${API_BASE_URL}/api/v1/conversations/${activeConversationId}/messages/${msgId}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: trimmed }),
        });
        await fetch(`${API_BASE_URL}/api/v1/conversations/${activeConversationId}/truncate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ after_message_id: msgId }),
        });
      } catch (err) {
        console.error('Failed to save edited message & truncate:', err);
      }
    }

    const updatedHistory = [
      ...messages.slice(0, msgIdx),
      { ...messages[msgIdx], content: trimmed },
    ];
    setEditingMessageId(null);
    executeStream(updatedHistory, false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="grid grid-cols-1 grid-rows-[minmax(0,1fr)] md:grid-cols-[260px_minmax(0,1fr)] lg:grid-cols-[288px_minmax(0,1fr)] h-[100dvh] w-full bg-[#10130F] text-[#F1EEE6] font-sans overflow-hidden p-0 sm:p-2.5 md:p-3.5 md:gap-3.5 relative">
      {/* Mobile Sidebar Backdrop */}
      {isMobileSidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/70 backdrop-blur-xs md:hidden"
          onClick={() => setIsMobileSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* =========================================================================
          LEFT SIDEBAR (EMBER SAGE NEO-BRUTALISM — RESPONSIVE DRAWER ON MOBILE)
      ========================================================================= */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[84vw] max-w-[300px] md:static md:relative md:w-full md:max-w-none h-full min-h-0 overflow-hidden flex-shrink-0 bg-[#141813] border-r md:border border-[#2C3529] rounded-none md:rounded-xl flex flex-col justify-between p-4 shadow-2xl md:shadow-xl select-none transition-transform duration-200 ease-out ${
          isMobileSidebarOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'
        }`}
      >
        <div className="space-y-4 flex flex-col min-h-0 flex-1">
          {/* Logo & Brand Header */}
          <div className="flex items-center justify-between gap-2 pt-1 px-1 flex-shrink-0">
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-8 h-8 flex items-center justify-center flex-shrink-0">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M4 3L11 12L4 21H8.5L13.5 14.5L18.5 21H23L16 12L23 3H18.5L13.5 9.5L8.5 3H4Z"
                    fill="#E59A64"
                  />
                </svg>
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <h1 className="font-sans font-bold text-lg tracking-wider text-[#F1EEE6] truncate">
                    TARK <span className="font-light text-[#E59A64]">Studio</span>
                  </h1>
                </div>
                <p className="font-mono text-[10px] text-[#A5B49A] tracking-tight truncate">
                  v0.1.0 • EMBER SAGE
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setIsMobileSidebarOpen(false)}
              className="md:hidden w-8 h-8 rounded-lg bg-[#20271F] border border-[#394336] text-[#A5B49A] hover:text-[#F1EEE6] flex items-center justify-center cursor-pointer flex-shrink-0"
              aria-label="Close sidebar"
            >
              <X size={16} />
            </button>
          </div>

          {/* + New Chat CTA */}
          <button
            onClick={handleNewChat}
            className="w-full py-2.5 px-4 bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] font-semibold text-sm rounded-lg flex items-center justify-center gap-2 border border-[#F0AB78]/40 shadow-[2px_2px_0px_0px_#A5B49A] active:translate-x-[1px] active:translate-y-[1px] transition-all cursor-pointer flex-shrink-0"
          >
            <Plus size={18} strokeWidth={2.5} />
            <span className="tracking-wide">New Chat</span>
          </button>

          {/* SECTION: WORKSPACE NAVIGATION */}
          <div className="space-y-1.5 pt-1 flex-shrink-0">
            <div className="text-[10px] font-mono font-medium tracking-[0.14em] uppercase text-[#8C9684] px-1.5">
              Workspace
            </div>

            <nav className="space-y-1 text-xs">
              <div className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg bg-[#20271F] border border-[#3E4B3A] border-l-2 border-l-[#E59A64] text-[#F1EEE6] font-medium">
                <MessageSquare size={15} className="text-ember-copper flex-shrink-0" />
                <span className="flex-1 truncate">AI Chat Workspace</span>
                <span className="inline-flex items-center gap-1 text-[10px] font-mono text-emerald-400 flex-shrink-0">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                  Active
                </span>
              </div>

              {/* RAG Documents Drawer Button */}
              <button
                onClick={() => {
                  setIsMobileSidebarOpen(false);
                  setIsDocDrawerOpen(true);
                }}
                className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg bg-[#141813] border border-[#2C3529] hover:border-[#A5B49A]/70 text-[#B7BDAE] hover:text-[#F1EEE6] font-medium transition-colors cursor-pointer text-left"
              >
                <BookOpen size={15} className="text-[#A5B49A]" />
                <span className="flex-1">Documents (RAG)</span>
                <span className="text-[10px] font-mono text-[#E59A64] bg-[#1C221B] px-1.5 py-0.5 rounded border border-[#2C3529]">
                  {documents.length} Doc{documents.length !== 1 ? 's' : ''}
                </span>
              </button>
            </nav>
          </div>

          {/* SECTION: RECENT CHATS (POSTGRESQL PERSISTENT THREADS) */}
          <div className="flex-1 flex flex-col min-h-0 pt-1 space-y-2">
            <div className="flex items-center justify-between text-[10px] font-mono font-medium tracking-[0.14em] uppercase text-[#8C9684] px-1.5 flex-shrink-0">
              <span>Recent Chats</span>
              <span className="text-[#A5B49A] tabular-nums">{conversations.length}</span>
            </div>

            {/* View Tabs: Active vs Archived */}
            <div className="grid grid-cols-2 gap-1 bg-[#10130F] p-1 rounded-lg border border-[#394336] text-xs font-mono select-none flex-shrink-0">
              <button
                onClick={() => setViewTab('active')}
                className={`py-1 rounded text-center transition-colors cursor-pointer ${
                  viewTab === 'active'
                    ? 'bg-[#20271F] text-ember-copper font-semibold border border-ember-copper/50'
                    : 'text-[#929B89] hover:text-[#F1EEE6]'
                }`}
              >
                Active
              </button>
              <button
                onClick={() => setViewTab('archived')}
                className={`py-1 rounded text-center transition-colors cursor-pointer ${
                  viewTab === 'archived'
                    ? 'bg-[#20271F] text-ember-copper font-semibold border border-ember-copper/50'
                    : 'text-[#929B89] hover:text-[#F1EEE6]'
                }`}
              >
                Archived
              </button>
            </div>

            {/* PostgreSQL Search Input */}
            <div className="relative flex-shrink-0">
              <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-[#929B89] pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search chats & messages..."
                className="w-full bg-[#10130F] border border-[#394336] text-xs text-[#F1EEE6] placeholder:text-[#929B89] pl-7 pr-7 py-1.5 rounded-lg focus:outline-none focus:border-ember-copper font-sans select-text"
              />
              {searchQuery && (
                <button
                  onClick={() => setSearchQuery('')}
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-[#929B89] hover:text-[#F1EEE6] cursor-pointer"
                  title="Clear search"
                >
                  <X size={13} />
                </button>
              )}
            </div>

            {/* Conversation List */}
            <div className="flex-1 overflow-y-auto space-y-1.5 pr-1 min-h-0 select-text">
              {isLoadingConversations ? (
                <div className="space-y-2 p-1">
                  <div className="h-9 rounded-md bg-[#20271F]/70 animate-pulse border border-[#394336]/40" />
                  <div className="h-9 rounded-md bg-[#20271F]/50 animate-pulse border border-[#394336]/30" />
                  <div className="h-9 rounded-md bg-[#20271F]/30 animate-pulse border border-[#394336]/20" />
                </div>
              ) : conversations.length === 0 ? (
                <div className="py-6 px-3 text-center text-[#8C9684] text-[11px] font-mono space-y-1">
                  {searchQuery ? (
                    <>
                      <p>No chats matching "{searchQuery}"</p>
                      <button
                        onClick={() => setSearchQuery('')}
                        className="text-ember-copper hover:underline cursor-pointer"
                      >
                        Clear search
                      </button>
                    </>
                  ) : viewTab === 'archived' ? (
                    <p>No archived conversations.</p>
                  ) : (
                    <p>
                      No saved chats yet.
                      <br />
                      Start a conversation!
                    </p>
                  )}
                </div>
              ) : (
                conversations.map((conv) => {
                  const isActive = conv.id === activeConversationId;
                  const isEditing = editingConvId === conv.id;

                  if (isEditing) {
                    return (
                      <div
                        key={conv.id}
                        className="bg-[#20271F] border border-ember-copper rounded-md p-1.5 flex items-center gap-1.5"
                      >
                        <input
                          type="text"
                          value={editingTitle}
                          onChange={(e) => setEditingTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') handleSaveRename(conv.id);
                            if (e.key === 'Escape') setEditingConvId(null);
                          }}
                          autoFocus
                          className="flex-1 bg-[#10130F] border border-[#394336] text-[#F1EEE6] font-mono text-xs px-2 py-1 rounded focus:outline-none"
                        />
                        <button
                          onClick={() => handleSaveRename(conv.id)}
                          className="p-1 text-[#A5B49A] hover:text-[#F1EEE6] hover:bg-[#394336] rounded cursor-pointer"
                          title="Save"
                        >
                          <Check size={13} />
                        </button>
                        <button
                          onClick={() => setEditingConvId(null)}
                          className="p-1 text-[#929B89] hover:text-red-400 hover:bg-[#394336] rounded cursor-pointer"
                          title="Cancel"
                        >
                          <X size={13} />
                        </button>
                      </div>
                    );
                  }

                  return (
                    <div
                      key={conv.id}
                      onClick={() => loadConversation(conv.id)}
                      className={`group w-full text-left rounded-md px-2.5 py-2 text-xs flex items-center justify-between transition-all cursor-pointer border ${
                        isActive
                          ? 'bg-[#20271F] border-l-2 border-l-ember-copper border-t-[#394336] border-r-[#394336] border-b-[#394336] text-[#F1EEE6] shadow-sm font-medium'
                          : 'bg-[#10130F]/80 border-[#394336]/60 text-[#B7BDAE] hover:border-[#A5B49A]/60 hover:text-[#F1EEE6]'
                      }`}
                    >
                      <div className="flex items-center gap-2 truncate flex-1 min-w-0 pr-1">
                        <MessageSquare
                          size={13}
                          className={`flex-shrink-0 ${
                            isActive ? 'text-ember-copper' : 'text-[#A5B49A]'
                          }`}
                        />
                        <span className="truncate" title={conv.title}>
                          {conv.title}
                        </span>
                      </div>

                      <div className="flex items-center gap-1 flex-shrink-0">
                        {/* Message count badge */}
                        <span className="font-mono text-[10px] text-[#929B89] hidden md:inline md:group-hover:hidden">
                          {conv.message_count}m
                        </span>

                        {/* Quick actions: always accessible on touch devices, hover-revealed on desktop */}
                        <button
                          onClick={(e) => handleStartRename(e, conv)}
                          className="flex md:hidden md:group-hover:flex p-1 text-[#929B89] hover:text-[#E59A64] hover:bg-[#20271F] rounded cursor-pointer"
                          title="Rename"
                        >
                          <Edit2 size={12} />
                        </button>

                        {/* Archive or Unarchive */}
                        {viewTab === 'active' ? (
                          <button
                            onClick={(e) => handleArchiveConversation(e, conv.id)}
                            className="flex md:hidden md:group-hover:flex p-1 text-[#929B89] hover:text-[#A5B49A] hover:bg-[#20271F] rounded cursor-pointer"
                            title="Archive conversation"
                          >
                            <Archive size={12} />
                          </button>
                        ) : (
                          <button
                            onClick={(e) => handleUnarchiveConversation(e, conv.id)}
                            className="flex md:hidden md:group-hover:flex p-1 text-[#929B89] hover:text-[#A5B49A] hover:bg-[#20271F] rounded cursor-pointer"
                            title="Unarchive conversation"
                          >
                            <ArchiveRestore size={12} />
                          </button>
                        )}

                        {/* Delete */}
                        <button
                          onClick={(e) => handleDeleteConversation(e, conv.id)}
                          className="flex md:hidden md:group-hover:flex p-1 text-[#929B89] hover:text-red-400 hover:bg-[#20271F] rounded cursor-pointer"
                          title="Delete"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>

        {/* SECTION: INFERENCE ENGINE & DATABASE PERSISTENCE STATUS */}
        <div className="pt-3 border-t border-[#262E24] space-y-2 flex-shrink-0">
          <div className="text-[10px] font-mono font-medium tracking-[0.14em] uppercase text-[#8C9684] px-1">
            System & Engine
          </div>

          <div className="bg-[#10130F]/95 border border-[#2F392C] rounded-lg px-3 py-2.5 font-mono text-[11px] space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 text-[#F1EEE6] font-medium">
                <span
                  className={`inline-block w-2 h-2 rounded-full ${
                    health?.database.connected ? 'bg-emerald-400' : 'bg-red-400'
                  }`}
                />
                <span>PostgreSQL</span>
              </span>
              <span
                className={`text-[10px] font-semibold ${
                  health?.database.connected ? 'text-emerald-400' : 'text-red-400'
                }`}
              >
                {health?.database.connected ? 'Active' : 'Offline'}
              </span>
            </div>

            <div className="border-t border-[#262E24] pt-2 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-[#F1EEE6] font-medium">
                  <span
                    className={`inline-block w-2 h-2 rounded-full ${
                      engineMode === 'local'
                        ? health?.database?.connected ? 'bg-emerald-400' : 'bg-amber-400'
                        : sysStatus.groqStatus === 'Ready' ? 'bg-emerald-400' : 'bg-[#E59A64]'
                    }`}
                  />
                  <span>{engineMode === 'local' ? 'Local GPU' : 'Groq Cloud'}</span>
                </span>
                <span
                  className={`text-[10px] font-semibold ${
                    engineMode === 'local'
                      ? health?.database?.connected ? 'text-emerald-400' : 'text-amber-400'
                      : sysStatus.groqStatus === 'Ready' ? 'text-emerald-400' : 'text-[#E59A64]'
                  }`}
                >
                  {engineMode === 'local'
                    ? health?.database?.connected ? '0B Egress' : 'Offline'
                    : sysStatus.groqStatus}
                </span>
              </div>
              <div className="text-[10px] text-[#929B89] truncate pl-4">
                {engineMode === 'local'
                  ? 'Ollama · RTX 3050 CUDA'
                  : displayModels.find((m) => m.id === selectedModel)?.name || selectedModel}
              </div>
            </div>

            <div className="border-t border-[#262E24] pt-2 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-[#F1EEE6] font-medium min-w-0">
                  <span
                    className={`inline-block w-2 h-2 rounded-full flex-shrink-0 ${
                      engineMode === 'local'
                        ? 'bg-[#929B89]'
                        : githubStatus.connected
                        ? 'bg-emerald-400'
                        : 'bg-[#8C9684]'
                    }`}
                  />
                  <span className="truncate">
                    {githubStatus.connected && githubStatus.login ? `@${githubStatus.login}` : 'GitHub MCP'}
                  </span>
                </span>
                {engineMode === 'local' ? (
                  <span className="text-[10px] text-[#929B89]">Paused (0B)</span>
                ) : githubStatus.connected ? (
                  <button
                    type="button"
                    onClick={handleDisconnectGitHub}
                    className="text-[10px] font-semibold text-[#929B89] hover:text-red-400 transition-colors cursor-pointer"
                    title="Disconnect your GitHub PAT session"
                  >
                    Disconnect
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      setGithubConnectError(null);
                      setIsGitHubModalOpen(true);
                    }}
                    className="text-[10px] font-semibold px-1.5 py-0.5 rounded border border-[#E59A64]/60 text-[#E59A64] hover:bg-[#E59A64]/15 transition-colors cursor-pointer"
                  >
                    Connect PAT
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </aside>

      {/* =========================================================================
          MAIN CHAT WORKSPACE (CINEMATIC MOUNTAIN WALLPAPER + CLEAN RENDERING)
      ========================================================================= */}
      <section className="min-w-0 min-h-0 h-full flex flex-col justify-between overflow-hidden border-0 sm:border border-[#2C3529] rounded-none sm:rounded-xl relative bg-[#10130F] shadow-2xl">
        {/* Background Wallpaper: Mountains & Glowing Copper Sun (Full on empty hero, subtle during active reading) */}
        <div
          className={`absolute inset-0 bg-cover bg-center pointer-events-none transition-opacity duration-500 ${
            messages.length === 0 ? 'opacity-65' : 'opacity-25'
          }`}
          style={{ backgroundImage: `url('/background.jpg')` }}
        />

        {/* Subtle Ambient Vignette Overlay */}
        <div className="absolute inset-0 bg-gradient-to-t from-[#10130F]/65 via-transparent to-[#10130F]/50 pointer-events-none" />

        {/* =========================================================================
            TOP CONTROL BAR (CLEAN 3-PART HEADER — ZERO DUPLICATE BADGES)
        ========================================================================= */}
        <header className="px-3 sm:px-5 lg:px-6 py-2 sm:py-2.5 grid grid-cols-[minmax(0,1fr)_auto] lg:flex lg:items-center lg:justify-between gap-2.5 sm:gap-3 z-10 border-b border-[#2C3529]/80 bg-[#10130F]/55 backdrop-blur-md flex-shrink-0 select-none">
          {/* Cell 1: Mobile Menu + Dual-Engine Switcher */}
          <div className="flex items-center gap-2 min-w-0 lg:order-1 lg:flex-shrink-0">
            {/* Mobile Sidebar Drawer Toggle */}
            <button
              type="button"
              onClick={() => setIsMobileSidebarOpen(true)}
              className="md:hidden w-8 h-8 rounded-lg bg-[#141813]/95 border border-[#2C3529] text-[#F1EEE6] hover:border-ember-copper flex items-center justify-center flex-shrink-0 cursor-pointer"
              aria-label="Open sidebar"
            >
              <Menu size={16} />
            </button>

            {/* Dual-Engine Mode Toggle */}
            <div className="flex items-center bg-[#10130F]/95 border border-[#2F392C] p-1 rounded-lg gap-1 text-[11px] sm:text-xs font-mono flex-shrink-0">
              <button
                type="button"
                onClick={() => handleSwitchEngine('cloud')}
                className={`px-2.5 py-1 rounded-md transition-all flex items-center gap-1.5 cursor-pointer ${
                  engineMode === 'cloud'
                    ? 'bg-[#252B22] text-[#F1EEE6] shadow-[inset_0_1px_0_rgba(241,238,230,0.07),0_1px_2px_rgba(0,0,0,0.4)] font-semibold'
                    : 'text-[#8C9684] hover:text-[#D5DBD0]'
                }`}
                title="Cloud Mode: High-throughput Groq LPU inference (Zero Setup)"
              >
                {/* Cloud LPU: custom industrial pulse-wave icon */}
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 14 14"
                  fill="none"
                  aria-hidden="true"
                  className={`flex-shrink-0 transition-colors ${engineMode === 'cloud' ? 'text-[#E59A64]' : 'text-[#8C9684]'}`}
                >
                  {/* Cloud base */}
                  <path
                    d="M3.5 9.5A2.25 2.25 0 0 1 3.5 5a2.5 2.5 0 0 1 4.95-.6A2 2 0 1 1 10.5 8.5H3.5Z"
                    stroke="currentColor"
                    strokeWidth="1.1"
                    strokeLinejoin="round"
                    fill="none"
                  />
                  {/* Lightning bolt inside cloud */}
                  <path
                    d="M7.6 7.5 6.5 9.2h1.1L6.4 11"
                    stroke="currentColor"
                    strokeWidth="1.05"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span className="sm:hidden">Cloud</span>
                <span className="hidden sm:inline">Cloud LPU</span>
              </button>
              <button
                type="button"
                onClick={() => handleSwitchEngine('local')}
                className={`px-2.5 py-1 rounded-md transition-all flex items-center gap-1.5 cursor-pointer ${
                  engineMode === 'local'
                    ? 'bg-[#1A2A20] text-[#E6F4EC] shadow-[inset_0_1px_0_rgba(143,214,174,0.12),0_1px_2px_rgba(0,0,0,0.4)] font-semibold'
                    : 'text-[#8C9684] hover:text-[#D5DBD0]'
                }`}
                title="Air-Gapped Private Mode: RTX 3050 Laptop GPU (0 Bytes Cloud Egress)"
              >
                {/* Local RTX: custom industrial chip/grid icon */}
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 14 14"
                  fill="none"
                  aria-hidden="true"
                  className={`flex-shrink-0 transition-colors ${engineMode === 'local' ? 'text-emerald-400' : 'text-[#8C9684]'}`}
                >
                  {/* Chip outer square */}
                  <rect x="3.5" y="3.5" width="7" height="7" rx="1" stroke="currentColor" strokeWidth="1.1" fill="none" />
                  {/* Inner 2×2 grid dots */}
                  <rect x="5.2" y="5.2" width="1.5" height="1.5" rx="0.3" fill="currentColor" />
                  <rect x="7.3" y="5.2" width="1.5" height="1.5" rx="0.3" fill="currentColor" />
                  <rect x="5.2" y="7.3" width="1.5" height="1.5" rx="0.3" fill="currentColor" />
                  <rect x="7.3" y="7.3" width="1.5" height="1.5" rx="0.3" fill="currentColor" />
                  {/* Leads top */}
                  <line x1="5.5" y1="3.5" x2="5.5" y2="1.8" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  <line x1="8.5" y1="3.5" x2="8.5" y2="1.8" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  {/* Leads bottom */}
                  <line x1="5.5" y1="10.5" x2="5.5" y2="12.2" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  <line x1="8.5" y1="10.5" x2="8.5" y2="12.2" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  {/* Leads left */}
                  <line x1="3.5" y1="5.5" x2="1.8" y2="5.5" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  <line x1="3.5" y1="8.5" x2="1.8" y2="8.5" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  {/* Leads right */}
                  <line x1="10.5" y1="5.5" x2="12.2" y2="5.5" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                  <line x1="10.5" y1="8.5" x2="12.2" y2="8.5" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
                </svg>
                <span className="sm:hidden">Local</span>
                <span className="hidden sm:inline">Local RTX 3050</span>
              </button>
            </div>
          </div>

          {/* Cell 2: Single Clean Engine Status Pill */}
          <div className="flex items-center justify-end gap-2 flex-shrink-0 lg:order-3">
            <div
              title={
                engineMode === 'local' && health?.status !== 'healthy'
                  ? 'Start local engine: cd backend && python run.py'
                  : undefined
              }
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11px] font-mono font-medium transition-colors whitespace-nowrap ${
                engineMode === 'local'
                  ? health?.status === 'healthy'
                    ? 'bg-[#142219]/90 border-emerald-500/45 text-emerald-300'
                    : 'bg-[#1F1810]/90 border-[#E59A64]/50 text-[#E59A64]'
                  : health
                  ? 'bg-[#142219]/90 border-emerald-500/40 text-emerald-300'
                  : 'bg-red-950/35 border-red-500/45 text-red-300'
              }`}
            >
              {engineMode === 'local' ? (
                health?.status === 'healthy' ? (
                  <>
                    <Shield size={11} className="text-emerald-400 flex-shrink-0" />
                    <span className="hidden sm:inline">0B Egress</span>
                    <span className="sm:hidden">0B</span>
                  </>
                ) : (
                  <>
                    <span className="w-2 h-2 rounded-full bg-[#E59A64] inline-block flex-shrink-0" />
                    <span>Local Offline</span>
                  </>
                )
              ) : (
                <>
                  <span
                    className={`w-2 h-2 rounded-full inline-block flex-shrink-0 ${
                      health ? 'bg-emerald-400' : 'bg-red-400'
                    }`}
                  />
                  <span>{sysStatus.apiStatus}</span>
                </>
              )}
            </div>
          </div>

          {/* Cell 3: Model Selector + Clean Unboxed Session Title */}
          <div className="col-span-2 lg:col-span-1 lg:order-2 flex items-center gap-3 min-w-0 lg:flex-1">
            <div className="relative flex items-center min-w-0 w-full lg:w-auto group">
              <span
                className="pointer-events-none absolute left-2.5 flex items-center justify-center"
                aria-hidden="true"
              >
                <span
                  className={`w-1.5 h-1.5 rotate-45 ${
                    engineMode === 'local' ? 'bg-emerald-400' : 'bg-[#E59A64]'
                  }`}
                />
              </span>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="appearance-none w-full lg:w-auto lg:max-w-[290px] xl:max-w-[330px] truncate bg-[#141813]/95 border border-[#2F392C] group-hover:border-[#495744] text-[#F1EEE6] font-mono text-xs py-1.5 pl-6 pr-8 rounded-lg transition-colors cursor-pointer focus:outline-none focus:border-[#E59A64]/75 shadow-[inset_0_1px_0_rgba(241,238,230,0.04)]"
              >
                {displayModels.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#141813] text-[#F1EEE6]">
                    {m.name}
                  </option>
                ))}
              </select>
              <ChevronDown
                size={13}
                className="pointer-events-none absolute right-2.5 text-[#8C9684] group-hover:text-[#F1EEE6] transition-colors"
              />
            </div>

            {/* Subtle Unboxed Active Session Title */}
            <div className="hidden xl:flex items-center gap-1.5 text-xs text-[#8C9684] min-w-0">
              <span className="text-[#394336]">/</span>
              <span className="font-sans font-medium text-[#B7BDAE] truncate max-w-[220px]">{sessionTitle}</span>
              {activeConversationId && (
                <button
                  onClick={() => handleGenerateTitle()}
                  className="text-[#8C9684] hover:text-ember-copper transition-colors cursor-pointer flex-shrink-0 p-0.5"
                  title="Generate meaningful title via LangGraph"
                >
                  <Sparkles size={12} />
                </button>
              )}
            </div>
          </div>
        </header>

        {/* Global Error Alert Banner */}
        {globalError && (
          <div className="mx-3 sm:mx-6 mt-3 p-3 bg-red-950/80 border border-red-500/80 rounded-lg flex items-center justify-between gap-2 text-xs text-red-200 z-20 shadow-lg">
            <div className="flex items-center gap-2">
              <AlertCircle size={15} className="text-red-400 flex-shrink-0" />
              <span>{globalError}</span>
            </div>
            <button
              onClick={() => setGlobalError(null)}
              className="text-red-300 hover:text-white cursor-pointer p-1"
            >
              <X size={14} />
            </button>
          </div>
        )}

        {/* =========================================================================
            CHAT MESSAGE STREAM SCROLLABLE VIEWPORT
        ========================================================================= */}
        <div className="flex-1 overflow-y-auto px-3 sm:px-6 md:px-8 py-4 sm:py-6 z-10 space-y-5 sm:space-y-6">
          {isLoadingMessages ? (
            /* Loading Conversation Thread State */
            <div className="h-full flex items-center justify-center">
              <div className="flex items-center gap-2.5 px-4 py-2.5 rounded-lg bg-[#171C17]/90 border border-[#394336] font-mono text-xs text-[#A5B49A] shadow-md">
                <Loader2 size={16} className="animate-spin text-ember-copper" />
                <span>Restoring conversation thread from PostgreSQL...</span>
              </div>
            </div>
          ) : messages.length === 0 ? (
            /* Empty State Hero Banner */
            <div className="min-h-full flex flex-col items-center justify-center text-center max-w-xl mx-auto py-6 sm:py-12 px-1">
              <div className="w-12 h-12 sm:w-14 sm:h-14 rounded-xl bg-[#171C17]/95 border border-[#394336] flex items-center justify-center mb-4 sm:mb-5 shadow-[2px_2px_0px_0px_#A5B49A]">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M4 3L11 12L4 21H8.5L13.5 14.5L18.5 21H23L16 12L23 3H18.5L13.5 9.5L8.5 3H4Z"
                    fill="#E59A64"
                  />
                </svg>
              </div>
              <div className="px-4 py-2 rounded-xl bg-[#10130F]/45 backdrop-blur-[2px] mb-5 sm:mb-7">
                <h2 className="font-serif text-2xl sm:text-3xl md:text-4xl font-normal text-[#F1EEE6] tracking-wide mb-2">
                  Industrial Intelligence Workspace
                </h2>
                <p className="font-sans text-xs sm:text-sm text-[#D5DBD0] max-w-md mx-auto leading-relaxed">
                  {engineMode === 'local'
                    ? 'Private local GPU inference with hybrid PDF RAG and PostgreSQL memory.'
                    : 'Hybrid PDF RAG, agentic web search, and PostgreSQL-checkpointed memory.'}
                </p>
              </div>

              {/* Starter Prompt Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full text-left">
                {STARTER_PROMPTS.map((prompt, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSend(prompt)}
                    className="p-3 rounded-lg bg-[#171C17]/90 hover:bg-[#20271F] border border-[#394336] hover:border-[#A5B49A] text-xs text-[#B7BDAE] hover:text-[#F1EEE6] transition-all flex items-start gap-2 group cursor-pointer shadow-sm"
                  >
                    <span className="text-ember-copper font-mono text-[11px] mt-0.5 group-hover:translate-x-0.5 transition-transform">
                      ▸
                    </span>
                    <span className="line-clamp-2">{prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            /* Active Message List */
            <div className="max-w-4xl mx-auto space-y-6">
              {messages.map((msg, idx) => {
                const isUser = msg.role === 'user';
                const isAssistant = msg.role === 'assistant';

                return (
                  <div
                    key={msg.id}
                    className={`flex items-start gap-2 sm:gap-3.5 ${
                      isUser ? 'flex-row-reverse' : 'flex-row'
                    }`}
                  >
                    {/* Role Avatar */}
                    <div
                      className={`w-7 h-7 sm:w-9 sm:h-9 rounded-lg flex items-center justify-center flex-shrink-0 font-mono text-[11px] sm:text-xs font-bold border ${
                        isUser
                          ? 'bg-[#171C17] border-[#394336] text-[#A5B49A]'
                          : 'bg-[#171C17] border-[#E59A64]/60 text-[#E59A64] shadow-[2px_2px_0px_0px_#A5B49A]'
                      }`}
                    >
                      {isUser ? (
                        'U'
                      ) : (
                        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <path
                            d="M4 3L11 12L4 21H8.5L13.5 14.5L18.5 21H23L16 12L23 3H18.5L13.5 9.5L8.5 3H4Z"
                            fill="#E59A64"
                          />
                        </svg>
                      )}
                    </div>

                    {/* Message Bubble Container */}
                    <div
                      data-role={msg.role}
                      data-testid={`message-${msg.role}`}
                      className="flex-1 min-w-0 max-w-[89%] sm:max-w-[82%] md:max-w-[78%]"
                    >
                      <div
                        className={`p-3 sm:p-4 md:p-5 rounded-lg border text-sm leading-relaxed overflow-hidden ${
                          isUser
                            ? 'bg-[#141813]/95 border-[#2C3529] border-r-2 border-r-[#A5B49A] text-[#F1EEE6] shadow-md'
                            : 'bg-[#141813]/95 border-[#2C3529] border-l-2 border-l-[#E59A64] text-[#F1EEE6] shadow-[0_8px_24px_rgba(0,0,0,0.45)]'
                        }`}
                      >
                        {/* Message Content */}
                        {isAssistant ? (
                          msg.pendingApproval ? (
                            /* HITL GitHub Write Approval Card */
                            <div
                              data-testid="github-approval-card"
                              className="rounded-lg bg-[#10130F] border border-[#E59A64] p-3.5 sm:p-4 space-y-3 shadow-[3px_3px_0px_0px_#E59A64]"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-2">
                                  <GitBranch size={15} className="text-[#E59A64]" />
                                  <span className="font-mono text-xs font-semibold text-[#F1EEE6] uppercase tracking-wider">
                                    Approval Required • {msg.pendingApproval.tool}
                                  </span>
                                </div>
                                <span className="px-2 py-0.5 rounded bg-[#20271F] border border-[#394336] font-mono text-[10px] text-[#A5B49A]">
                                  {msg.pendingApproval.repo}
                                </span>
                              </div>

                              <div className="space-y-2">
                                <div>
                                  <label className="block font-mono text-[10px] text-[#929B89] uppercase mb-1">
                                    Issue Title
                                  </label>
                                  <input
                                    type="text"
                                    value={approvalTitleDraft}
                                    onChange={(e) => setApprovalTitleDraft(e.target.value)}
                                    className="w-full bg-[#171C17] border border-[#394336] focus:border-[#E59A64] rounded px-2.5 py-1.5 text-xs text-[#F1EEE6] font-sans focus:outline-none"
                                  />
                                </div>
                                <div>
                                  <label className="block font-mono text-[10px] text-[#929B89] uppercase mb-1">
                                    Issue Body
                                  </label>
                                  <textarea
                                    rows={3}
                                    value={approvalBodyDraft}
                                    onChange={(e) => setApprovalBodyDraft(e.target.value)}
                                    className="w-full bg-[#171C17] border border-[#394336] focus:border-[#E59A64] rounded px-2.5 py-1.5 text-xs text-[#F1EEE6] font-sans focus:outline-none resize-y"
                                  />
                                </div>
                              </div>

                              <div className="flex items-center justify-end gap-2 pt-1">
                                <button
                                  type="button"
                                  disabled={isGenerating}
                                  onClick={() => handleToolApprovalResume(msg.id, msg.pendingApproval!, false)}
                                  className="px-3 py-1.5 rounded text-xs font-mono bg-[#20271F] border border-[#394336] text-[#B7BDAE] hover:text-[#F1EEE6] hover:border-red-400/70 transition-colors cursor-pointer disabled:opacity-50"
                                >
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  disabled={isGenerating || !approvalTitleDraft.trim()}
                                  onClick={() => handleToolApprovalResume(msg.id, msg.pendingApproval!, true)}
                                  className="px-3.5 py-1.5 rounded text-xs font-mono font-semibold bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] transition-colors cursor-pointer disabled:opacity-50"
                                >
                                  Approve &amp; Create Issue
                                </button>
                              </div>
                            </div>
                          ) : msg.content ? (
                            <MarkdownRenderer
                              content={msg.content}
                              onCitationClick={(label) =>
                                handleOpenCitationPreview(label, msg.citations)
                              }
                            />
                          ) : (
                            /* Typing indicator pulse & rate-limit status */
                            <div className="flex flex-col gap-2">
                              {msg.rateLimitStatus && msg.rateLimitStatus.status !== 'ready' && (
                                <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-[#20271F] border border-[#E59A64]/40 text-xs font-mono text-[#E59A64] animate-pulse">
                                  <Zap size={13} className="text-[#E59A64]" />
                                  <span>
                                    {msg.rateLimitStatus.status === 'rate_limited'
                                      ? `Rate limit reached (TPM bucket refilling). Retrying in ${msg.rateLimitStatus.wait_sec || msg.rateLimitStatus.retry_after_sec}s...`
                                      : `TPM rate limit pacing: waiting ${msg.rateLimitStatus.wait_sec}s for token bucket refill...`}
                                  </span>
                                </div>
                              )}
                              <div className="flex items-center gap-1.5 py-1 text-[#A5B49A] font-mono text-xs">
                                <span className="w-1.5 h-1.5 rounded-full bg-ember-copper animate-bounce" />
                                <span
                                  className="w-1.5 h-1.5 rounded-full bg-ember-copper animate-bounce"
                                  style={{ animationDelay: '0.15s' }}
                                />
                                <span
                                  className="w-1.5 h-1.5 rounded-full bg-ember-copper animate-bounce"
                                  style={{ animationDelay: '0.3s' }}
                                />
                                <span className="ml-2 text-[#929B89]">
                                  {formatAgentStatusLabel(msg.agentStatus, msg.rateLimitStatus)}
                                </span>
                              </div>
                            </div>
                          )
                        ) : editingMessageId === msg.id ? (
                          /* Inline User Message Editor */
                          <div className="space-y-2 select-text">
                            <textarea
                              value={editingMessageContent}
                              onChange={(e) => setEditingMessageContent(e.target.value)}
                              className="w-full bg-[#10130F] border border-ember-copper text-[#F1EEE6] text-xs sm:text-sm p-2 rounded focus:outline-none resize-none font-sans"
                              rows={3}
                              autoFocus
                            />
                            <div className="flex items-center justify-end gap-2">
                              <button
                                onClick={() => setEditingMessageId(null)}
                                className="px-2.5 py-1 text-xs font-mono text-[#929B89] hover:text-[#F1EEE6] rounded bg-[#20271F] border border-[#394336] cursor-pointer"
                              >
                                Cancel
                              </button>
                              <button
                                onClick={() => handleSaveEditedMessage(msg.id, editingMessageContent)}
                                className="px-2.5 py-1 text-xs font-mono font-semibold bg-[#E59A64] text-[#10130F] hover:bg-[#F0AB78] rounded shadow-sm cursor-pointer"
                              >
                                Save & Regenerate
                              </button>
                            </div>
                          </div>
                        ) : (
                          <div>
                            <p className="whitespace-pre-wrap select-text">{msg.content}</p>
                            <div className="mt-2 pt-1 border-t border-[#394336]/40 flex items-center justify-end">
                              <button
                                onClick={() => {
                                  setEditingMessageId(msg.id);
                                  setEditingMessageContent(msg.content);
                                }}
                                className="flex items-center gap-1 text-[11px] font-mono text-[#929B89] hover:text-ember-copper transition-colors cursor-pointer"
                                title="Edit prompt & regenerate"
                              >
                                <Pencil size={11} />
                                <span>Edit</span>
                              </button>
                            </div>
                          </div>
                        )}

                        {/* Performance & Response Lifecycle Telemetry */}
                        {isAssistant && (msg.latencyMs || msg.ttftMs || msg.ragStatus || msg.backendTimings) && (
                          <div className="mt-3 pt-2.5 border-t border-[#394336]/60 flex flex-col gap-1.5">
                            {/* Tier 1: Frontend User Experience (Actual Client Wall-Clock Time) */}
                            <div className="flex items-center gap-2 flex-wrap">
                              <div className="inline-flex flex-wrap items-center gap-x-2 gap-y-1 max-w-full px-2.5 py-1 rounded bg-[#10130F] border border-[#394336] text-[10px] font-mono shadow-xs">
                                <span className="text-[#929B89] flex items-center gap-1">
                                  <Zap size={11} className="text-ember-copper" />
                                  <span>Client E2E:</span>
                                </span>
                                <span className="text-[#E59A64] font-semibold">
                                  Total: {msg.latencyMs ? `${(msg.latencyMs / 1000).toFixed(2)}s` : 'streaming...'}
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  TTFT: <span className="text-[#A5B49A] font-medium">{msg.ttftMs ? `${msg.ttftMs}ms` : 'waiting...'}</span>
                                </span>
                                {msg.latencyMs && msg.backendTimings && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span className="text-[#929B89]">
                                      Network/UI: <span className="text-[#F1EEE6] font-medium">
                                        {Math.max(0, msg.latencyMs - msg.backendTimings.backend_total_ms).toFixed(0)}ms
                                      </span>
                                    </span>
                                  </>
                                )}
                              </div>

                              {/* RAG Candidate Pill (if RAG is active) */}
                              {msg.ragStatus && (
                                <div className="inline-flex flex-wrap items-center gap-x-2 gap-y-1 max-w-full px-2.5 py-1 rounded bg-[#10130F] border border-[#394336] text-[10px] font-mono shadow-xs">
                                  <span className="text-[#929B89]">Retrieval: <span className="text-[#A5B49A] font-semibold">{msg.ragStatus.retrieval}</span></span>
                                  <span className="text-[#394336]">•</span>
                                  <span className="text-[#929B89]">Reranker: <span className={msg.ragStatus.reranker === 'OFF' ? 'text-[#929B89]' : 'text-ember-copper font-semibold'}>{msg.ragStatus.reranker}</span></span>
                                  <span className="text-[#394336]">•</span>
                                  <span className="text-[#929B89]">Candidates: <span className="text-[#F1EEE6] font-medium">{msg.ragStatus.candidates_count} → {msg.ragStatus.reranked_count}</span></span>
                                </div>
                              )}
                            </div>

                            {/* Tier 2: Backend Pipeline Processing Breakdown */}
                            {msg.backendTimings && (
                              <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded bg-[#171C17] border border-[#394336]/80 text-[10px] font-mono text-[#929B89] shadow-xs flex-wrap">
                                <span className="text-[#B7BDAE] font-medium">Backend: <span className="text-[#F1EEE6] font-semibold">{(msg.backendTimings.backend_total_ms / 1000).toFixed(2)}s</span></span>
                                <span className="text-[#394336]">[</span>
                                <span>Retrieve: <span className="text-[#A5B49A]">{msg.backendTimings.retrieval_ms}ms</span></span>
                                <span className="text-[#394336]">•</span>
                                <span>Rerank: <span className="text-[#E59A64]">{msg.backendTimings.rerank_ms}ms</span></span>
                                {msg.backendTimings.queue_wait_ms !== undefined && msg.backendTimings.queue_wait_ms > 0 && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>Queue: <span className="text-[#E59A64]">{msg.backendTimings.queue_wait_ms >= 1000 ? `${(msg.backendTimings.queue_wait_ms / 1000).toFixed(1)}s` : `${msg.backendTimings.queue_wait_ms}ms`}</span></span>
                                  </>
                                )}
                                {msg.backendTimings.memory_ms !== undefined && msg.backendTimings.memory_ms > 0 && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>Mem: <span className="text-[#A5B49A]">{msg.backendTimings.memory_ms}ms</span></span>
                                  </>
                                )}
                                {msg.backendTimings.web_search_ms !== undefined && msg.backendTimings.web_search_ms > 0 && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>Web: <span className="text-[#E59A64]">{msg.backendTimings.web_search_ms}ms</span></span>
                                  </>
                                )}
                                {msg.backendTimings.github_mcp_ms !== undefined && msg.backendTimings.github_mcp_ms > 0 && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>GitHub: <span className="text-[#E59A64]">{msg.backendTimings.github_mcp_ms}ms</span></span>
                                  </>
                                )}
                                {msg.backendTimings.cached && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span className="text-[#A5B49A] font-semibold">
                                      Cache: {msg.backendTimings.cache_tier === 'semantic' ? 'SEMANTIC HIT' : 'HIT'}
                                    </span>
                                  </>
                                )}
                                {msg.backendTimings.provider_ttft_ms !== undefined && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>LLM TTFT: <span className="text-[#A5B49A]">{msg.backendTimings.provider_ttft_ms}ms</span></span>
                                  </>
                                )}
                                <span className="text-[#394336]">•</span>
                                <span>LLM Gen: <span className="text-[#A5B49A]">{(msg.backendTimings.llm_generation_ms / 1000).toFixed(2)}s</span></span>
                                {msg.backendTimings.prompt_tokens !== undefined && (
                                  <>
                                    <span className="text-[#394336]">•</span>
                                    <span>Prompt: <span className="text-ember-copper font-medium">{msg.backendTimings.prompt_tokens}t</span></span>
                                  </>
                                )}
                                <span className="text-[#394336]">]</span>
                              </div>
                            )}

                            {/* Tier 3: Conversation Memory Status & Token Budgeting */}
                            {msg.memoryStatus && (
                              <div
                                data-testid="memory-status-badge"
                                className="inline-flex items-center gap-2 px-2.5 py-1 rounded bg-[#10130F] border border-[#394336] text-[10px] font-mono shadow-xs flex-wrap"
                              >
                                <span className="text-[#929B89] flex items-center gap-1">
                                  <span className={`w-1.5 h-1.5 rounded-full ${msg.memoryStatus.active ? 'bg-[#A5B49A]' : 'bg-[#929B89]'}`} />
                                  <span>Memory:</span>
                                  <span className={msg.memoryStatus.active ? 'text-[#A5B49A] font-semibold' : 'text-[#929B89]'}>
                                    {msg.memoryStatus.active ? 'Active' : 'Inactive'}
                                  </span>
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  Rolling summary:{' '}
                                  <span
                                    className={
                                      msg.memoryStatus.summary_status === 'Updated'
                                        ? 'text-[#E59A64] font-semibold'
                                        : msg.memoryStatus.summary_status === 'Available'
                                        ? 'text-[#A5B49A] font-medium'
                                        : 'text-[#929B89]'
                                    }
                                  >
                                    {msg.memoryStatus.summary_status}
                                  </span>
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  Recent context tokens:{' '}
                                  <span className="text-[#A5B49A] font-medium">{msg.memoryStatus.recent_tokens}</span>
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  Summary turns:{' '}
                                  <span className="text-[#F1EEE6] font-medium">{msg.memoryStatus.summary_turns}</span>
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  Historical recall:{' '}
                                  <span className={msg.memoryStatus.recall_used === 'Used' ? 'text-[#E59A64] font-semibold' : 'text-[#929B89]'}>
                                    {msg.memoryStatus.recall_used}
                                  </span>
                                </span>
                                <span className="text-[#394336]">•</span>
                                <span className="text-[#929B89]">
                                  Prompt tokens:{' '}
                                  <span className="text-ember-copper font-medium">{msg.memoryStatus.prompt_tokens}</span>
                                </span>
                              </div>
                            )}
                          </div>
                        )}

                        {/* Verified Grounded Sources Badges */}
                        {isAssistant && msg.citations && msg.citations.length > 0 && (
                          <div className={`pt-2.5 ${msg.ragStatus ? 'mt-1' : 'mt-3 border-t border-[#394336]/60'}`}>
                            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 mb-1.5">
                              <BookOpen size={13} className="text-ember-copper flex-shrink-0" />
                              <span className="font-mono text-[10px] text-[#A5B49A] font-semibold tracking-wider uppercase">
                                Verified Sources ({msg.citations.length})
                              </span>
                              <span className="hidden sm:inline text-[10px] font-mono text-[#929B89]">
                                • Click badge to inspect source passage
                              </span>
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {msg.citations.map((cite, cIdx) => {
                                const isGitHub = cite.source_type === 'github';
                                const isExternal = (cite.source_type === 'web' || isGitHub) && !!cite.url;
                                return (
                                  <div key={cIdx} className="inline-flex items-center">
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setPreviewCitations(msg.citations || []);
                                        setPreviewInitialIndex(cIdx);
                                        setPreviewDrawerOpen(true);
                                      }}
                                      className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-mono bg-[#10130F] border border-[#394336] text-[#E59A64] hover:border-ember-copper hover:bg-[#20271F] transition-all cursor-pointer shadow-xs active:scale-95 group ${
                                        isExternal ? 'rounded-l border-r-0' : 'rounded'
                                      }`}
                                      title={
                                        isGitHub
                                          ? `Inspect GitHub source: ${cite.heading || cite.citation_label}`
                                          : isExternal
                                          ? `Preview web snippet from ${cite.domain || cite.document_name}`
                                          : `Click to preview passage from ${cite.document_name}`
                                      }
                                    >
                                      {isGitHub ? (
                                        <GitBranch size={11} className="text-[#A5B49A] group-hover:text-ember-copper transition-colors" />
                                      ) : isExternal ? (
                                        <Globe size={11} className="text-[#A5B49A] group-hover:text-ember-copper transition-colors" />
                                      ) : (
                                        <FileText size={11} className="text-[#A5B49A] group-hover:text-ember-copper transition-colors" />
                                      )}
                                      <span className="max-w-[175px] sm:max-w-[220px] truncate">{cite.citation_label}</span>
                                      {!isExternal && (
                                        <span className="text-[10px] text-[#A5B49A] opacity-70 group-hover:opacity-100">↗</span>
                                      )}
                                    </button>
                                    {isExternal && cite.url && (
                                      <a
                                        href={cite.url}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="inline-flex items-center justify-center px-2 py-1 rounded-r text-[11px] font-mono bg-[#10130F] border border-[#394336] text-[#A5B49A] hover:text-[#E59A64] hover:border-ember-copper hover:bg-[#20271F] transition-all shadow-xs"
                                        title={`Open ${cite.url} in new tab`}
                                      >
                                        <ExternalLink size={11} />
                                      </a>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}

                        {/* Assistant Message Footer Metadata & Actions */}
                        {isAssistant && msg.content && (
                          <div className="mt-4 pt-2.5 border-t border-[#394336]/60 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#A5B49A]">
                            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                              {msg.latencyMs && (
                                <span className="flex items-center gap-1">
                                  <Zap size={11} className="text-ember-copper" />
                                  <span>{msg.latencyMs}ms</span>
                                </span>
                              )}
                              <span>•</span>
                              <span className="text-[#929B89]">Postgres Checkpointed</span>
                            </div>

                            <div className="flex items-center gap-2">
                              {/* Retry / Regenerate Buttons */}
                              {msg.content.includes('*[Error:') || msg.content.includes('*[Generation stopped]*') ? (
                                <button
                                  onClick={() => handleRetry(idx)}
                                  className="flex items-center gap-1 px-2 py-0.5 rounded bg-[#20271F] border border-ember-copper text-ember-copper hover:bg-ember-copper/20 transition-colors cursor-pointer shadow-sm"
                                  title="Retry generation"
                                >
                                  <RotateCcw size={11} />
                                  <span className="font-mono text-[10px] font-semibold">Retry</span>
                                </button>
                              ) : (
                                <button
                                  onClick={() => handleRegenerate(idx)}
                                  className="flex items-center gap-1 text-[#A5B49A] hover:text-[#E59A64] transition-colors cursor-pointer"
                                  title="Regenerate response"
                                >
                                  <RotateCcw size={11} />
                                  <span className="font-mono text-[10px]">Regenerate</span>
                                </button>
                              )}

                              {/* Copy Response Button */}
                              <button
                                onClick={() => handleCopyResponse(msg.id, msg.content)}
                                className="flex items-center gap-1 text-[#A5B49A] hover:text-[#E59A64] transition-colors cursor-pointer"
                                title="Copy response"
                              >
                                {copiedMessageId === msg.id ? (
                                  <>
                                    <Check size={12} className="text-emerald-400" />
                                    <span className="text-emerald-400 font-mono text-[10px]">
                                      Copied
                                    </span>
                                  </>
                                ) : (
                                  <>
                                    <Copy size={12} />
                                    <span className="font-mono text-[10px]">Copy</span>
                                  </>
                                )}
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        {/* =========================================================================
            BOTTOM FLOATING COMPOSER DOCK (ChatGPT-Style Inline Attachments)
        ========================================================================= */}
        <footer className="p-2.5 sm:p-4 md:p-6 z-20 flex-shrink-0 select-none">
          <div className="max-w-4xl mx-auto">
            {/* Dock Container with 3D Copper Block Shadow */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const file = e.dataTransfer.files?.[0];
                if (file) {
                  const fakeEvent = { target: { files: [file] } } as any;
                  handleUploadFile(fakeEvent);
                }
              }}
              className="rounded-xl border border-[#394336] focus-within:border-[#E59A64]/80 bg-[#141813]/95 backdrop-blur-md shadow-[2px_2px_0px_0px_#E59A64] flex flex-col transition-all overflow-hidden"
            >
              {/* ChatGPT-Style File Attachment Pills directly above input */}
              {(selectedDocIds.length > 0 || isUploadingDoc) && (
                <div className="flex flex-wrap items-center gap-2 px-3 pt-3 pb-1 border-b border-[#394336]/40">
                  {documents
                    .filter((d) => selectedDocIds.includes(d.id))
                    .map((doc) => (
                      <div
                        key={doc.id}
                        className="relative group flex items-center gap-2.5 px-3 py-1.5 rounded-lg bg-[#20271F] border border-[#394336] hover:border-ember-copper/70 transition-all text-xs font-mono shadow-sm"
                      >
                        <div className="w-6 h-6 rounded bg-[#10130F] border border-[#394336] flex items-center justify-center flex-shrink-0 text-ember-copper">
                          <FileText size={13} />
                        </div>
                        <div className="min-w-0 pr-4">
                          <div className="text-[#F1EEE6] font-medium text-xs truncate max-w-[180px] sm:max-w-[240px]">
                            {doc.filename}
                          </div>
                          <div className="flex items-center gap-1.5 text-[10px]">
                            {doc.status === 'processing' ? (
                              <span className="flex items-center gap-1 text-ember-copper font-medium">
                                <Loader2 size={10} className="animate-spin" />
                                Indexing...
                              </span>
                            ) : doc.status === 'completed' ? (
                              <span className="flex items-center gap-1 text-emerald-400">
                                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                                Ready ({doc.page_count}p)
                              </span>
                            ) : doc.status === 'partial' ? (
                              <span
                                className="flex items-center gap-1 text-amber-400 font-medium"
                                title="Partially indexed (some visual pages pending OCR credentials)"
                              >
                                <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
                                Ready (Partial)
                              </span>
                            ) : (
                              <span className="text-red-400 font-mono" title={doc.error_message || 'Indexing failed'}>
                                {doc.error_message ? `Failed: ${doc.error_message.slice(0, 24)}...` : 'Error'}
                              </span>
                            )}
                            <span className="text-[#929B89]">
                              • {doc.file_size_bytes < 1024 * 1024 ? `${(doc.file_size_bytes / 1024).toFixed(0)}KB` : `${(doc.file_size_bytes / 1024 / 1024).toFixed(1)}MB`}
                            </span>
                          </div>
                        </div>
                        <button
                          onClick={() => toggleDocSelection(doc.id)}
                          className="absolute -top-1.5 -right-1.5 w-5 h-5 rounded-full bg-[#10130F] border border-[#394336] hover:border-red-400 text-[#929B89] hover:text-red-400 flex items-center justify-center transition-colors cursor-pointer shadow-sm"
                          title="Detach file from chat"
                        >
                          <X size={11} />
                        </button>
                      </div>
                    ))}

                  {isUploadingDoc && selectedDocIds.length === 0 && (
                    <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#20271F] border border-ember-copper/60 text-xs font-mono text-[#E59A64] animate-pulse">
                      <Loader2 size={13} className="animate-spin text-ember-copper" />
                      <span>Uploading & Indexing...</span>
                    </div>
                  )}

                  {/* Reranker Mode Selector */}
                  <div className="w-full sm:w-auto sm:ml-auto flex items-center justify-between sm:justify-end gap-1.5 font-mono text-[10px]">
                    <span className="text-[#929B89]">Reranker:</span>
                    {(['onnx', 'baseline'] as const).map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => setSelectedReranker(r)}
                        className={`px-2 py-0.5 rounded border transition-all cursor-pointer ${
                          selectedReranker === r
                            ? 'bg-ember-copper/20 border-ember-copper text-[#E59A64] font-semibold shadow-xs'
                            : 'bg-[#10130F] border-[#394336] text-[#929B89] hover:text-[#F1EEE6] hover:border-[#A5B49A]'
                        }`}
                        title={
                          r === 'onnx'
                            ? 'ONNX Cross-Encoder (Quantized INT8 - Render Safe)'
                            : 'Baseline (OFF - Base Dense + FTS + RRF)'
                        }
                      >
                        {r === 'baseline' ? 'OFF' : r.toUpperCase()}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Main Input Controls Row */}
              <div className="flex items-center gap-2 sm:gap-3 px-2.5 sm:px-3.5 py-2 sm:py-2.5">
                {/* Attachment Paperclip Button (Direct File Chooser like ChatGPT) */}
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className={`w-9 h-9 rounded-lg border flex items-center justify-center transition-colors flex-shrink-0 cursor-pointer ${
                    selectedDocIds.length > 0
                      ? 'bg-[#20271F] border-ember-copper text-[#E59A64]'
                      : 'bg-[#20271F] border-[#394336] text-[#A5B49A] hover:text-[#F1EEE6] hover:border-ember-copper'
                  }`}
                  title="Attach document (.pdf, .md, .txt, .py, .json)"
                >
                  <Paperclip size={16} />
                </button>

                {/* Web Search Mode Toggle (Auto / Manual Web On / Off; Locked in Local & PDF modes) */}
                {(() => {
                  const isWebLocked = engineMode === 'local' || selectedDocIds.length > 0;
                  const effectiveMode = resolveEffectiveWebSearchMode(engineMode, selectedDocIds.length, webSearchMode);
                  const modeLabel =
                    engineMode === 'local'
                      ? 'Local'
                      : selectedDocIds.length > 0
                      ? 'PDF'
                      : effectiveMode === 'on'
                      ? 'Web'
                      : effectiveMode === 'auto'
                      ? 'Auto'
                      : 'Off';
                  const titleText =
                    engineMode === 'local'
                      ? 'Web search locked OFF in Local Sovereign Mode (0B Egress)'
                      : selectedDocIds.length > 0
                      ? 'PDF grounding active — detach files to enable Web Search'
                      : effectiveMode === 'auto'
                      ? 'Web Search: Auto (Intent checker runs when live info is needed) — click to switch'
                      : effectiveMode === 'on'
                      ? 'Web Search: Always ON (Manual trigger) — click to switch'
                      : 'Web Search: OFF (Direct LLM only) — click to switch';
                  return (
                    <button
                      type="button"
                      onClick={cycleWebSearchMode}
                      disabled={isWebLocked}
                      title={titleText}
                      data-testid="web-search-toggle"
                      className={`h-9 px-2 sm:px-2.5 rounded-lg border flex items-center gap-1.5 font-mono text-[10px] sm:text-[11px] transition-all flex-shrink-0 ${
                        isWebLocked
                          ? 'bg-[#10130F] border-[#394336]/60 text-[#929B89]/70 cursor-not-allowed'
                          : effectiveMode === 'on'
                          ? 'bg-[#E59A64]/15 border-ember-copper text-[#E59A64] font-semibold cursor-pointer shadow-xs'
                          : effectiveMode === 'auto'
                          ? 'bg-[#1B241A] border-[#A5B49A]/70 text-[#F1EEE6] hover:border-ember-copper cursor-pointer'
                          : 'bg-[#171C17] border-[#394336] text-[#8C9684] hover:text-[#F1EEE6] hover:border-[#A5B49A] cursor-pointer'
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                          isWebLocked
                            ? engineMode === 'local'
                              ? 'bg-emerald-400/70'
                              : 'bg-[#E59A64]/70'
                            : effectiveMode === 'on'
                            ? 'bg-[#E59A64]'
                            : effectiveMode === 'auto'
                            ? 'bg-emerald-400'
                            : 'bg-[#5A6555]'
                        }`}
                      />
                      <Globe size={13} />
                      <span>{modeLabel}</span>
                    </button>
                  );
                })()}

                {/* Textarea Input */}
                <textarea
                  ref={textareaRef}
                  value={input}
                  onChange={handleTextareaInput}
                  onKeyDown={handleKeyDown}
                  placeholder={
                    selectedDocIds.length > 0
                      ? `Ask anything grounded in ${documents.find((d) => selectedDocIds.includes(d.id))?.filename || 'attached file'}...`
                      : 'Ask Groq anything...'
                  }
                  rows={1}
                  className="flex-1 min-w-0 bg-transparent resize-none text-sm text-[#F1EEE6] placeholder:text-[#929B89] focus:outline-none py-1 max-h-32 font-sans select-text"
                />

                {/* Shift + Enter Hint */}
                <div className="hidden sm:flex flex-col items-end justify-center font-mono text-[10px] text-[#A5B49A] leading-tight select-none flex-shrink-0 px-1">
                  <span>Shift + Enter</span>
                  <span className="text-[#929B89]">New line</span>
                </div>

                {/* Send or Stop Action Button */}
                {isGenerating ? (
                  <button
                    onClick={handleStop}
                    className="w-10 h-10 rounded-lg bg-[#20271F] border border-red-500/80 text-red-400 hover:bg-red-950/40 flex items-center justify-center transition-colors flex-shrink-0 cursor-pointer shadow-md"
                    title="Stop generating"
                  >
                    <Square size={14} fill="currentColor" />
                  </button>
                ) : (
                  <button
                    onClick={() => handleSend()}
                    disabled={!input.trim()}
                    className={`w-10 h-10 rounded-lg flex items-center justify-center transition-all flex-shrink-0 ${
                      input.trim()
                        ? 'bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] cursor-pointer shadow-[1px_1px_0px_0px_#A5B49A]'
                        : 'bg-[#20271F] border border-[#394336] text-ember-muted cursor-not-allowed opacity-60'
                    }`}
                    title="Send prompt"
                  >
                    <Send size={16} className={input.trim() ? 'fill-current' : ''} />
                  </button>
                )}
              </div>
            </div>
          </div>
        </footer>
      </section>

      {/* Hidden File Input for Document Uploads */}
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.md,.txt,.py,.json"
        className="hidden"
        onChange={handleUploadFile}
      />

      {/* =========================================================================
          DOCUMENT INTELLIGENCE (RAG) DRAWER / MODAL
      ========================================================================= */}
      {isDocDrawerOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-2.5 sm:p-4">
          <div className="w-full max-w-2xl bg-[#171C17] border border-[#394336] rounded-xl shadow-[6px_6px_0px_0px_#E59A64] sm:shadow-[8px_8px_0px_0px_#E59A64] flex flex-col max-h-[92dvh] sm:max-h-[85vh] overflow-hidden">
            {/* Modal Header */}
            <div className="flex items-center justify-between gap-2 p-4 sm:p-5 border-b border-[#394336] bg-[#10130F]">
              <div className="flex items-center gap-2.5 min-w-0">
                <BookOpen size={20} className="text-[#E59A64] flex-shrink-0" />
                <div className="min-w-0">
                  <h3 className="font-sans font-bold text-sm sm:text-base text-[#F1EEE6] tracking-wide truncate">
                    Document Intelligence & RAG
                  </h3>
                  <p className="font-mono text-[11px] sm:text-xs text-[#A5B49A] truncate">
                    Vector Embeddings (768d nomic-embed-text) + PostgreSQL Full-Text Search
                  </p>
                </div>
              </div>
              <button
                onClick={() => setIsDocDrawerOpen(false)}
                className="w-8 h-8 rounded-lg bg-[#20271F] border border-[#394336] text-[#A5B49A] hover:text-[#F1EEE6] flex items-center justify-center cursor-pointer transition-colors flex-shrink-0"
              >
                <X size={16} />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-4 sm:p-5 space-y-4 overflow-y-auto flex-1 font-sans">
              {/* Upload Action Card */}
              <div className="p-4 rounded-lg bg-[#20271F] border border-[#394336] flex flex-col sm:flex-row items-center justify-between gap-3">
                <div>
                  <h4 className="font-medium text-sm text-[#F1EEE6]">Upload Knowledge Document</h4>
                  <p className="font-mono text-xs text-[#929B89]">
                    Supported formats: PDF, Markdown, TXT, Safe Python AST, JSON (Max 50MB)
                  </p>
                </div>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isUploadingDoc}
                  className="w-full sm:w-auto px-4 py-2 bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] font-semibold text-xs rounded-lg flex items-center justify-center gap-2 shadow-[2px_2px_0px_0px_#A5B49A] transition-all cursor-pointer disabled:opacity-50"
                >
                  {isUploadingDoc ? (
                    <>
                      <Loader2 size={14} className="animate-spin" />
                      <span>Vectorizing...</span>
                    </>
                  ) : (
                    <>
                      <UploadCloud size={16} />
                      <span>Upload File</span>
                    </>
                  )}
                </button>
              </div>

              {/* Ingested Documents List */}
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] sm:text-xs font-mono text-[#A5B49A] px-1">
                  <span>INGESTED DOCUMENTS ({documents.length})</span>
                  <span className="hidden sm:inline">SELECT TO GROUND CHAT</span>
                </div>

                {documents.length === 0 ? (
                  <div className="py-8 text-center border border-dashed border-[#394336] rounded-lg">
                    <FileText size={32} className="mx-auto text-[#929B89] mb-2 opacity-50" />
                    <p className="text-xs font-mono text-[#929B89]">
                      No documents uploaded yet. Upload a file to enable grounded RAG.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                    {documents.map((doc) => {
                      const isSelected = selectedDocIds.includes(doc.id);
                      return (
                        <div
                          key={doc.id}
                          className={`p-3 rounded-lg border transition-all flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 sm:gap-3 ${
                            isSelected
                              ? 'bg-[#20271F] border-ember-copper shadow-sm'
                              : 'bg-[#10130F] border-[#394336] hover:border-[#A5B49A]/50'
                          }`}
                        >
                          {/* Checkbox & File Info */}
                          <div
                            onClick={() => toggleDocSelection(doc.id)}
                            className="flex items-center gap-3 flex-1 min-w-0 cursor-pointer"
                          >
                            <div className="text-ember-copper flex-shrink-0">
                              {isSelected ? (
                                <CheckSquare size={18} className="text-[#E59A64]" />
                              ) : (
                                <Square size={18} className="text-[#929B89]" />
                              )}
                            </div>
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-2">
                                <span className="font-semibold text-sm text-[#F1EEE6] truncate">
                                  {doc.filename}
                                </span>
                                <span className="px-1.5 py-0.2 rounded text-[10px] font-mono uppercase bg-[#171C17] border border-[#394336] text-[#A5B49A]">
                                  {doc.file_type}
                                </span>
                              </div>
                              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs font-mono text-[#929B89] mt-0.5">
                                <span>{doc.page_count} pages</span>
                                <span>•</span>
                                <span>{doc.chunk_count} chunks</span>
                                <span>•</span>
                                <span>
                                  {doc.file_size_bytes < 1024 * 1024 ? `${(doc.file_size_bytes / 1024).toFixed(0)} KB` : `${(doc.file_size_bytes / 1024 / 1024).toFixed(2)} MB`}
                                </span>
                              </div>
                            </div>
                          </div>

                          {/* Status Badge & Actions */}
                          <div className="flex items-center gap-3 flex-shrink-0">
                            {doc.status === 'completed' ? (
                              <span className="text-[10px] font-mono text-emerald-400 bg-emerald-950/40 border border-emerald-800/60 px-2 py-0.5 rounded">
                                Ready
                              </span>
                            ) : doc.status === 'partial' ? (
                              <span
                                className="text-[10px] font-mono text-amber-400 bg-amber-950/40 border border-amber-800/60 px-2 py-0.5 rounded cursor-help"
                                title="Partially indexed (some visual pages pending OCR credentials)"
                              >
                                Ready (Partial)
                              </span>
                            ) : doc.status === 'processing' ? (
                              <span className="text-[10px] font-mono text-ember-copper bg-amber-950/40 border border-amber-800/60 px-2 py-0.5 rounded animate-pulse">
                                Indexing...
                              </span>
                            ) : (
                              <span
                                className="text-[10px] font-mono text-red-400 bg-red-950/40 border border-red-800/60 px-2 py-0.5 rounded cursor-help"
                                title={doc.error_message || 'Indexing failed'}
                              >
                                {doc.error_message ? `Error: ${doc.error_message.slice(0, 20)}...` : 'Error'}
                              </span>
                            )}

                            <button
                              onClick={() => handleDeleteDocument(doc.id)}
                              className="text-[#929B89] hover:text-red-400 p-1 transition-colors cursor-pointer"
                              title="Delete document and chunk vectors"
                            >
                              <Trash2 size={15} />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="p-4 border-t border-[#394336] bg-[#10130F] flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
              <span className="text-[#A5B49A]">
                {selectedDocIds.length} document{selectedDocIds.length !== 1 ? 's' : ''} selected for chat grounding
              </span>
              <button
                onClick={() => setIsDocDrawerOpen(false)}
                className="px-4 py-1.5 bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] font-semibold rounded shadow-sm cursor-pointer"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Verified Evidence & Citation Preview Drawer */}
      <CitationDrawer
        isOpen={previewDrawerOpen}
        onClose={() => setPreviewDrawerOpen(false)}
        citations={previewCitations}
        initialIndex={previewInitialIndex}
      />

      {/* Per-User GitHub PAT Connect Modal */}
      {isGitHubModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-3">
          <div className="w-full max-w-md bg-[#171C17] border border-[#394336] rounded-xl shadow-[6px_6px_0px_0px_#E59A64] overflow-hidden">
            <div className="flex items-center justify-between px-4 py-3.5 border-b border-[#394336] bg-[#10130F]">
              <div className="flex items-center gap-2">
                <KeyRound size={16} className="text-[#E59A64]" />
                <h3 className="font-sans font-bold text-sm text-[#F1EEE6]">
                  Connect GitHub MCP (Personal Access Token)
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setIsGitHubModalOpen(false)}
                className="w-7 h-7 rounded bg-[#20271F] border border-[#394336] text-[#929B89] hover:text-[#F1EEE6] flex items-center justify-center cursor-pointer"
              >
                <X size={14} />
              </button>
            </div>

            <form onSubmit={handleConnectGitHub} className="p-4 space-y-3.5 font-sans">
              <p className="text-xs text-[#B7BDAE] leading-relaxed">
                Paste a GitHub Fine-Grained PAT to inspect your repositories, commits, pull requests, and code slices.
                Your token is Fernet-encrypted server-side per session and never exposed to LLM prompts or chat logs.
              </p>

              <div className="space-y-1.5">
                <label className="block font-mono text-[10px] uppercase tracking-wider text-[#A5B49A]">
                  GitHub Personal Access Token
                </label>
                <input
                  type="password"
                  value={githubPatInput}
                  onChange={(e) => setGithubPatInput(e.target.value)}
                  placeholder="github_pat_... or ghp_..."
                  autoFocus
                  className="w-full bg-[#10130F] border border-[#394336] focus:border-[#E59A64] rounded-lg px-3 py-2 text-xs font-mono text-[#F1EEE6] placeholder-[#929B89]/60 focus:outline-none"
                />
                <p className="text-[10px] font-mono text-[#929B89]">
                  Recommended read permissions: Metadata, Contents, Pull Requests (+ Issues for HITL issue creation).
                </p>
              </div>

              {githubConnectError && (
                <div className="px-3 py-2 rounded bg-red-950/40 border border-red-500/45 text-xs font-mono text-red-300">
                  {githubConnectError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setIsGitHubModalOpen(false)}
                  className="px-3 py-1.5 rounded text-xs font-mono bg-[#20271F] border border-[#394336] text-[#B7BDAE] hover:text-[#F1EEE6] cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isConnectingGitHub || githubPatInput.trim().length < 10}
                  className="px-4 py-1.5 rounded text-xs font-mono font-semibold bg-[#E59A64] hover:bg-[#F0AB78] text-[#10130F] transition-colors cursor-pointer disabled:opacity-50"
                >
                  {isConnectingGitHub ? 'Verifying...' : 'Verify & Connect'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
