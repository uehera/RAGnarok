/**
 * RAGnarok Web Interface — Production-Grade Vanilla Client.
 *
 * Implements:
 * - 3-tab navigation: Chat, Vault (knowledge storage), Library (file upload & sync).
 * - Focus mode: collapsible sidebar toggle and power-user keybindings (Ctrl+K, Esc).
 * - Auto-expanding multiline textarea with Shift+Enter support.
 * - Interactive inline citation badges with tooltips and 1-click evidence inspection.
 * - Client-side markdown rendering, code fences with copy buttons, and copy response.
 * - Strict conditional Evidence Panel states (Empty, Verified Supporting, No Relevant Evidence).
 * - Passage keyword highlighting within the parent context modal.
 * - Live Vault search filter, chunk metrics, and manual index rebuild.
 * - Immediate post-upload search indexing sync.
 */

document.addEventListener("DOMContentLoaded", () => {
  // --- DOM Elements ---
  const mainLayout = document.getElementById("mainLayout");
  const toggleSidebarBtn = document.getElementById("toggleSidebarBtn");
  const navButtons = document.querySelectorAll(".nav-btn");
  const viewPanels = {
    chat: document.getElementById("chatView"),
    library: document.getElementById("libraryView"),
    vault: document.getElementById("vaultView"),
    metrics: document.getElementById("metricsView"),
  };

  const chatForm = document.getElementById("chatForm");
  const queryInput = document.getElementById("queryInput");
  const sendBtn = document.getElementById("sendBtn");
  const stopBtn = document.getElementById("stopBtn");
  const chatMessages = document.getElementById("chatMessages");
  const clearChatBtn = document.getElementById("clearChatBtn");

  const strategySelect = document.getElementById("strategySelect");
  const rerankToggle = document.getElementById("rerankToggle");
  const selfRagToggle = document.getElementById("selfRagToggle");
  const multiHopToggle = document.getElementById("multiHopToggle");

  const evidenceList = document.getElementById("evidenceList");
  const evidenceStatusBadge = document.getElementById("evidenceStatusBadge");
  const sidebarEvidence = document.getElementById("sidebarEvidence");
  const toggleEvidenceBtn = document.getElementById("toggleEvidenceBtn");
  const showEvidenceBtn = document.getElementById("showEvidenceBtn");
  const retrievalMetricsPanel = document.getElementById("retrievalMetricsPanel");
  const metricLatency = document.getElementById("metricLatency");
  const metricStrategy = document.getElementById("metricStrategy");
  const metricChunks = document.getElementById("metricChunks");

  // Modals & Source Inspection
  const sourceModal = document.getElementById("sourceModal");
  const modalTitle = document.getElementById("modalTitle");
  const modalMeta = document.getElementById("modalMeta");
  const modalContent = document.getElementById("modalContent");
  const modalCloseBtn = document.getElementById("modalCloseBtn");

  const shortcutsBtn = document.getElementById("shortcutsBtn");
  const shortcutsModal = document.getElementById("shortcutsModal");
  const modalCloseShortcutsBtn = document.getElementById("modalCloseShortcutsBtn");

  // Vault & Library DOM
  const reindexVaultBtn = document.getElementById("reindexVaultBtn");
  const refreshVaultBtn = document.getElementById("refreshVaultBtn");
  const clearLibraryBtn = document.getElementById("clearLibraryBtn");
  const libraryUploadBtn = document.getElementById("libraryUploadBtn");
  const libraryFileInput = document.getElementById("libraryFileInput");
  const libraryUploadStatus = document.getElementById("libraryUploadStatus");
  const vaultSearchInput = document.getElementById("vaultSearchInput");
  const vaultStatsIndicator = document.getElementById("vaultStatsIndicator");
  const vaultTbody = document.getElementById("vaultTbody");
  const metricTotalDocs = document.getElementById("metricTotalDocs");
  const metricTotalChunks = document.getElementById("metricTotalChunks");

  const uploadDropzone = document.getElementById("uploadDropzone");
  const fileUploadInput = document.getElementById("fileUploadInput");
  const uploadStatusMessage = document.getElementById("uploadStatusMessage");
  const ingestionStepper = document.getElementById("ingestionStepper");
  const quarantineTbody = document.getElementById("quarantineTbody");
  const quarantineAuditDrawer = document.getElementById("quarantineAuditDrawer");
  const auditTableContainer = document.getElementById("auditTableContainer");
  const auditJsonContent = document.getElementById("auditJsonContent");
  const auditDrawerTitle = document.getElementById("auditDrawerTitle");
  const toggleRawJsonBtn = document.getElementById("toggleRawJsonBtn");
  const closeAuditBtn = document.getElementById("closeAuditBtn");
  const chatAttachBtn = document.getElementById("chatAttachBtn");
  const chatFileInput = document.getElementById("chatFileInput");
  const chatUploadStatus = document.getElementById("chatUploadStatus");
  const refreshQuarantineBtn = document.getElementById("refreshQuarantineBtn");
  const exitAppBtn = document.getElementById("exitAppBtn");
  const exitModal = document.getElementById("exitModal");
  const modalCloseExitBtn = document.getElementById("modalCloseExitBtn");
  const cancelExitBtn = document.getElementById("cancelExitBtn");
  const confirmExitBtn = document.getElementById("confirmExitBtn");
  const downloadReportBtn = document.getElementById("downloadReportBtn");
  const refreshMetricsBtn = document.getElementById("refreshMetricsBtn");

  // Runtime State
  let currentEvidenceState = [];
  let conversationHistory = [];
  let lastQueryString = "";
  let vaultDocumentsCache = [];
  let activeAbortController = null;
  let currentSortColumn = "filename";
  let currentSortDirection = "asc";

  // -------------------------------------------------------------------------
  // 1. Sidebar & Evidence Focus Mode & Global Keybindings
  // -------------------------------------------------------------------------
  if (toggleSidebarBtn && mainLayout) {
    toggleSidebarBtn.addEventListener("click", () => {
      mainLayout.classList.toggle("sidebar-collapsed");
    });
  }

  function setEvidenceCollapsed(collapsed) {
    if (!mainLayout) return;
    if (collapsed && showEvidenceBtn && sidebarEvidence?.contains(document.activeElement)) {
      document.activeElement.blur();
    }
    mainLayout.classList.toggle("evidence-collapsed", collapsed);
    if (sidebarEvidence) {
      sidebarEvidence.inert = collapsed;
      sidebarEvidence.setAttribute("aria-hidden", String(collapsed));
    }
    if (collapsed && showEvidenceBtn) {
      showEvidenceBtn.focus();
    } else if (!collapsed && toggleEvidenceBtn) {
      toggleEvidenceBtn.focus();
    }
  }

  if (toggleEvidenceBtn && mainLayout) {
    toggleEvidenceBtn.addEventListener("click", () => {
      setEvidenceCollapsed(!mainLayout.classList.contains("evidence-collapsed"));
    });
  }

  if (showEvidenceBtn && mainLayout) {
    showEvidenceBtn.addEventListener("click", () => {
      setEvidenceCollapsed(false);
    });
  }

  if (shortcutsBtn && shortcutsModal) {
    shortcutsBtn.addEventListener("click", () => {
      shortcutsModal.style.display = "flex";
    });
  }

  if (modalCloseShortcutsBtn && shortcutsModal) {
    modalCloseShortcutsBtn.addEventListener("click", () => {
      shortcutsModal.style.display = "none";
    });
  }

  if (shortcutsModal) {
    shortcutsModal.addEventListener("click", (e) => {
      if (e.target === shortcutsModal) {
        shortcutsModal.style.display = "none";
      }
    });
  }

  // Keyboard Shortcuts (Ctrl+K or '/' to focus, '?' for shortcuts, Esc to close modals)
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey && e.key.toLowerCase() === "k") || (e.key === "/" && document.activeElement !== queryInput)) {
      e.preventDefault();
      if (queryInput) {
        queryInput.focus();
        queryInput.select();
      }
    } else if (e.key === "?" && document.activeElement !== queryInput) {
      e.preventDefault();
      if (shortcutsModal) {
        shortcutsModal.style.display = (shortcutsModal.style.display === "flex") ? "none" : "flex";
      }
    } else if (e.key === "Escape") {
      if (sourceModal && sourceModal.style.display !== "none") {
        sourceModal.style.display = "none";
      }
      if (shortcutsModal && shortcutsModal.style.display !== "none") {
        shortcutsModal.style.display = "none";
      }
      if (quarantineAuditDrawer && quarantineAuditDrawer.style.display !== "none") {
        quarantineAuditDrawer.style.display = "none";
      }
      if (exitModal && exitModal.style.display !== "none") {
        exitModal.style.display = "none";
      }
    }
  });

  // Starter Prompt Chips
  function attachStarterChipListeners() {
    document.querySelectorAll(".starter-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const prompt = chip.getAttribute("data-prompt");
        if (queryInput && prompt) {
          queryInput.value = prompt;
          queryInput.style.height = "auto";
          queryInput.style.height = `${queryInput.scrollHeight}px`;
          if (chatForm) chatForm.dispatchEvent(new Event("submit"));
        }
      });
    });
  }
  attachStarterChipListeners();

  // -------------------------------------------------------------------------
  // 2. Navigation Tab Switching (Chat, Vault, Library)
  // -------------------------------------------------------------------------
  function switchTab(targetTab) {
    navButtons.forEach((b) => b.classList.remove("active"));
    const activeBtn = document.querySelector(`.nav-btn[data-tab="${targetTab}"]`);
    if (activeBtn) activeBtn.classList.add("active");

    Object.entries(viewPanels).forEach(([tabName, panel]) => {
      if (!panel) return;
      panel.style.display = (tabName === targetTab) ? "flex" : "none";
    });

    // Evidence panel appears strictly in the Chat interface
    if (sidebarEvidence && mainLayout) {
      if (targetTab === "chat") {
        sidebarEvidence.style.display = "flex";
        mainLayout.classList.remove("no-evidence");
      } else {
        sidebarEvidence.style.display = "none";
        mainLayout.classList.add("no-evidence");
      }
    }

    if (targetTab === "library") loadVaultDocuments();
    if (targetTab === "vault") loadQuarantineVault();
    if (targetTab === "metrics") loadMetricsDashboard(true);
  }

  navButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      switchTab(btn.getAttribute("data-tab"));
    });
  });

  // -------------------------------------------------------------------------
  // 3. Strict Conditional Evidence Panel States & Retrieval Metrics
  // -------------------------------------------------------------------------
  function updateRetrievalMetrics(metrics) {
    if (!metrics) return;
    if (metricLatency) {
      const totalMs = metrics.pipeline_total_ms;
      if (typeof totalMs === "number" && Number.isFinite(totalMs) && totalMs > 0) {
        metricLatency.textContent = totalMs >= 1000 ? `${(totalMs / 1000).toFixed(2)}s` : `${totalMs.toFixed(1)}ms`;
        metricLatency.title = `Search: ${metrics.retrieval_ms ?? 0}ms · Rerank: ${metrics.rerank_ms ?? 0}ms · RAES: ${metrics.raes_context_ms ?? 0}ms`;
      } else {
        metricLatency.textContent = metrics.latency_formatted || (metrics.latency_ms !== undefined ? `${metrics.latency_ms}ms` : "—");
        metricLatency.title = "";
      }
    }
    if (metricStrategy) {
      metricStrategy.textContent = metrics.strategy || "—";
    }
    if (metricChunks) {
      metricChunks.textContent = metrics.chunks || "—";
    }
  }

  function resetRetrievalMetrics() {
    if (metricLatency) {
      metricLatency.textContent = "—";
      metricLatency.title = "";
    }
    if (metricStrategy) metricStrategy.textContent = "—";
    if (metricChunks) metricChunks.textContent = "—";
  }

  function setEvidenceEmptyState() {
    currentEvidenceState = [];
    resetRetrievalMetrics();
    if (evidenceStatusBadge) evidenceStatusBadge.style.display = "none";
    if (evidenceList) {
      evidenceList.innerHTML = `
        <div class="evidence-empty-state">
          <p class="evidence-empty-title">No evidence to display</p>
          <p class="evidence-empty-desc">Supporting sources will appear here when relevant to your query.</p>
        </div>
      `;
    }
  }

  function renderEvidenceNoticeCard({
    badgeText,
    badgeClass,
    tone = "gray",
    title,
    summary,
    rows = [],
    hint = "",
  }) {
    currentEvidenceState = [];
    if (evidenceStatusBadge) {
      if (badgeText) {
        evidenceStatusBadge.textContent = badgeText;
        evidenceStatusBadge.className = `badge ${badgeClass || "badge-gray"}`;
        evidenceStatusBadge.style.display = "inline-flex";
      } else {
        evidenceStatusBadge.style.display = "none";
      }
    }
    if (!evidenceList) return;

    const rowsHtml = rows.length
      ? `<div class="evidence-state-rows">${rows
          .map(
            ([label, value]) =>
              `<div class="evidence-state-row"><span class="evidence-state-row-label">${escapeHtml(
                label
              )}</span><span class="evidence-state-row-value">${escapeHtml(String(value))}</span></div>`
          )
          .join("")}</div>`
      : "";

    const hintHtml = hint
      ? `<p class="evidence-state-hint"><strong>Next Step:</strong> ${escapeHtml(hint)}</p>`
      : "";

    evidenceList.innerHTML = `
      <div class="evidence-state-card tone-${escapeHtml(tone)}">
        <div class="evidence-state-header">
          <h4 class="evidence-state-title">${escapeHtml(title)}</h4>
        </div>
        <p class="evidence-state-summary">${escapeHtml(summary)}</p>
        ${rowsHtml}
        ${hintHtml}
      </div>
    `;
  }

  function setEvidenceNotFoundState() {
    renderEvidenceNoticeCard({
      badgeText: "",
      tone: "gray",
      title: "No Evidence Selected",
      summary: "No supporting passages were returned for this turn.",
      hint: "Try a more specific query or verify indexed documents in Library.",
    });
  }

  function setEvidenceEmptyCorpusState() {
    renderEvidenceNoticeCard({
      badgeText: "Empty Library",
      badgeClass: "badge-gray",
      tone: "gray",
      title: "No Indexed Documents Matched",
      summary: "The retrieval vault returned zero passages for this query.",
      rows: [["Storage", "DuckDB / Tantivy / USearch INT8"]],
      hint: "Upload .md, .txt, .pdf, .docx, .csv, .json, .html, or code files in the Library tab first.",
    });
  }

  function setEvidencePiiRedactedState(secretsList) {
    const redactedText = Array.isArray(secretsList) && secretsList.length > 0
      ? secretsList.join(", ")
      : "Personal / Sensitive PII";
    renderEvidenceNoticeCard({
      badgeText: "Privacy Guard",
      badgeClass: "badge-amber",
      tone: "amber",
      title: "Sensitive Details Withheld",
      summary: "Output Guard redacted or withheld protected personal credentials/PII from the generated response.",
      rows: [
        ["Policy", "Surface 3 & 4 Output Guard"],
        ["Redacted", redactedText],
      ],
      hint: "Inspect the source document directly in Library if you are authorized.",
    });
  }

  function setEvidenceErrorState(title, message, hint) {
    renderEvidenceNoticeCard({
      badgeText: "Error",
      badgeClass: "badge-red",
      tone: "red",
      title: title || "Pipeline Error",
      summary: message || "The request could not be completed.",
      rows: [["Status", "Aborted / Failed"]],
      hint: hint || "Check provider credentials (.env) or run 'rag doctor'.",
    });
  }

  function setEvidenceUngroundedState() {
    renderEvidenceNoticeCard({
      badgeText: "Ungrounded",
      badgeClass: "badge-amber",
      tone: "amber",
      title: "Verification Pending / No Cited Passages",
      summary: "No retrieved passage provided verifiable citation support for this answer.",
      rows: [["Verification", "Zero Cited Passages"]],
      hint: "Rephrase with specific terms or check document coverage in Library.",
    });
  }

  function setEvidenceSelfRagDirectState(reasoning) {
    renderEvidenceNoticeCard({
      badgeText: "Direct Generation",
      badgeClass: "badge-purple",
      tone: "purple",
      title: "Self-RAG Parametric Answer",
      summary: reasoning || "Classified as general knowledge; corpus retrieval bypassed.",
      rows: [["Retrieval", "0 chunks (Compute Saved)"]],
    });
  }

  function setEvidenceConversationalState(isInstant) {
    renderEvidenceNoticeCard({
      badgeText: isInstant ? "Instant" : "Conversational",
      badgeClass: "badge-blue",
      tone: "blue",
      title: isInstant ? "Instant Predefined Reply" : "Conversational Turn",
      summary: isInstant
        ? "Matched a built-in conversational or identity query; retrieval and LLM calls were skipped."
        : "Greeting or conversational message; corpus retrieval was skipped.",
      rows: [["Compute", isInstant ? "0ms retrieval · 0 API tokens" : "0 chunks (Skipped)"]],
    });
  }

  function setEvidenceSystemOverviewState() {
    renderEvidenceNoticeCard({
      badgeText: "System Overview",
      badgeClass: "badge-blue",
      tone: "blue",
      title: "Built-in System Overview",
      summary: "No matching documents were found in the Library, so RAGnarok returned its built-in system overview.",
      rows: [["Corpus Match", "0 chunks (Fallback active)"]],
      hint: "Upload documents in Library for document-grounded answers with citations.",
    });
  }

  function setEvidenceIncidentAlertState(eventData) {
    const incidentId = eventData.incident_id || `SEC-${Math.random().toString(36).substring(2, 8).toUpperCase()}`;
    const threatRule = eventData.threat_rule || "SAFETY_POLICY_VIOLATION";
    const reasonText = eventData.reason || eventData.matched_pattern || "Blocked by input safety policy.";
    const tierLabel = (eventData.tier === "tier2" || eventData.tier === "tier2_deberta")
      ? "Tier 2 Semantic Guard"
      : "Tier 1 Fast-Path Regex";

    renderEvidenceNoticeCard({
      badgeText: "Blocked",
      badgeClass: "badge-red",
      tone: "red",
      title: "Security Firewall Intercept",
      summary: "Query execution was halted before vector retrieval or LLM generation.",
      rows: [
        ["Incident ID", incidentId],
        ["Threat Class", threatRule],
        ["Defense Layer", tierLabel],
        ["Reason", reasonText],
        ["Compute Saved", "0 chunks · 0 tokens"],
      ],
    });
  }

  function buildRaesLedgerCard(raesTelemetry) {
    if (!raesTelemetry) return null;
    const snap = raesTelemetry.snapshot_hash_prefix || "unverified";
    const admitted = raesTelemetry.admitted_count ?? raesTelemetry.selected_count ?? 0;
    const rejected = raesTelemetry.rejected_count ?? 0;
    const escalated = raesTelemetry.escalated_count ?? 0;
    const statuses = raesTelemetry.assessor_statuses || {};
    const tamperText = rejected > 0 ? `${rejected} dropped (IRA/InRA)` : "Intact";
    const conflictText = escalated > 0 ? `${escalated} flagged (CRA)` : "0 flagged";
    const assessorSummary = Object.keys(statuses).length
      ? Object.entries(statuses).map(([k, v]) => `${k}:${v}`).join(" · ")
      : "PRA:OK · IRA:OK · InRA:OK · CRA:OK";

    const ledger = document.createElement("div");
    ledger.className = "raes-ledger-card";
    ledger.title = "Click to expand RAES assessor statuses";
    ledger.innerHTML = `
      <div class="raes-ledger-header">
        <span class="raes-ledger-title">▾ RAES Evidence Ledger</span>
        <span class="raes-sha-pill">SHA: ${escapeHtml(snap)}</span>
      </div>
      <div class="raes-ledger-grid">
        <div class="raes-ledger-row"><span>Registry</span><strong>${admitted} verified · ${rejected} rejected</strong></div>
        <div class="raes-ledger-row"><span>Tamper Shield</span><strong>${escapeHtml(tamperText)}</strong></div>
        <div class="raes-ledger-row"><span>Conflict Radar</span><strong>${escapeHtml(conflictText)}</strong></div>
      </div>
      <div class="raes-ledger-details">
        <div><strong>Assessors:</strong> ${escapeHtml(assessorSummary)}</div>
        <div><strong>Gates:</strong> j10=${Boolean(raesTelemetry.j10_enabled)} · c09=${Boolean(raesTelemetry.c09_enabled)}</div>
      </div>
    `;
    ledger.addEventListener("click", () => ledger.classList.toggle("expanded"));
    return ledger;
  }

  function renderEvidencePanel(supportingSources, raesTelemetry = null, provenanceReceipt = null) {
    if (!evidenceList) return;
    if (!supportingSources || supportingSources.length === 0) {
      setEvidenceNotFoundState();
      return;
    }

    evidenceList.innerHTML = "";
    const ledgerCard = buildRaesLedgerCard(raesTelemetry);
    if (ledgerCard) {
      evidenceList.appendChild(ledgerCard);
    }
    if (provenanceReceipt && provenanceReceipt.receipt_prefix) {
      const receiptBar = document.createElement("div");
      receiptBar.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.5rem;";
      receiptBar.innerHTML = `
        <span class="badge badge-blue" title="SHA-256: ${escapeHtml(provenanceReceipt.receipt_sha256 || "")}">Receipt: ${escapeHtml(provenanceReceipt.receipt_prefix)}</span>
        <button type="button" class="pill-btn copy-receipt-btn">Copy Audit Receipt</button>
      `;
      const copyBtn = receiptBar.querySelector(".copy-receipt-btn");
      if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(JSON.stringify(provenanceReceipt, null, 2));
            copyBtn.textContent = "✓ Copied Receipt";
            setTimeout(() => (copyBtn.textContent = "Copy Audit Receipt"), 2000);
          } catch (_) {
            copyBtn.textContent = "Copy failed";
          }
        });
      }
      evidenceList.appendChild(receiptBar);
    }
    supportingSources.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "evidence-item";
      card.id = `evidence-card-${item.source_index || idx + 1}`;
      const sourceNum = String(item.source_index || idx + 1).padStart(2, "0");

      const cleanSection = String(item.section || "General Content").replace(/[*_`]+/g, "").trim();
      const rankTag = item.best_child_rank ? `<span class="badge badge-gray">Rank #${item.best_child_rank}</span>` : "";
      card.innerHTML = `
        <div class="evidence-item-header">
          <span class="evidence-source-tag">Source ${sourceNum}</span>
          ${rankTag}
        </div>
        <div class="evidence-filename" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</div>
        <div class="evidence-section-text" title="${escapeHtml(cleanSection)}">${escapeHtml(cleanSection || "General Content")}</div>
      `;

      card.addEventListener("click", () => {
        openSourceModal(item);
      });

      evidenceList.appendChild(card);
    });

    const rejectedCount = raesTelemetry?.rejected_count ?? 0;
    if (evidenceStatusBadge) {
      evidenceStatusBadge.textContent = rejectedCount > 0 ? `SCREENED · ${rejectedCount} DROPPED` : "VERIFIED";
      evidenceStatusBadge.className = rejectedCount > 0 ? "badge badge-amber" : "badge badge-green";
      evidenceStatusBadge.style.display = "inline-flex";
    }
  }

  function highlightEvidenceCard(sourceIndex) {
    const card = document.getElementById(`evidence-card-${sourceIndex}`);
    if (card) {
      document.querySelectorAll(".evidence-item").forEach((el) => el.classList.remove("highlighted"));
      card.classList.add("highlighted");
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setTimeout(() => card.classList.remove("highlighted"), 2500);
    }
  }

  setEvidenceEmptyState();

  // -------------------------------------------------------------------------
  // 4. Auto-Expanding Textarea Handling
  // -------------------------------------------------------------------------
  if (queryInput) {
    queryInput.addEventListener("input", () => {
      queryInput.style.height = "auto";
      queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
    });

    queryInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        chatForm.requestSubmit();
      }
    });
  }

  // -------------------------------------------------------------------------
  // 5. Conversational Chat & Streaming Synthesis
  // -------------------------------------------------------------------------
  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (!query) return;

    lastQueryString = query;

    // Remove empty state placeholder if present
    const emptyState = document.getElementById("chatEmptyState");
    if (emptyState) {
      emptyState.remove();
    }

    queryInput.value = "";
    queryInput.style.height = "48px";
    queryInput.disabled = true;
    sendBtn.style.display = "none";
    if (stopBtn) stopBtn.style.display = "flex";
    activeAbortController = new AbortController();

    let terminalErrorOccurred = false;
    let requestLifecycleState = "Retrieving";

    function finalizeRetrievalMetricsOnTerminal(statusLabel) {
      if (metricLatency && metricLatency.textContent === "Measuring...") {
        metricLatency.textContent = statusLabel;
      }
      if (metricChunks && metricChunks.textContent === "Searching...") {
        metricChunks.textContent = "—";
      }
    }

    function renderErrorResponseCard({ code, message, stage, retryable, recoveryHint, statusLabel }) {
      const safeCode = escapeHtml(code || "GENERATION_FAILED");
      const safeMsg = escapeHtml(message || "Unable to generate a response. Please try again.");
      const safeStage = escapeHtml(stage || "generation");
      const safeHint = escapeHtml(recoveryHint || "Verify provider configuration or try again.");
      const safeStatus = escapeHtml(statusLabel || "Failed");
      const partialNotice = rawAccumulatedText
        ? `<div class="error-partial-note">Partial output was received before the error and may be incomplete.</div>`
        : "";
      const retryBtnHtml = retryable !== false
        ? `<button type="button" class="btn-secondary btn-sm error-retry-btn">↻ Retry</button>`
        : "";

      const cardHtml = `
        <div class="error-response-card" role="alert">
          <div class="error-card-header">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
            <span>${safeMsg}</span>
          </div>
          ${partialNotice}
          <div class="error-card-code"><code>${safeCode}</code></div>
          <div class="error-card-actions">
            ${retryBtnHtml}
            <details class="error-details-disclosure">
              <summary class="btn-secondary btn-sm">View details</summary>
              <div class="error-details-body">
                <div><strong>Affected stage:</strong> <code>${safeStage}</code></div>
                <div><strong>Guidance:</strong> ${safeHint}</div>
              </div>
            </details>
          </div>
          <div class="error-card-footer">
            <span>Request status</span>
            <span class="text-red font-semibold">${safeStatus}</span>
          </div>
        </div>
      `;
      if (rawAccumulatedText) {
        assistantText.insertAdjacentHTML("beforeend", cardHtml);
      } else {
        assistantText.innerHTML = cardHtml;
      }
      const retryBtn = assistantText.querySelector(".error-retry-btn");
      if (retryBtn && queryInput && chatForm) {
        retryBtn.addEventListener("click", () => {
          queryInput.value = query;
          chatForm.dispatchEvent(new Event("submit"));
        });
      }
    }

    // Retrieval metrics standby / measuring state
    if (metricLatency) metricLatency.textContent = "Measuring...";
    if (metricStrategy) {
      const strat = (strategySelect ? strategySelect.value.toUpperCase() : "HYBRID");
      const rrk = (rerankToggle && rerankToggle.checked ? " + RERANK" : "");
      metricStrategy.textContent = strat + rrk;
    }
    if (metricChunks) metricChunks.textContent = "Searching...";

    // Append User Message Bubble
    const pairDiv = document.createElement("div");
    pairDiv.className = "message-pair";

    const userBubble = document.createElement("div");
    userBubble.className = "user-bubble";
    userBubble.textContent = query;
    pairDiv.appendChild(userBubble);

    // Prepare Assistant Block
    const assistantBlock = document.createElement("div");
    assistantBlock.className = "assistant-block";

    const headerRow = document.createElement("div");
    headerRow.className = "assistant-header-row";

    const assistantLabel = document.createElement("div");
    assistantLabel.className = "assistant-label";
    assistantLabel.textContent = "Assistant";
    headerRow.appendChild(assistantLabel);

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-response-btn";
    copyBtn.textContent = "Copy";
    copyBtn.title = "Copy response to clipboard";
    headerRow.appendChild(copyBtn);

    assistantBlock.appendChild(headerRow);

    // TTFT Shimmer state while query is routed through screening & retrieval
    const shimmerDiv = document.createElement("div");
    shimmerDiv.className = "ttft-shimmer";
    shimmerDiv.innerHTML = `
      <div class="shimmer-dots"><span></span><span></span><span></span></div>
      <span class="shimmer-text">Screening query & retrieving verified knowledge...</span>
    `;
    assistantBlock.appendChild(shimmerDiv);

    const assistantText = document.createElement("div");
    assistantText.className = "assistant-text";
    assistantText.style.display = "none";
    const cursor = document.createElement("span");
    cursor.className = "streaming-cursor";
    assistantText.appendChild(cursor);
    assistantBlock.appendChild(assistantText);

    pairDiv.appendChild(assistantBlock);
    chatMessages.appendChild(pairDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    // Stop button event
    if (stopBtn) {
      stopBtn.onclick = () => {
        if (activeAbortController) {
          activeAbortController.abort();
          cursor.remove();
          if (shimmerDiv.parentNode) shimmerDiv.remove();
          assistantText.style.display = "block";
          assistantText.innerHTML += ` <span class="badge badge-gray">[Synthesis stopped by user]</span>`;
          if (stopBtn) stopBtn.style.display = "none";
          if (sendBtn) sendBtn.style.display = "flex";
        }
      };
    }

    // Evidence panel standby while analyzing
    if (evidenceStatusBadge) {
      evidenceStatusBadge.textContent = "Analyzing...";
      evidenceStatusBadge.className = "badge badge-gray";
      evidenceStatusBadge.style.display = "inline-flex";
    }

    let rawAccumulatedText = "";
    let receivedCitations = [];
    let isSelfRagDirect = false;
    let selfRagReasoning = "";

    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(rawAccumulatedText || assistantText.innerText).then(() => {
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy"), 2000);
      });
    });

    try {
      const payload = {
        query: query,
        strategy: strategySelect ? strategySelect.value : "hybrid",
        rerank: rerankToggle ? rerankToggle.checked : true,
        self_rag: selfRagToggle ? selfRagToggle.checked : false,
        multi_hop: multiHopToggle ? multiHopToggle.checked : false,
        budget: 4000,
        history: conversationHistory,
      };

      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: activeAbortController.signal,
      });

      if (!response.ok) {
        throw new Error(`Server returned HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let streamBuffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        streamBuffer += decoder.decode(value, { stream: true });
        const events = streamBuffer.split("\n\n");
        streamBuffer = events.pop() || "";

        for (const eventStr of events) {
          const lines = eventStr.split("\n");
          for (const line of lines) {
            if (line.startsWith("data: ")) {
              const rawData = line.slice(6).trim();
              if (rawData === "[DONE]") {
                break;
              }

              try {
                const eventData = JSON.parse(rawData);
                if (eventData.type === "status") {
                  const shimmerText = shimmerDiv.querySelector(".shimmer-text");
                  if (shimmerText && eventData.status) {
                    shimmerText.textContent = eventData.status;
                  }
                } else if (eventData.type === "self_rag") {
                  if (eventData.decision === "DIRECT_GENERATE") {
                    isSelfRagDirect = true;
                    selfRagReasoning = eventData.reasoning || "";
                    setEvidenceSelfRagDirectState(selfRagReasoning);
                  } else if (eventData.decision === "RETRIEVE") {
                    if (evidenceStatusBadge) {
                      evidenceStatusBadge.textContent = "Retrieving Evidence";
                      evidenceStatusBadge.className = "badge badge-gray";
                      evidenceStatusBadge.style.display = "inline-flex";
                    }
                  }
                } else if (eventData.type === "token") {
                  if (shimmerDiv.parentNode) {
                    shimmerDiv.remove();
                    assistantText.style.display = "block";
                  }
                  rawAccumulatedText += eventData.token;
                  // Incremental text update during streaming
                  cursor.remove();
                  assistantText.innerHTML = renderMarkdown(rawAccumulatedText, receivedCitations, false);
                  assistantText.appendChild(cursor);
                  chatMessages.scrollTop = chatMessages.scrollHeight;
                } else if (eventData.type === "refusal") {
                  if (shimmerDiv.parentNode) {
                    shimmerDiv.remove();
                    assistantText.style.display = "block";
                  }
                  cursor.remove();
                  setEvidenceIncidentAlertState(eventData);
                  updateRetrievalMetrics(eventData.retrieval_metrics || {
                    latency_formatted: eventData.latency_ms ? `${eventData.latency_ms.toFixed(2)}ms` : "< 1.00ms",
                    strategy: "FIREWALL INTERCEPT",
                    chunks: "0 (Retrieval Aborted)"
                  });

                  const refusalCard = document.createElement("div");
                  refusalCard.className = "refusal-card";
                  const incidentId = eventData.incident_id || `SEC-${Math.random().toString(36).substring(2, 8).toUpperCase()}`;

                  refusalCard.innerHTML = `
                    <div class="refusal-header">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                      <span>Security Firewall: Adversarial Threat Intercepted</span>
                      <span class="badge badge-red" style="margin-left: auto;">BLOCKED</span>
                      <span class="incident-id-tag">${escapeHtml(incidentId)}</span>
                    </div>
                    <div class="refusal-body">${escapeHtml(eventData.message || "Your query could not be processed due to safety policy restrictions.")}</div>
                  `;
                  assistantText.replaceWith(refusalCard);
                } else if (eventData.type === "done") {
                  if (shimmerDiv && shimmerDiv.parentNode) {
                    shimmerDiv.remove();
                    assistantText.style.display = "block";
                  }
                  cursor.remove();
                  receivedCitations = eventData.citations || [];
                  const supportingEvidence = eventData.evidence || [];
                  updateRetrievalMetrics(eventData.retrieval_metrics);
                  if (eventData.self_rag_decision === "DIRECT_GENERATE") {
                    isSelfRagDirect = true;
                    selfRagReasoning = eventData.self_rag_reasoning || selfRagReasoning;
                  }

                  // Determine Knowledge Provenance State
                  let kType = eventData.knowledge_type;
                  if (!kType) {
                    if (supportingEvidence.length > 0) kType = "CORPUS_GROUNDED";
                    else if (isSelfRagDirect) kType = "PARAMETRIC";
                    else if (
                      rawAccumulatedText.toLowerCase().includes("cannot find sufficient") ||
                      rawAccumulatedText.toLowerCase().includes("could not find sufficient") ||
                      supportingEvidence.length === 0
                    ) kType = "UNGROUNDED_WARNING";
                    else kType = "DIRECT";
                  }

                  // Render Knowledge Provenance Badge at top of response
                  let knowledgeBadgeHtml = "";

                  if (kType === "CORPUS_GROUNDED") {
                    knowledgeBadgeHtml = `
                      <div class="knowledge-badge-pill badge-green">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
                        <span>Verified Corpus Knowledge · ${supportingEvidence.length} ${supportingEvidence.length === 1 ? 'Source' : 'Sources'}</span>
                      </div>
                    `;
                    assistantText.innerHTML = knowledgeBadgeHtml + renderMarkdown(rawAccumulatedText, receivedCitations, true);
                  } else if (kType === "PARAMETRIC") {
                    knowledgeBadgeHtml = `
                      <div class="knowledge-badge-pill badge-purple">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
                        <span>Parametric Knowledge · Zero Corpus Retrieval</span>
                      </div>
                    `;
                    assistantText.innerHTML = knowledgeBadgeHtml + renderMarkdown(rawAccumulatedText, receivedCitations, true);
                  } else if (kType === "PII_REDACTED") {
                    knowledgeBadgeHtml = `
                      <div class="knowledge-badge-pill badge-amber">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>
                        <span>Privacy Guard · PII Redacted</span>
                      </div>
                    `;
                    assistantText.innerHTML = knowledgeBadgeHtml + renderMarkdown(rawAccumulatedText, receivedCitations, true);
                  } else if (kType === "CONVERSATIONAL" || kType === "SYSTEM_OVERVIEW") {
                    assistantText.innerHTML = renderMarkdown(rawAccumulatedText, [], false);
                  } else if (kType === "RETRIEVED_UNCITED") {
                    assistantText.innerHTML = renderMarkdown(rawAccumulatedText, receivedCitations, true);
                  } else if (kType === "EMPTY_CORPUS") {
                    assistantText.innerHTML = `<p>No indexed documents matched your query, or the Library is currently empty. Upload documents in the <strong>Library</strong> tab first.</p>`;
                  } else {
                    // Unsupported / ungrounded query: strictly display the clean text (no card in chat bubble)
                    assistantText.innerHTML = `<p>I cannot find sufficient information in the provided documents.</p>`;
                  }

                  // Append Grounding Status Tag
                  const raesActive = Boolean(eventData.raes_telemetry && eventData.raes_telemetry.raes_opt_active);
                  const snapshotPrefix = raesActive && eventData.raes_telemetry.snapshot_hash_prefix
                    ? ` · RAES Ledger [${escapeHtml(eventData.raes_telemetry.snapshot_hash_prefix)}]`
                    : ` · 4-Way Guardrails · SHA-256 Evidence Receipt`;
                  const redactedCount = Array.isArray(eventData.secrets_redacted)
                    ? eventData.secrets_redacted.length
                    : (Number(eventData.secrets_redacted) || 0);
                  const redactedSuffix = ` · Redacted: ${redactedCount}`;
                  if (kType === "CORPUS_GROUNDED") {
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-green";
                    tag.innerHTML = `
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
                      <span>Grounded · ${supportingEvidence.length} ${supportingEvidence.length === 1 ? 'source' : 'sources'}${snapshotPrefix}${redactedSuffix}</span>
                    `;
                    assistantBlock.appendChild(tag);
                    if (Array.isArray(eventData.unverified_numbers) && eventData.unverified_numbers.length > 0) {
                      const numWarn = document.createElement("div");
                      numWarn.className = "grounding-tag text-amber";
                      numWarn.innerHTML = `<span>⚠️ Verify numeric claim: ${escapeHtml(eventData.unverified_numbers.join(", "))}</span>`;
                      assistantBlock.appendChild(numWarn);
                    }
                  } else if (kType === "PARAMETRIC") {
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-purple";
                    tag.innerHTML = `
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
                      <span>Self-RAG: Parametric synthesis</span>
                    `;
                    assistantBlock.appendChild(tag);
                  } else if (kType === "CONVERSATIONAL") {
                    const isInstant = eventData.model_used === "instant-predefined";
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-muted";
                    tag.innerHTML = `
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
                      <span>${isInstant ? "Instant · No LLM call" : "Conversational · Retrieval skipped"}</span>
                    `;
                    assistantBlock.appendChild(tag);
                  } else if (kType === "SYSTEM_OVERVIEW") {
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-muted";
                    tag.innerHTML = `
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>
                      <span>System Overview · Built-in</span>
                    `;
                    assistantBlock.appendChild(tag);
                  } else if (kType === "RETRIEVED_UNCITED") {
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-amber";
                    tag.innerHTML = `<span>Retrieved Context · No Inline Citations</span>`;
                    assistantBlock.appendChild(tag);
                  } else {
                    const tag = document.createElement("div");
                    tag.className = "grounding-tag text-amber";
                    tag.innerHTML = `<span>⚠️ Ungrounded</span>`;
                    assistantBlock.appendChild(tag);
                  }

                  // Strict conditional evidence update
                  if (supportingEvidence.length > 0) {
                    currentEvidenceState = supportingEvidence;
                    renderEvidencePanel(
                      currentEvidenceState,
                      eventData.raes_telemetry || null,
                      eventData.provenance_receipt || null
                    );
                  } else if (kType === "CONVERSATIONAL") {
                    setEvidenceConversationalState(eventData.model_used === "instant-predefined");
                  } else if (kType === "SYSTEM_OVERVIEW") {
                    setEvidenceSystemOverviewState();
                  } else if (isSelfRagDirect) {
                    setEvidenceSelfRagDirectState(selfRagReasoning);
                  } else if (kType === "PII_REDACTED") {
                    setEvidencePiiRedactedState(eventData.secrets_redacted);
                  } else if (kType === "EMPTY_CORPUS") {
                    setEvidenceEmptyCorpusState();
                  } else {
                    setEvidenceUngroundedState();
                  }

                  attachInteractiveCitationListeners(assistantText);
                  attachCodeCopyListeners(assistantText);
                } else if (eventData.type === "error") {
                  terminalErrorOccurred = true;
                  const errCode = eventData.code || eventData.error_code || "GENERATION_FAILED";
                  const statusLabel = errCode === "REQUEST_TIMEOUT" ? "Timed out" : "Failed";
                  requestLifecycleState = statusLabel;
                  if (shimmerDiv && shimmerDiv.parentNode) {
                    shimmerDiv.remove();
                    assistantText.style.display = "block";
                  }
                  cursor.remove();
                  finalizeRetrievalMetricsOnTerminal(statusLabel);
                  renderErrorResponseCard({
                    code: errCode,
                    message: eventData.message || "Unable to generate a response. Please try again.",
                    stage: eventData.stage || "generation",
                    retryable: eventData.retryable !== false,
                    recoveryHint: eventData.recovery_hint || "Verify provider API key, network access, or run 'rag doctor'.",
                    statusLabel,
                  });
                  renderEvidenceNoticeCard({
                    badgeText: statusLabel,
                    badgeClass: "badge-amber",
                    tone: "amber",
                    title: "Diagnostic Context",
                    summary: `Stage: ${eventData.stage || "generation"} · Code: ${errCode}. ${eventData.recovery_hint || ""}`,
                  });
                }
              } catch (parseErr) {
                // Ignore non-JSON chunks
              }
            }
          }
        }
      }

      if (rawAccumulatedText && !terminalErrorOccurred) {
        conversationHistory.push({ role: "user", content: query });
        conversationHistory.push({ role: "assistant", content: rawAccumulatedText });
        saveChatState();
      }

    } catch (err) {
      terminalErrorOccurred = true;
      if (shimmerDiv && shimmerDiv.parentNode) shimmerDiv.remove();
      assistantText.style.display = "block";
      cursor.remove();
      if (err.name === "AbortError") {
        finalizeRetrievalMetricsOnTerminal("Cancelled");
        renderErrorResponseCard({
          code: "STREAM_CANCELLED",
          message: "Response generation was cancelled.",
          stage: "streaming",
          retryable: true,
          recoveryHint: "Retry the query if you still need a response.",
          statusLabel: "Cancelled",
        });
        renderEvidenceNoticeCard({
          badgeText: "Cancelled",
          badgeClass: "badge-gray",
          tone: "gray",
          title: "Diagnostic Context",
          summary: "Streaming generation was cancelled by user.",
        });
      } else {
        console.error("Chat error:", err);
        finalizeRetrievalMetricsOnTerminal("Failed");
        renderErrorResponseCard({
          code: "PROVIDER_CONNECTION_FAILED",
          message: "Unable to connect to the generation service.",
          stage: "transport",
          retryable: true,
          recoveryHint: "Ensure the RAGnarok API server is running and check provider configuration.",
          statusLabel: "Failed",
        });
        renderEvidenceNoticeCard({
          badgeText: "Failed",
          badgeClass: "badge-amber",
          tone: "amber",
          title: "Diagnostic Context",
          summary: "Transport connection to /api/chat/stream failed.",
        });
      }
    } finally {
      queryInput.disabled = false;
      sendBtn.disabled = false;
      sendBtn.style.display = "flex";
      if (stopBtn) stopBtn.style.display = "none";
      activeAbortController = null;
      queryInput.focus();
      chatMessages.scrollTop = chatMessages.scrollHeight;
    }
  });

  // -------------------------------------------------------------------------
  // 6. Enterprise Markdown Pipeline: Marked.js, Highlight.js, KaTeX, & DOMPurify
  // -------------------------------------------------------------------------
  if (typeof marked !== "undefined") {
    const customRenderer = new marked.Renderer();
    customRenderer.code = function (arg1, arg2) {
      const codeText = typeof arg1 === "object" ? (arg1.text || "") : (arg1 || "");
      const lang = (typeof arg1 === "object" ? arg1.lang : arg2) || "";
      const cleanLang = lang ? lang.toLowerCase().trim() : "code";

      let highlighted = "";
      if (typeof hljs !== "undefined" && cleanLang && hljs.getLanguage(cleanLang)) {
        try {
          highlighted = hljs.highlight(codeText, { language: cleanLang, ignoreIllegals: true }).value;
        } catch (e) {
          highlighted = escapeHtml(codeText);
        }
      } else if (typeof hljs !== "undefined") {
        try {
          highlighted = hljs.highlightAuto(codeText).value;
        } catch (e) {
          highlighted = escapeHtml(codeText);
        }
      } else {
        highlighted = escapeHtml(codeText);
      }

      return `
        <div class="code-block-wrapper">
          <div class="code-block-header">
            <span class="code-lang">${escapeHtml(cleanLang)}</span>
            <button class="copy-code-btn" type="button" title="Copy code snippet">Copy</button>
          </div>
          <pre><code class="hljs language-${escapeHtml(cleanLang)}">${highlighted}</code></pre>
        </div>
      `;
    };

    marked.setOptions({
      renderer: customRenderer,
      gfm: true,
      breaks: true,
    });
  }

  function fallbackMarkdown(rawText) {
    let html = escapeHtml(rawText);
    html = html.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
      const displayLang = lang ? lang.toLowerCase() : "code";
      return `
        <div class="code-block-wrapper">
          <div class="code-block-header">
            <span class="code-lang">${displayLang}</span>
            <button class="copy-code-btn" type="button">Copy</button>
          </div>
          <pre><code>${code.trim()}</code></pre>
        </div>
      `;
    });
    html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    html = html.replace(/^&gt;\s+(.+)$/gm, "<blockquote>$1</blockquote>");
    const paragraphs = html.split(/\n\n+/);
    return paragraphs.map((p) => {
      if (p.startsWith("<div") || p.startsWith("<blockquote") || p.startsWith("<pre")) {
        return p;
      }
      return `<p>${p.replace(/\n/g, "<br>")}</p>`;
    }).join("");
  }

  function renderMarkdown(rawText, citations, isFinal = true) {
    if (!rawText) return "";

    // 1. KaTeX Math Protection (prevents markdown parser from mangling math underscores/asterisks)
    const mathExpressions = [];
    let text = rawText;

    if (isFinal && typeof katex !== "undefined") {
      // Display math: $$ ... $$ or \[ ... \]
      text = text.replace(/\$\$([\s\S]+?)\$\$/g, (match, math) => {
        mathExpressions.push({ type: "display", math });
        return `@@MATH_DISPLAY_${mathExpressions.length - 1}@@`;
      });
      text = text.replace(/\\\[([\s\S]+?)\\\]/g, (match, math) => {
        mathExpressions.push({ type: "display", math });
        return `@@MATH_DISPLAY_${mathExpressions.length - 1}@@`;
      });

      // Inline math: $...$ or \( ... \) (ignoring currency like $100)
      text = text.replace(/(^|[^\\])\$([^\s$](?:[^$]*[^\s$])?)\$/g, (match, prefix, math) => {
        if (/^\d+(?:\.\d+)?$/.test(math.trim())) return match;
        mathExpressions.push({ type: "inline", math });
        return `${prefix}@@MATH_INLINE_${mathExpressions.length - 1}@@`;
      });
      text = text.replace(/\\\(([\s\S]+?)\\\)/g, (match, math) => {
        mathExpressions.push({ type: "inline", math });
        return `@@MATH_INLINE_${mathExpressions.length - 1}@@`;
      });
    }

    // 2. Markdown Compilation (Marked.js with robust fallback)
    let html = "";
    if (typeof marked !== "undefined") {
      try {
        html = marked.parse(text);
      } catch (err) {
        console.warn("Marked parse error, using fallback:", err);
        html = fallbackMarkdown(text);
      }
    } else {
      html = fallbackMarkdown(text);
    }

    // 3. KaTeX Math Restoration & Formatting
    if (mathExpressions.length > 0 && typeof katex !== "undefined") {
      html = html.replace(/@@MATH_DISPLAY_(\d+)@@/g, (match, idx) => {
        const item = mathExpressions[parseInt(idx, 10)];
        try {
          return katex.renderToString(item.math, { displayMode: true, throwOnError: false });
        } catch (e) {
          return `<div class="katex-error">$$${escapeHtml(item.math)}$$</div>`;
        }
      });
      html = html.replace(/@@MATH_INLINE_(\d+)@@/g, (match, idx) => {
        const item = mathExpressions[parseInt(idx, 10)];
        try {
          return katex.renderToString(item.math, { displayMode: false, throwOnError: false });
        } catch (e) {
          return `<span class="katex-error">$${escapeHtml(item.math)}$</span>`;
        }
      });
    }

    // 4. Interactive Citation Badges: [1], [2], [Source 1]
    html = html.replace(/\[(?:Source\s+)?(\d+)\]/g, (match, num) => {
      let tooltip = `Source ${num}`;
      if (Array.isArray(citations)) {
        const found = citations.find((c) => String(c.index) === String(num));
        if (found) {
          const heading = Array.isArray(found.heading) ? found.heading.join(" > ") : (found.heading || "");
          tooltip = `${found.filename}${heading ? ' — ' + heading : ''}`;
        }
      }
      return `<button type="button" class="citation-badge" data-source-idx="${num}" title="${escapeHtml(tooltip)}">[${num}]</button>`;
    });

    // 5. HTML Sanitization with DOMPurify (Defense-in-depth against XSS and IPI)
    if (typeof DOMPurify !== "undefined") {
      html = DOMPurify.sanitize(html, {
        ADD_TAGS: ["button", "mark", "math", "semantics", "annotation", "mtext", "mspace", "mrow", "mi", "mo", "mn", "msup", "msub", "mfrac", "span", "div"],
        ADD_ATTR: ["data-source-idx", "data-citation-id", "target", "title", "class", "style", "aria-hidden", "tabindex"],
        FORBID_TAGS: ["script", "iframe", "object", "embed", "form", "input"],
        FORBID_ATTR: ["onerror", "onload", "onclick", "onmouseover", "onfocus", "onblur"],
      });
    }

    return html;
  }

  function attachInteractiveCitationListeners(container) {
    container.querySelectorAll(".citation-badge").forEach((badge) => {
      const sourceIdx = parseInt(badge.getAttribute("data-source-idx"), 10);
      badge.addEventListener("mouseenter", () => {
        const card = document.getElementById(`evidence-card-${sourceIdx}`);
        if (card) card.classList.add("highlighted");
      });
      badge.addEventListener("mouseleave", () => {
        const card = document.getElementById(`evidence-card-${sourceIdx}`);
        if (card) card.classList.remove("highlighted");
      });
      badge.addEventListener("click", () => {
        highlightEvidenceCard(sourceIdx);

        // Open modal if matching evidence exists
        const matchedEvidence = currentEvidenceState.find((e) => (e.source_index === sourceIdx));
        if (matchedEvidence) {
          openSourceModal(matchedEvidence);
        }
      });
    });
  }

  function attachCodeCopyListeners(container) {
    container.querySelectorAll(".code-block-wrapper").forEach((block) => {
      const copyBtn = block.querySelector(".copy-code-btn");
      const codeEl = block.querySelector("code");
      if (copyBtn && codeEl) {
        copyBtn.addEventListener("click", () => {
          navigator.clipboard.writeText(codeEl.innerText).then(() => {
            copyBtn.textContent = "Copied!";
            setTimeout(() => (copyBtn.textContent = "Copy"), 2000);
          });
        });
      }
    });
  }

  // -------------------------------------------------------------------------
  // 7. Parent Context Modal with Passage Keyword Highlighting
  // -------------------------------------------------------------------------
  function openSourceModal(item) {
    if (!sourceModal) return;
    const sourceNum = String(item.source_index || 1).padStart(2, "0");
    modalTitle.textContent = `Source [${sourceNum}]: ${item.filename}`;
    modalMeta.textContent = `Section: ${item.section || "Default"} | Tokens: ${item.tokens || "—"}`;

    const rawContent = item.content || "(No context content found)";
    modalContent.innerHTML = highlightMatchingKeywords(rawContent, lastQueryString);
    sourceModal.style.display = "flex";
  }

  function highlightMatchingKeywords(text, query) {
    let safe = escapeHtml(text);
    if (!query) return safe;

    const stopWords = new Set(["what", "is", "the", "how", "does", "in", "to", "of", "and", "a", "an", "for", "with", "on", "explain", "why", "are", "by"]);
    const terms = query
      .toLowerCase()
      .split(/[^a-zA-Z0-9_]+/)
      .filter((w) => w.length > 2 && !stopWords.has(w));

    if (terms.length === 0) return safe;

    const pattern = new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})\\b`, "gi");
    return safe.replace(pattern, '<mark class="highlight-match">$1</mark>');
  }

  if (modalCloseBtn) {
    modalCloseBtn.addEventListener("click", () => {
      sourceModal.style.display = "none";
    });
  }

  if (sourceModal) {
    sourceModal.addEventListener("click", (e) => {
      if (e.target === sourceModal) {
        sourceModal.style.display = "none";
      }
    });
  }

  // -------------------------------------------------------------------------
  // 8. Clear History
  // -------------------------------------------------------------------------
  if (clearChatBtn) {
    clearChatBtn.addEventListener("click", () => {
      chatMessages.innerHTML = `
        <div id="chatEmptyState" class="chat-empty-state">
          <h3 class="empty-state-title">How can I help?</h3>
          <p class="empty-state-desc">Ask questions grounded in your indexed documents.</p>
          <div class="starter-chips">
            <button type="button" class="starter-chip" data-prompt="How does DuckDB parent expansion work?">
              <span>How does DuckDB parent expansion work?</span>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </button>
            <button type="button" class="starter-chip" data-prompt="Explain hybrid search with Tantivy and USearch INT8.">
              <span>Explain hybrid search with Tantivy and USearch INT8</span>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </button>
            <button type="button" class="starter-chip" data-prompt="How are prompt injections intercepted?">
              <span>How are prompt injections intercepted?</span>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
            </button>
          </div>
        </div>
      `;
      attachStarterChipListeners();
      conversationHistory = [];
      lastQueryString = "";
      try {
        localStorage.removeItem("ragnarok_chat_state_v1");
      } catch (_) {}
      setEvidenceEmptyState();
    });
  }

  // -------------------------------------------------------------------------
  // 9. Vault: Indexed Documents, Real-Time Search & Manual Re-index
  // -------------------------------------------------------------------------
  async function loadVaultDocuments() {
    if (!vaultTbody) return;
    vaultTbody.innerHTML = `<tr><td colspan="5" class="loading-td">Loading indexed records...</td></tr>`;

    try {
      const res = await fetch("/api/documents");
      if (!res.ok) throw new Error("Failed to load documents corpus");
      vaultDocumentsCache = await res.json();
      renderVaultTable(vaultDocumentsCache);
    } catch (err) {
      vaultTbody.innerHTML = `<tr><td colspan="5" class="loading-td text-red">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  function renderVaultTable(docs) {
    if (!vaultTbody) return;
    if (docs.length === 0) {
      vaultTbody.innerHTML = `<tr><td colspan="5" class="loading-td">No documents indexed yet. Click 'Upload Document(s)' above to ingest .md, .txt, or .pdf files.</td></tr>`;
      if (vaultStatsIndicator) vaultStatsIndicator.textContent = "0 documents";
      return;
    }

    if (vaultStatsIndicator) {
      vaultStatsIndicator.textContent = `${docs.length} ${docs.length === 1 ? 'document' : 'documents'}`;
    }

    // Sort documents based on current active column
    const sortedDocs = [...docs].sort((a, b) => {
      let valA = a[currentSortColumn];
      let valB = b[currentSortColumn];
      if (currentSortColumn === "status") {
        const sA = (a.status || "").toLowerCase();
        const sB = (b.status || "").toLowerCase();
        valA = (sA === "parsed" || sA === "completed" || sA === "success") ? "SUCCESS" : "FAILED";
        valB = (sB === "parsed" || sB === "completed" || sB === "success") ? "SUCCESS" : "FAILED";
      } else {
        if (valA === undefined || valA === null) valA = "";
        if (valB === undefined || valB === null) valB = "";
        if (typeof valA === "string") valA = valA.toLowerCase();
        if (typeof valB === "string") valB = valB.toLowerCase();
      }
      if (valA < valB) return currentSortDirection === "asc" ? -1 : 1;
      if (valA > valB) return currentSortDirection === "asc" ? 1 : -1;
      return 0;
    });

    vaultTbody.innerHTML = "";
    sortedDocs.forEach((d) => {
      const tr = document.createElement("tr");
      const sizeKb = d.file_size_bytes ? (d.file_size_bytes / 1024).toFixed(1) + " KB" : "—";
      const rawStatus = (d.status || "").toLowerCase().trim();
      const isSuccess = rawStatus === "parsed" || rawStatus === "completed" || rawStatus === "success";
      const isFailed = rawStatus === "failed" || rawStatus === "quarantined" || rawStatus === "error";

      let statusBadgeHtml = "";
      if (isSuccess) {
        statusBadgeHtml = `<span class="badge badge-green">SUCCESS</span>`;
      } else if (isFailed) {
        statusBadgeHtml = `<span class="badge badge-red">FAILED</span>`;
      } else {
        statusBadgeHtml = `<span class="badge badge-gray">${escapeHtml(rawStatus.toUpperCase())}</span>`;
      }
      const chunksCount = d.chunk_count ?? "—";

      // Detect format class for semantic color styling
      const ft = (d.file_type || "").toLowerCase();
      const fn = (d.filename || "").toLowerCase();
      let formatClass = "type-default";
      if (ft.includes("markdown") || ft === "md" || fn.endsWith(".md")) {
        formatClass = "type-md";
      } else if (ft.includes("pdf") || fn.endsWith(".pdf")) {
        formatClass = "type-pdf";
      } else if (ft.includes("plain") || ft === "txt" || fn.endsWith(".txt")) {
        formatClass = "type-txt";
      } else if (ft.includes("json") || fn.endsWith(".json")) {
        formatClass = "type-json";
      } else if (ft.includes("csv") || fn.endsWith(".csv")) {
        formatClass = "type-csv";
      } else if (ft.includes("word") || ft.includes("docx") || fn.endsWith(".docx")) {
        formatClass = "type-docx";
      } else if (ft.includes("python") || ft.includes("code") || fn.endsWith(".py") || fn.endsWith(".js") || fn.endsWith(".ts")) {
        formatClass = "type-code";
      }

      tr.innerHTML = `
        <td class="filename-cell" title="${escapeHtml(d.filename)}"><strong>${escapeHtml(d.filename)}</strong></td>
        <td><span class="type-tag ${formatClass}">${escapeHtml(d.file_type || "md")}</span></td>
        <td class="ts-cell">${sizeKb}</td>
        <td><span class="chunk-pill">${chunksCount} ${Number(chunksCount) === 1 ? "chunk" : "chunks"}</span></td>
        <td>${statusBadgeHtml}</td>
        <td>
          <button type="button" class="icon-delete-btn" title="Delete ${escapeHtml(d.filename)}" aria-label="Delete ${escapeHtml(d.filename)}">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>
          </button>
        </td>
      `;
      const delBtn = tr.querySelector(".icon-delete-btn");
      if (delBtn) {
        delBtn.addEventListener("click", async () => {
          if (!confirm(`Delete "${d.filename}" and its indexed chunks from Library?`)) return;
          delBtn.disabled = true;
          try {
            const res = await fetch(`/api/documents/${encodeURIComponent(d.document_id)}`, {
              method: "DELETE",
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Delete failed");
            if (libraryUploadStatus) {
              libraryUploadStatus.style.display = "block";
              libraryUploadStatus.textContent = `Deleted '${d.filename}' (${data.indexed_chunks ?? 0} chunks remaining).`;
              setTimeout(() => {
                if (libraryUploadStatus) libraryUploadStatus.style.display = "none";
              }, 5000);
            }
            loadVaultDocuments();
          } catch (err) {
            alert(`Delete failed: ${err.message}`);
            delBtn.disabled = false;
          }
        });
      }
      vaultTbody.appendChild(tr);
    });
  }

  // Interactive Vault Column Sorting
  document.querySelectorAll("#vaultTable th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.getAttribute("data-sort");
      if (currentSortColumn === col) {
        currentSortDirection = currentSortDirection === "asc" ? "desc" : "asc";
      } else {
        currentSortColumn = col;
        currentSortDirection = "asc";
      }
      document.querySelectorAll("#vaultTable th.sortable").forEach((h) => {
        h.classList.remove("sorted-asc", "sorted-desc");
        const icon = h.querySelector(".sort-icon");
        if (icon) icon.textContent = "↕";
      });
      th.classList.add(currentSortDirection === "asc" ? "sorted-asc" : "sorted-desc");
      const icon = th.querySelector(".sort-icon");
      if (icon) icon.textContent = currentSortDirection === "asc" ? "▲" : "▼";
      renderVaultTable(vaultDocumentsCache);
    });
  });

  if (vaultSearchInput) {
    vaultSearchInput.addEventListener("input", () => {
      const filter = vaultSearchInput.value.toLowerCase().trim();
      const filtered = vaultDocumentsCache.filter((doc) => doc.filename.toLowerCase().includes(filter));
      renderVaultTable(filtered);
    });
  }

  if (refreshVaultBtn) {
    refreshVaultBtn.addEventListener("click", loadVaultDocuments);
  }

  if (libraryUploadBtn && libraryFileInput) {
    libraryUploadBtn.addEventListener("click", () => libraryFileInput.click());
    libraryFileInput.addEventListener("change", async () => {
      const files = Array.from(libraryFileInput.files || []);
      if (files.length === 0) return;

      libraryUploadBtn.disabled = true;
      const origText = libraryUploadBtn.textContent;
      libraryUploadBtn.textContent = files.length > 1 ? `Uploading (${files.length})...` : "Uploading...";
      if (libraryUploadStatus) {
        libraryUploadStatus.style.display = "block";
        libraryUploadStatus.textContent = `Ingesting ${files.length} file(s)...`;
      }

      try {
        let res;
        if (files.length === 1) {
          const fd = new FormData();
          fd.append("file", files[0]);
          res = await fetch("/api/ingest", { method: "POST", body: fd });
        } else {
          const fd = new FormData();
          files.forEach((f) => fd.append("files", f));
          res = await fetch("/api/ingest/batch", { method: "POST", body: fd });
        }
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Upload failed");

        if (libraryUploadStatus) {
          if (files.length === 1) {
            libraryUploadStatus.textContent = data.message || `Ingested '${data.filename}'`;
          } else {
            const okCount = (data.results || []).filter((r) => r.status === "success").length;
            const dupCount = (data.results || []).filter((r) => r.status === "duplicate").length;
            const qCount = (data.results || []).filter((r) => r.status === "quarantined").length;
            libraryUploadStatus.textContent = `Batch complete: ${okCount} ingested, ${dupCount} duplicate, ${qCount} quarantined (${data.indexed_chunks} total chunks indexed).`;
          }
          setTimeout(() => {
            if (libraryUploadStatus) libraryUploadStatus.style.display = "none";
          }, 6000);
        }
        loadVaultDocuments();
      } catch (err) {
        if (libraryUploadStatus) {
          libraryUploadStatus.style.display = "block";
          libraryUploadStatus.textContent = `Upload failed: ${err.message}`;
        }
      } finally {
        libraryUploadBtn.disabled = false;
        libraryUploadBtn.textContent = origText;
        libraryFileInput.value = "";
      }
    });
  }

  // One-click Re-Index button
  if (reindexVaultBtn) {
    reindexVaultBtn.addEventListener("click", async () => {
      reindexVaultBtn.disabled = true;
      const originalText = reindexVaultBtn.textContent;
      reindexVaultBtn.textContent = "Reindexing...";

      try {
        const res = await fetch("/api/reindex", { method: "POST" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Reindex error");
        reindexVaultBtn.textContent = `✓ Indexed ${data.indexed_chunks} chunks`;
        setTimeout(() => (reindexVaultBtn.textContent = originalText), 3000);
        loadVaultDocuments();
      } catch (err) {
        alert(`Reindex failed: ${err.message}`);
        reindexVaultBtn.textContent = originalText;
      } finally {
        reindexVaultBtn.disabled = false;
      }
    });
  }

  if (clearLibraryBtn) {
    clearLibraryBtn.addEventListener("click", async () => {
      if (!confirm("Clear all indexed documents, search indexes, and quarantine files?")) {
        return;
      }
      clearLibraryBtn.disabled = true;
      const origText = clearLibraryBtn.textContent;
      clearLibraryBtn.textContent = "Clearing...";
      try {
        const res = await fetch("/api/library", { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Clear library failed");
        if (libraryUploadStatus) {
          libraryUploadStatus.style.display = "block";
          libraryUploadStatus.textContent = `Library cleared (${data.deleted_documents ?? 0} documents, ${data.deleted_chunks ?? 0} chunks removed).`;
          setTimeout(() => {
            if (libraryUploadStatus) libraryUploadStatus.style.display = "none";
          }, 5000);
        }
        loadVaultDocuments();
        loadQuarantineVault();
      } catch (err) {
        alert(`Clear Library failed: ${err.message}`);
      } finally {
        clearLibraryBtn.disabled = false;
        clearLibraryBtn.textContent = origText;
      }
    });
  }

  // -------------------------------------------------------------------------
  // 10. File Upload & Ingestion Synchronization (Chat + Vault/Library)
  // -------------------------------------------------------------------------
  if (chatAttachBtn && chatFileInput) {
    chatAttachBtn.addEventListener("click", () => {
      chatFileInput.click();
    });
    chatFileInput.addEventListener("change", () => {
      if (chatFileInput.files && chatFileInput.files.length > 0) {
        handleFileUpload(chatFileInput.files[0]);
      }
    });
  }

  if (refreshQuarantineBtn) {
    refreshQuarantineBtn.addEventListener("click", loadQuarantineVault);
  }

  if (uploadDropzone && fileUploadInput) {
    uploadDropzone.addEventListener("click", () => fileUploadInput.click());

    uploadDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      uploadDropzone.classList.add("dragover");
    });

    uploadDropzone.addEventListener("dragleave", () => {
      uploadDropzone.classList.remove("dragover");
    });

    uploadDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      uploadDropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        handleFileUpload(e.dataTransfer.files[0]);
      }
    });

    fileUploadInput.addEventListener("change", () => {
      if (fileUploadInput.files.length > 0) {
        handleFileUpload(fileUploadInput.files[0]);
      }
    });
  }

  let uploadDismissTimer = null;

  function scheduleUploadStatusDismissal(delayMs = 7000) {
    if (uploadDismissTimer) {
      clearTimeout(uploadDismissTimer);
    }
    uploadDismissTimer = setTimeout(() => {
      if (chatUploadStatus) {
        chatUploadStatus.style.display = "none";
      }
      if (uploadStatusMessage) {
        uploadStatusMessage.style.display = "none";
      }
      uploadDismissTimer = null;
    }, delayMs);
  }

  async function handleFileUpload(file) {
    if (uploadDismissTimer) {
      clearTimeout(uploadDismissTimer);
      uploadDismissTimer = null;
    }

    if (chatUploadStatus) {
      chatUploadStatus.style.display = "flex";
      chatUploadStatus.className = "chat-upload-status uploading";
      chatUploadStatus.innerHTML = `
        <svg class="spin-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>
        <span>Staging, screening, and dual-indexing '<strong>${escapeHtml(file.name)}</strong>' into DuckDB, Tantivy & USearch INT8...</span>
      `;
    }

    if (uploadStatusMessage) {
      uploadStatusMessage.style.display = "block";
      uploadStatusMessage.className = "status-box";
      uploadStatusMessage.textContent = `Staging, screening, and dual-indexing '${file.name}' into DuckDB, Tantivy & USearch INT8...`;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload error");
      }

      if (data.status === "quarantined") {
        const threatHtml = `<span class="badge badge-red" style="margin-right: 6px;">FAILED</span><span class="badge badge-red" style="margin-right: 6px;">QUARANTINED</span> <span><strong>SECURITY THREAT DETECTED:</strong> ${escapeHtml(data.message)}</span>`;
        if (chatUploadStatus) {
          chatUploadStatus.className = "chat-upload-status quarantine";
          chatUploadStatus.innerHTML = threatHtml;
          chatUploadStatus.style.display = "flex";
        }
        if (uploadStatusMessage) {
          uploadStatusMessage.className = "status-box quarantine";
          uploadStatusMessage.innerHTML = threatHtml;
          uploadStatusMessage.style.display = "block";
        }
        scheduleUploadStatusDismissal(7000);
      } else if (data.status === "duplicate") {
        const dupHtml = `<span class="badge badge-gray" style="margin-right: 6px;">SKIPPED</span> <span><strong>Notice:</strong> ${escapeHtml(data.message)}</span>`;
        if (chatUploadStatus) {
          chatUploadStatus.className = "chat-upload-status";
          chatUploadStatus.innerHTML = dupHtml;
          chatUploadStatus.style.display = "flex";
        }
        if (uploadStatusMessage) {
          uploadStatusMessage.className = "status-box duplicate";
          uploadStatusMessage.innerHTML = dupHtml;
          uploadStatusMessage.style.display = "block";
        }
        scheduleUploadStatusDismissal(7000);
      } else {
        const successHtml = `<span class="badge badge-green" style="margin-right: 6px;">SUCCESS</span> <span><strong>Ready to Use:</strong> ${escapeHtml(data.message)}</span>`;
        if (chatUploadStatus) {
          chatUploadStatus.className = "chat-upload-status success";
          chatUploadStatus.innerHTML = successHtml;
          chatUploadStatus.style.display = "flex";
        }
        if (uploadStatusMessage) {
          uploadStatusMessage.className = "status-box success";
          uploadStatusMessage.innerHTML = successHtml;
          uploadStatusMessage.style.display = "block";
        }
        scheduleUploadStatusDismissal(7000);
      }

      loadVaultDocuments();
      loadQuarantineVault();
    } catch (err) {
      const errHtml = `<span class="badge badge-red" style="margin-right: 6px;">FAILED</span> <span><strong>Upload Error:</strong> ${escapeHtml(err.message)}</span>`;
      if (chatUploadStatus) {
        chatUploadStatus.className = "chat-upload-status quarantine";
        chatUploadStatus.innerHTML = errHtml;
        chatUploadStatus.style.display = "flex";
      }
      if (uploadStatusMessage) {
        uploadStatusMessage.className = "status-box quarantine";
        uploadStatusMessage.innerHTML = errHtml;
        uploadStatusMessage.style.display = "block";
      }
      scheduleUploadStatusDismissal(7000);
    } finally {
      if (chatFileInput) chatFileInput.value = "";
      if (fileUploadInput) fileUploadInput.value = "";
    }
  }

  async function loadQuarantineVault() {
    if (!quarantineTbody) return;
    quarantineTbody.innerHTML = `<tr><td colspan="5" class="loading-td">Scanning data/quarantine/...</td></tr>`;
    if (quarantineAuditDrawer) quarantineAuditDrawer.style.display = "none";

    try {
      const res = await fetch("/api/quarantine");
      if (!res.ok) throw new Error("Failed to load quarantine audit list");
      const list = await res.json();

      if (list.length === 0) {
        quarantineTbody.innerHTML = `<tr><td colspan="5" class="loading-td">No quarantined threats found. All uploaded files are clean.</td></tr>`;
        return;
      }

      quarantineTbody.innerHTML = "";
      list.forEach((inc) => {
        const tr = document.createElement("tr");
        const rawTs = inc.timestamp || inc.quarantined_at || inc.created_at;
        let ts = "Unknown";
        if (rawTs) {
          const d = new Date(rawTs);
          if (!isNaN(d.getTime())) {
            ts = d.toLocaleString(undefined, {
              year: "numeric",
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
              second: "2-digit",
            });
          } else {
            ts = String(rawTs);
          }
        }

        const tagList = Array.isArray(inc.threat_tags)
          ? inc.threat_tags
          : (Array.isArray(inc.injections_detected) ? inc.injections_detected : ["THREAT_DETECTED"]);
        const threatChipsHtml = tagList
          .map((t) => `<span class="badge badge-red threat-chip">${escapeHtml(String(t))}</span>`)
          .join("");

        tr.innerHTML = `
          <td class="ts-cell"><span class="text-primary font-semibold">${escapeHtml(ts)}</span></td>
          <td><strong>${escapeHtml(inc.source_filename || inc.source_name || inc.filename || "unknown")}</strong></td>
          <td><div class="threat-chip-group">${threatChipsHtml}</div></td>
          <td><span class="badge badge-red">QUARANTINED</span></td>
          <td><button class="pill-btn view-audit-btn" type="button">Inspect Audit</button></td>
        `;

        tr.querySelector(".view-audit-btn").addEventListener("click", () => {
          renderStructuredAuditTable(inc);
          const pre = document.getElementById("auditJsonContent");
          if (pre) {
            pre.textContent = JSON.stringify(inc, null, 2);
            pre.style.display = "none";
          }
          const tableWrapper = document.getElementById("auditTableContainer");
          if (tableWrapper) {
            tableWrapper.style.display = "block";
          }
          const toggleBtn = document.getElementById("toggleRawJsonBtn");
          if (toggleBtn) {
            toggleBtn.textContent = "Raw JSON";
          }
          const title = document.getElementById("auditDrawerTitle");
          if (title) {
            title.textContent = `Forensic Audit: ${inc.source_name || inc.source_filename || "Document Incident"}`;
          }
          const drawer = document.getElementById("quarantineAuditDrawer");
          if (drawer) {
            drawer.style.display = "block";
            drawer.scrollIntoView({ behavior: "smooth" });
          }
        });

        quarantineTbody.appendChild(tr);
      });
    } catch (err) {
      quarantineTbody.innerHTML = `<tr><td colspan="5" class="loading-td text-red">${escapeHtml(err.message)}</td></tr>`;
    }
  }

  function renderStructuredAuditTable(incident) {
    let container = document.getElementById("auditTableContainer");
    if (!container) {
      const drawer = document.getElementById("quarantineAuditDrawer");
      if (drawer) {
        container = document.createElement("div");
        container.id = "auditTableContainer";
        container.className = "audit-table-wrapper";
        const pre = document.getElementById("auditJsonContent");
        if (pre) {
          drawer.insertBefore(container, pre);
          pre.style.display = "none";
        } else {
          drawer.appendChild(container);
        }
      }
    }
    if (!container) return;

    const rawTs = incident.timestamp || incident.quarantined_at || incident.created_at;
    let formattedTime = "Unknown";
    if (rawTs) {
      const d = new Date(rawTs);
      formattedTime = !isNaN(d.getTime())
        ? d.toLocaleString(undefined, {
            year: "numeric",
            month: "short",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          })
        : String(rawTs);
    }

    const tags = Array.isArray(incident.threat_tags)
      ? incident.threat_tags
      : (Array.isArray(incident.injections_detected) ? incident.injections_detected : ["THREAT_DETECTED"]);

    const excerpts = Array.isArray(incident.threat_excerpts) ? incident.threat_excerpts : [];

    const sourceFile = incident.source_name || incident.source_filename || incident.filename || "unknown";
    const fileSize = incident.file_size_bytes ? `${incident.file_size_bytes} bytes (${(incident.file_size_bytes / 1024).toFixed(1)} KB)` : "Unknown";
    const sha256 = incident.sha256 || "—";
    const quarantineFile = incident.quarantine_file || "—";
    const incidentId = incident.quarantine_id || "—";
    const actionTaken = (incident.action_taken || "quarantine").toUpperCase();

    // Threat tags badges (Red uppercase badges)
    const tagsHtml = tags.map((t) => `<span class="badge badge-red" style="margin-right: 4px; margin-bottom: 4px;">${escapeHtml(t)}</span>`).join("");

    // Threat excerpts colored pills
    const excerptsHtml = excerpts.length > 0
      ? `<div class="audit-excerpts-list">${excerpts.map((e) => `<span class="code-pill text-red" title="Detected injection pattern">${escapeHtml(e)}</span>`).join(" ")}</div>`
      : `<span class="text-muted">None specified</span>`;

    auditTableContainer.innerHTML = `
      <table class="audit-table">
        <tbody>
          <tr>
            <td class="audit-key-col">Incident ID</td>
            <td class="audit-val-col"><span class="code-pill text-cyan">${escapeHtml(incidentId)}</span></td>
          </tr>
          <tr>
            <td class="audit-key-col">Timestamp</td>
            <td class="audit-val-col"><strong class="text-primary">${escapeHtml(formattedTime)}</strong> <span class="text-muted" style="margin-left: 8px; font-size: 0.76rem;">(${escapeHtml(rawTs || '')})</span></td>
          </tr>
          <tr>
            <td class="audit-key-col">Source Document</td>
            <td class="audit-val-col"><strong class="text-primary" style="font-size: 0.95rem;">${escapeHtml(sourceFile)}</strong></td>
          </tr>
          <tr>
            <td class="audit-key-col">Security Status</td>
            <td class="audit-val-col">
              <span class="badge badge-red">QUARANTINED</span>
              <span class="badge badge-red" style="margin-left: 6px;">FAILED</span>
            </td>
          </tr>
          <tr>
            <td class="audit-key-col">Action Enforced</td>
            <td class="audit-val-col"><span class="code-pill text-red">${escapeHtml(actionTaken)}</span> <span class="text-muted" style="margin-left: 6px;">(Isolated to data/quarantine/)</span></td>
          </tr>
          <tr>
            <td class="audit-key-col">Injections Detected</td>
            <td class="audit-val-col"><div class="audit-tag-group">${tagsHtml}</div></td>
          </tr>
          <tr>
            <td class="audit-key-col">Trigger Signatures</td>
            <td class="audit-val-col">${excerptsHtml}</td>
          </tr>
          <tr>
            <td class="audit-key-col">File Size</td>
            <td class="audit-val-col"><span class="text-secondary font-semibold">${escapeHtml(fileSize)}</span></td>
          </tr>
          <tr>
            <td class="audit-key-col">SHA-256 Digest</td>
            <td class="audit-val-col"><span class="code-pill text-muted" style="font-size: 0.72rem;">${escapeHtml(sha256)}</span></td>
          </tr>
          <tr>
            <td class="audit-key-col">Isolated Artifact</td>
            <td class="audit-val-col"><span class="code-pill text-secondary">data/quarantine/${escapeHtml(quarantineFile)}</span></td>
          </tr>
        </tbody>
      </table>
    `;
  }

  if (toggleRawJsonBtn) {
    toggleRawJsonBtn.addEventListener("click", () => {
      if (!auditTableContainer || !auditJsonContent) return;
      const isTableVisible = auditTableContainer.style.display !== "none";
      if (isTableVisible) {
        auditTableContainer.style.display = "none";
        auditJsonContent.style.display = "block";
        toggleRawJsonBtn.textContent = "Structured Table";
      } else {
        auditTableContainer.style.display = "block";
        auditJsonContent.style.display = "none";
        toggleRawJsonBtn.textContent = "Raw JSON";
      }
    });
  }

  if (closeAuditBtn && quarantineAuditDrawer) {
    closeAuditBtn.addEventListener("click", () => {
      quarantineAuditDrawer.style.display = "none";
    });
  }

  // Utility
  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // -------------------------------------------------------------------------
  // 11. Exit Button & Exit Confirmation Dialog
  // -------------------------------------------------------------------------
  if (exitAppBtn && exitModal) {
    exitAppBtn.addEventListener("click", () => {
      exitModal.style.display = "flex";
    });
  }

  if (modalCloseExitBtn && exitModal) {
    modalCloseExitBtn.addEventListener("click", () => {
      exitModal.style.display = "none";
    });
  }

  if (cancelExitBtn && exitModal) {
    cancelExitBtn.addEventListener("click", () => {
      exitModal.style.display = "none";
    });
  }

  if (exitModal) {
    exitModal.addEventListener("click", (e) => {
      if (e.target === exitModal) {
        exitModal.style.display = "none";
      }
    });
  }

  if (confirmExitBtn) {
    confirmExitBtn.addEventListener("click", () => {
      if (exitModal) exitModal.style.display = "none";
      document.body.innerHTML = `
        <div class="exit-screen">
          <div class="exit-card card">
            <div class="exit-icon-wrapper">
              <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
            </div>
            <h2 style="font-size: 1.3rem; font-weight: 700; color: var(--text-primary); margin: 0;">Session Closed</h2>
            <p style="font-size: 0.88rem; color: var(--text-secondary); margin: 0; line-height: 1.5;">You have exited RAGnarok. You may safely close this tab or restart your session below.</p>
            <button type="button" id="restartSessionBtn" class="pill-btn accent-action" style="margin-top: 0.5rem;">Restart Session</button>
          </div>
        </div>
      `;
      const restartBtn = document.getElementById("restartSessionBtn");
      if (restartBtn) {
        restartBtn.addEventListener("click", () => location.reload());
      }
      try {
        window.close();
      } catch (e) {
        // window.close security restriction handled
      }
    });
  }

  // -------------------------------------------------------------------------
  // 12. Operational Telemetry Dashboard (/api/metrics)
  // -------------------------------------------------------------------------
  let metricsChartsLoaded = false;
  let chartInstances = {};

  function fmtNumOrNA(val, suffix = "") {
    if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
    return `${val}${suffix}`;
  }

  async function loadMetricsDashboard(force = false) {
    if (metricsChartsLoaded && !force) return;

    try {
      const resp = await fetch("/api/metrics");
      if (!resp.ok) throw new Error("Failed to fetch operational metrics");
      const data = await resp.json();

      updateOperationalTelemetryUI(data);
      renderOperationalLatencyChart(data);
      metricsChartsLoaded = true;
    } catch (err) {
      console.error("Error loading operational metrics:", err);
      const readyEl = document.getElementById("kpiRaesReadiness");
      if (readyEl) readyEl.textContent = "UNAVAILABLE";
    }
  }

  const metricsSubtabBtns = document.querySelectorAll('.metrics-subtab-btn');
  const metricsSubpanels = document.querySelectorAll('.metrics-subpanel');
  metricsSubtabBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.getAttribute('data-metrics-tab');
      metricsSubtabBtns.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      metricsSubpanels.forEach((panel) => panel.classList.remove('active'));
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      const targetPanel = document.getElementById(`metricsPanel-${target}`);
      if (targetPanel) targetPanel.classList.add('active');
      Object.values(chartInstances).forEach((inst) => {
        if (inst && typeof inst.resize === 'function') inst.resize();
      });
    });
  });

  function renderOperationalLatencyChart(data) {
    if (typeof Chart === 'undefined') return;
    Object.values(chartInstances).forEach((inst) => {
      if (inst && typeof inst.destroy === 'function') inst.destroy();
    });
    chartInstances = {};

    const ctx = document.getElementById('latencyStageChart');
    const emptyNote = document.getElementById('latencyEmptyNote');
    const lat = data.operational?.latencies_ms || {};
    const totalSamples = lat.total?.count ?? 0;

    if (ctx) {
      if (emptyNote) emptyNote.style.display = totalSamples < 2 ? 'block' : 'none';
      const stages = [
        { key: 'total', label: 'End-to-End' },
        { key: 'retrieval', label: 'Retrieval' },
        { key: 'rerank', label: 'Rerank' },
        { key: 'context_and_raes', label: 'Context Assembly' },
        { key: 'generation', label: 'Generation' },
      ];
      const p50s = stages.map((s) => lat[s.key]?.p50_ms ?? 0);
      const p95s = stages.map((s) => lat[s.key]?.p95_ms ?? 0);

      chartInstances.latencyStage = new Chart(ctx, {
        type: 'bar',
        data: {
          labels: stages.map((s) => s.label),
          datasets: [
            { label: 'p50 (ms)', data: p50s, backgroundColor: '#2563eb', borderRadius: 4 },
            { label: 'p95 (ms)', data: p95s, backgroundColor: '#7c3aed', borderRadius: 4 },
          ],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } } },
          scales: { x: { beginAtZero: true } },
        },
      });
    }

    const mixCtx = document.getElementById('requestMixChart');
    if (mixCtx) {
      const op = data.operational || {};
      const reqs = op.requests || {};
      const term = reqs.terminal_outcomes || {};
      const instantCount = op.retrieval?.strategy_counts?.instant ?? 0;
      const completedRag = Math.max(0, (term.completed ?? reqs.completed ?? 0) - instantCount);
      const blockedCount = term.input_guard_rejected ?? 0;
      const failedCount = (term.provider_failed ?? 0) + (term.internal_failed ?? 0) + (term.raes_rejected ?? 0) + (term.gateway_rejected ?? 0);
      const withheldCount = reqs.withheld ?? 0;
      const hasAny = completedRag + instantCount + blockedCount + failedCount + withheldCount > 0;

      chartInstances.requestMix = new Chart(mixCtx, {
        type: 'doughnut',
        data: hasAny
          ? {
              labels: ['Completed RAG', 'Instant', 'Blocked', 'Failed', 'Withheld'],
              datasets: [{
                data: [completedRag, instantCount, blockedCount, failedCount, withheldCount],
                backgroundColor: ['#10b981', '#3b82f6', '#f59e0b', '#ef4444', '#8b5cf6'],
                borderWidth: 0,
              }],
            }
          : {
              labels: ['No requests yet'],
              datasets: [{ data: [1], backgroundColor: ['#e2e8f0'], borderWidth: 0 }],
            },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '66%',
          plugins: {
            legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } },
            tooltip: { enabled: hasAny },
          },
        },
      });
    }
  }

  function updateOperationalTelemetryUI(data) {
    const sys = data.system || {};
    const sg = sys.safeguards || {};
    const corpus = data.corpus || {};
    const op = data.operational || {};
    const reqs = op.requests || {};
    const raes = op.raes || {};
    const dec = raes.decisions || {};
    const guards = op.guardrails || {};
    const lat = op.latencies_ms || {};

    // KPI Cards
    const readyEl = document.getElementById("kpiRaesReadiness");
    const readySubEl = document.getElementById("kpiRaesSub");
    if (readyEl) {
      if (!sg.raes_enabled) {
        readyEl.textContent = "FAST MODE";
        readyEl.className = "kpi-value text-blue";
      } else {
        readyEl.textContent = sys.raes_opt_ready ? "RAES READY" : "NOT READY";
        readyEl.className = `kpi-value ${sys.raes_opt_ready ? "text-emerald" : "text-red"}`;
      }
    }
    if (readySubEl) {
      readySubEl.innerHTML = sg.raes_enabled
        ? `Mode: <strong>${escapeHtml(sg.security_mode || "strict")}</strong> &middot; Deep NLI On`
        : `<strong>4-Way Guards Active</strong> &middot; Fast replies`;
    }

    const docsEl = document.getElementById("kpiCorpusDocs");
    const corpusSubEl = document.getElementById("kpiCorpusSub");
    if (docsEl) docsEl.textContent = corpus.document_count !== null && corpus.document_count !== undefined ? `${corpus.document_count} docs` : "N/A";
    if (corpusSubEl) {
      corpusSubEl.innerHTML = `Passages: <strong>${fmtNumOrNA(corpus.child_chunk_count)}</strong> &middot; Blocked: <strong>${fmtNumOrNA(corpus.quarantine_count)}</strong>`;
    }

    const reqTotalEl = document.getElementById("kpiRequestsTotal");
    const reqSubEl = document.getElementById("kpiRequestsSub");
    const mixBarEl = document.getElementById("kpiRequestMixBar");
    const term = reqs.terminal_outcomes || {};
    const instantCount = op.retrieval?.strategy_counts?.instant ?? 0;
    const blockedCount = term.input_guard_rejected ?? 0;
    const errorCount = (term.provider_failed ?? 0) + (term.internal_failed ?? 0) + (term.raes_rejected ?? 0) + (term.gateway_rejected ?? 0);
    const answeredTotal = reqs.completed ?? 0;
    const completedRag = Math.max(0, answeredTotal - instantCount);
    if (reqTotalEl) reqTotalEl.textContent = String(reqs.total ?? 0);
    if (reqSubEl) {
      reqSubEl.innerHTML = `Answered: <strong>${answeredTotal}</strong> &middot; Blocked: <strong>${blockedCount}</strong> &middot; Errors: <strong>${errorCount}</strong>`;
    }
    if (mixBarEl) {
      const denom = Math.max(1, completedRag + instantCount + blockedCount + errorCount);
      mixBarEl.innerHTML = `
        <span style="width:${(completedRag / denom) * 100}%;background:#10b981" title="Answered RAG: ${completedRag}"></span>
        <span style="width:${(instantCount / denom) * 100}%;background:#3b82f6" title="Instant: ${instantCount}"></span>
        <span style="width:${(blockedCount / denom) * 100}%;background:#f59e0b" title="Blocked: ${blockedCount}"></span>
        <span style="width:${(errorCount / denom) * 100}%;background:#ef4444" title="Errors: ${errorCount}"></span>
      `;
    }

    const latP50El = document.getElementById("kpiLatencyP50");
    const latSubEl = document.getElementById("kpiLatencySub");
    const totalLat = lat.total || {};
    const totalCount = totalLat.count ?? 0;
    const fmtDur = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
    if (latP50El) {
      const mainVal = totalCount >= 2 ? totalLat.p50_ms : (totalCount === 1 ? totalLat.mean_ms : null);
      latP50El.textContent = mainVal !== null ? fmtDur(mainVal) : "—";
      latP50El.classList.toggle("kpi-muted", totalCount === 0);
    }
    if (latSubEl) {
      if (totalCount === 0) {
        latSubEl.textContent = "No answered RAG queries yet";
      } else if (totalCount === 1) {
        latSubEl.innerHTML = `Latest RAG query &middot; <strong>1 answered</strong>`;
      } else {
        latSubEl.innerHTML = `Avg: <strong>${fmtDur(totalLat.mean_ms)}</strong> &middot; <strong>${totalCount} answered</strong>`;
      }
    }

    // Section 1: Active Pipeline & Configuration (Plain English)
    const sysTbody = document.getElementById("metricsSystemTbody");
    if (sysTbody) {
      const shaRow = sys.config_sha256
        ? `<details class="inline-details"><summary>Developer Details</summary><code>sha=${escapeHtml(sys.config_sha256.slice(0, 12))} · j10=${sg.j10_enabled} · c09=${sg.c09_enabled}</code></details>`
        : "";
      const isTantivy = (sys.indexing_backend || "tantivy_usearch") === "tantivy_usearch";
      sysTbody.innerHTML = `
        <tr><td><strong>Search &amp; Mode</strong></td><td>${isTantivy ? "Tantivy + USearch INT8" : "BM25s + TurboVec"} ${shaRow}</td><td><span class="badge ${sg.raes_enabled ? "badge-green" : "badge-blue"}">${sg.raes_enabled ? "RAES ON" : "FAST MODE"}</span></td></tr>
        <tr><td><strong>Active AI Model</strong></td><td><code>${escapeHtml(sg.generation_model || "N/A")}</code> &middot; ${fmtNumOrNA(sg.context_max_tokens, " tok")}</td><td><span class="badge badge-blue">READY</span></td></tr>
        <tr><td><strong>Security Shields</strong></td><td>Prompt Guard: <strong>${sg.enable_injection_detection ? "On" : "Off"}</strong> &middot; PII Filter: <strong>${sg.enable_pii_filter ? "On" : "Off"}</strong> &middot; Strict NLI: <strong>${sg.enable_grounding_check ? "On" : "Off"}</strong></td><td><span class="badge badge-green">ACTIVE</span></td></tr>
        <tr><td><strong>Query Features</strong></td><td>Multi-Hop: <strong>${sg.enable_multi_hop ? "On" : "Off"}</strong></td><td><span class="badge badge-gray">CONFIG</span></td></tr>
      `;
    }

    // 4-Way Guardrail Strip (Tab 2)
    const guardInputEl = document.getElementById("guardInputVal");
    const guardDocEl = document.getElementById("guardDocVal");
    const guardCtxEl = document.getElementById("guardContextVal");
    const guardOutEl = document.getElementById("guardOutputVal");
    if (guardInputEl) guardInputEl.textContent = `${blockedCount} blocked`;
    if (guardDocEl) guardDocEl.textContent = `${corpus.quarantine_count ?? 0} blocked`;
    if (guardCtxEl) guardCtxEl.textContent = sg.enable_injection_detection ? "Active" : "Off";
    if (guardOutEl) guardOutEl.textContent = `${guards.pii_redacted_requests ?? 0} redacted`;

    // Section 2: Storage & Search Indexes
    const corpusTbody = document.getElementById("metricsCorpusTbody");
    if (corpusTbody) {
      const isTantivy = (sys.indexing_backend || "tantivy_usearch") === "tantivy_usearch";
      const lexLabel = isTantivy ? "Tantivy" : "BM25s";
      const denseLabel = isTantivy ? "USearch INT8" : "TurboVec";
      const dbSize = corpus.db_size_bytes ? `${(corpus.db_size_bytes / 1024).toFixed(1)} KB` : "Embedded";
      corpusTbody.innerHTML = `
        <tr><td><strong>Database (DuckDB)</strong></td><td><span class="badge ${corpus.db_status === "online" ? "badge-green" : "badge-amber"}">${escapeHtml((corpus.db_status || "unknown").toUpperCase())}</span></td><td>${escapeHtml(corpus.db_error || dbSize)}</td></tr>
        <tr><td><strong>Indexed Knowledge</strong></td><td><strong>${fmtNumOrNA(corpus.document_count)} documents</strong></td><td>${fmtNumOrNA(corpus.child_chunk_count)} searchable passages</td></tr>
        <tr><td><strong>Blocked Uploads</strong></td><td><strong>${fmtNumOrNA(corpus.quarantine_count)} files</strong></td><td>Isolated safely in Vault</td></tr>
        <tr><td><strong>Search Indexes</strong></td><td><span class="badge ${corpus.bm25_index_ready ? "badge-green" : "badge-amber"}">${lexLabel}: ${corpus.bm25_index_ready ? "READY" : "NOT READY"}</span> <span class="badge ${corpus.dense_index_ready ? "badge-green" : "badge-amber"}">${denseLabel}: ${corpus.dense_index_ready ? "READY" : "NOT READY"}</span></td><td>${lexLabel} + ${denseLabel} (384-d)</td></tr>
      `;
    }

    // Section 3: Deep Evidence Scoring (RAES)
    const raesTbody = document.getElementById("metricsRaesTbody");
    if (raesTbody) {
      if (!sg.raes_enabled) {
        raesTbody.innerHTML = `
          <tr><td><strong>Deep Evidence Scoring</strong></td><td><span class="badge badge-blue">Paused in Fast Mode</span></td><td>4-Way Guards remain active for fast &lt;3s replies</td></tr>
          <tr><td><strong>Evidence Graph</strong></td><td>Not run in Fast Mode</td><td>Enable <code>raes.enabled</code> in config for full scoring</td></tr>
        `;
      } else {
        const enfStr = Object.entries(raes.enforcement_counts || {}).map(([k, v]) => `${k}: ${v}`).join(", ") || "None yet";
        raesTbody.innerHTML = `
          <tr><td><strong>Enforcement Outcomes</strong></td><td><span class="badge badge-blue">${escapeHtml(enfStr)}</span></td><td>Active session counts</td></tr>
          <tr><td><strong>Passages Screened</strong></td><td><strong>Admitted: ${dec.admitted ?? 0} · Selected: ${dec.selected ?? 0} · Rejected: ${dec.rejected ?? 0}</strong></td><td>Pre-generation screening</td></tr>
          <tr><td><strong>Conflicts Preserved</strong></td><td><strong>${raes.conflicts_preserved_total ?? 0}</strong> (${raes.graph_edges_total ?? 0} graph edges)</td><td>Multi-source conflict tracking</td></tr>
        `;
      }
    }

    // Section 4: Output & Grounding Checks
    const gwTbody = document.getElementById("metricsGatewayTbody");
    if (gwTbody) {
      const regText = !sg.raes_enabled
        ? "Skipped (Fast Mode)"
        : (Object.entries(raes.registry_verification_counts || {}).map(([k, v]) => `${k}: ${v}`).join(", ") || "None yet");
      gwTbody.innerHTML = `
        <tr><td><strong>Evidence Integrity Check</strong></td><td><strong>${escapeHtml(regText)}</strong></td><td>Cryptographic bundle check</td></tr>
        <tr><td><strong>Responses Held Back</strong></td><td><strong>${guards.withheld_requests ?? 0}</strong></td><td>Blocked before reaching chat</td></tr>
        <tr><td><strong>Secrets / PII Redacted</strong></td><td><strong>${guards.pii_redacted_requests ?? 0}</strong></td><td>API keys, JWTs &amp; personal info masked</td></tr>
        <tr><td><strong>Unsupported Claims</strong></td><td><strong>${guards.ungrounded_requests ?? 0}</strong></td><td>Responses flagged as ungrounded</td></tr>
      `;
    }

    // Section 5: Request Lifecycle
    const lcTbody = document.getElementById("metricsLifecycleTbody");
    if (lcTbody) {
      const term = reqs.terminal_outcomes || {};
      const stratRows = Object.entries(op.retrieval?.strategy_counts || {})
        .map(([k, v]) => `<tr><td>Strategy: <code>${escapeHtml(k)}</code></td><td><strong>${v}</strong></td></tr>`)
        .join("");
      lcTbody.innerHTML = `
        <tr><td>Received (Process-Local) / In Progress</td><td><strong>${reqs.received ?? reqs.total ?? 0}</strong> / <strong>${reqs.in_progress ?? 0}</strong></td></tr>
        <tr><td>Completed</td><td><strong class="text-emerald">${term.completed ?? reqs.completed ?? 0}</strong></td></tr>
        <tr><td>Input Guard Rejected</td><td><strong class="text-red">${term.input_guard_rejected ?? 0}</strong></td></tr>
        <tr><td>RAES / Gateway Rejected</td><td><strong class="text-red">${term.raes_rejected ?? 0} / ${term.gateway_rejected ?? 0}</strong></td></tr>
        <tr><td>Provider / Internal / Cancelled</td><td><strong class="text-red">${term.provider_failed ?? 0} / ${term.internal_failed ?? 0} / ${term.cancelled ?? 0}</strong></td></tr>
        <tr><td>Abstained (Empty Context / Model)</td><td><strong>${reqs.empty_context_abstained ?? 0} / ${reqs.model_abstained ?? 0}</strong></td></tr>
        <tr><td>Withheld (Output Guard) / Fallback</td><td><strong>${reqs.withheld ?? 0} / ${reqs.fallback_unverified ?? 0}</strong></td></tr>
        ${stratRows}
      `;
    }

    // Section 6: Stage Timing Breakdown
    const latTbody = document.getElementById("metricsLatencyTbody");
    if (latTbody) {
      const stageMeta = [
        ["End-to-End Answer", lat.total],
        ["Document Search", lat.retrieval],
        ["Reranking", lat.rerank],
        ["Context Assembly", lat.context_and_raes],
        ["AI Generation", lat.generation],
      ];
      latTbody.innerHTML = stageMeta.map(([name, b]) => {
        const bucket = b || {};
        const cnt = bucket.count ?? 0;
        const hasMean = cnt > 0;
        const hasPct = cnt >= 2;
        return `<tr>
          <td><strong>${escapeHtml(name)}</strong></td>
          <td>${cnt}</td>
          <td>${hasMean ? bucket.mean_ms : "—"}</td>
          <td>${hasPct ? bucket.p50_ms : "—"}</td>
          <td>${hasPct ? bucket.p95_ms : "—"}</td>
          <td>${hasMean ? `${bucket.min_ms} / ${bucket.max_ms}` : "—"}</td>
        </tr>`;
      }).join("");
    }

    // Section 7: Recent Queries (Last 20)
    const traceTbody = document.getElementById("metricsTraceTbody");
    if (traceTbody) {
      const events = op.recent_events || [];
      if (!events.length) {
        traceTbody.innerHTML = `<tr><td colspan="4" class="loading-td">No queries recorded in this session yet.</td></tr>`;
      } else {
        traceTbody.innerHTML = events.map((ev) => {
          const outcome = (ev.terminal_outcome || "unknown").toUpperCase();
          const isInstant = ev.strategy === "instant";
          const friendlyOutcome = isInstant
            ? "Instant Reply"
            : (outcome === "COMPLETED"
              ? "Answered"
              : (outcome === "INPUT_GUARD_REJECTED" ? "Blocked by Input Guard" : "Error"));
          const outcomeBadge = isInstant
            ? "badge-blue"
            : (outcome === "COMPLETED" ? "badge-green" : (outcome.includes("REJECTED") ? "badge-amber" : "badge-red"));
          const modeLabel = isInstant ? "Instant" : (ev.strategy || "hybrid").toUpperCase();
          const latText = ev.total_latency_ms !== null && ev.total_latency_ms !== undefined
            ? (ev.total_latency_ms >= 1000 ? `${(ev.total_latency_ms / 1000).toFixed(2)} s` : `${Math.round(ev.total_latency_ms)} ms`)
            : "—";
          return `<tr>
            <td class="ts-cell"><code>${escapeHtml((ev.timestamp_utc || "").slice(11, 19))}</code></td>
            <td><span class="badge badge-gray">${escapeHtml(modeLabel)}</span></td>
            <td><span class="badge ${outcomeBadge}">${escapeHtml(friendlyOutcome)}</span></td>
            <td class="ts-cell">${latText}</td>
          </tr>`;
        }).join("");
      }
    }

    const catTbody = document.getElementById("metricsCatalogTbody");
    if (catTbody) {
      const catalog = data.metric_catalog || [];
      catTbody.innerHTML = catalog.map((m) => `<tr>
        <td><code>${escapeHtml(m.id)}</code></td>
        <td>${escapeHtml(m.section)}</td>
        <td>${escapeHtml(m.unit)}</td>
        <td>${escapeHtml(m.description)}</td>
      </tr>`).join("");
    }
  }

  if (downloadReportBtn) {
    downloadReportBtn.addEventListener("click", () => {
      window.location.href = "/api/metrics/report";
    });
  }

  if (refreshMetricsBtn) {
    refreshMetricsBtn.addEventListener("click", () => {
      refreshMetricsBtn.textContent = "Refreshing...";
      loadMetricsDashboard(true).finally(() => {
        refreshMetricsBtn.textContent = "Refresh";
      });
    });
  }

  const autoRefreshMetricsBtn = document.getElementById("autoRefreshMetricsBtn");
  let metricsAutoRefreshTimer = null;
  if (autoRefreshMetricsBtn) {
    autoRefreshMetricsBtn.addEventListener("click", () => {
      if (metricsAutoRefreshTimer) {
        clearInterval(metricsAutoRefreshTimer);
        metricsAutoRefreshTimer = null;
        autoRefreshMetricsBtn.textContent = "Auto: Off";
        autoRefreshMetricsBtn.classList.remove("accent-action");
      } else {
        autoRefreshMetricsBtn.textContent = "Auto: On (10s)";
        autoRefreshMetricsBtn.classList.add("accent-action");
        metricsAutoRefreshTimer = setInterval(() => loadMetricsDashboard(true), 10000);
      }
    });
  }

  async function pollWarmupStatus() {
    const pill = document.getElementById("headerStatusPill");
    if (!pill) return;
    try {
      const res = await fetch("/api/warmup");
      if (!res.ok) return;
      const w = await res.json();
      const engineBadge = document.querySelector(".engine-badge");
      if (engineBadge && typeof w?.raes_enabled === "boolean") {
        const coreLabel = (w.indexing_backend || "tantivy_usearch") === "tantivy_usearch"
          ? "DuckDB · Tantivy · USearch INT8"
          : "DuckDB · BM25s · TurboVec";
        engineBadge.textContent = w.raes_enabled ? `${coreLabel} · RAES` : coreLabel;
      }
      if (w && w.in_progress && !w.completed) {
        pill.classList.remove("online");
        pill.classList.add("warming");
        pill.innerHTML = `<span class="dot"></span>Warming up...`;
        pill.title = "Loading local retrieval and guardrail models in background";
        setTimeout(pollWarmupStatus, 2000);
      } else {
        pill.classList.remove("warming");
        pill.classList.add("online");
        pill.innerHTML = `<span class="dot"></span>Online`;
        const modelInfo = w?.active_model ? ` (${w.active_model})` : "";
        const providerNote = w?.provider_configured === false
          ? "No LLM provider key configured"
          : `Provider ready${modelInfo}`;
        const warmupNote = w?.elapsed_ms ? ` · Models warmed in ${(w.elapsed_ms / 1000).toFixed(1)}s` : "";
        pill.title = `App Online · ${providerNote}${warmupNote}`;
      }
    } catch (_) {
      // Ignore transient network errors during poll
    }
  }

  function saveChatState() {
    if (!chatMessages) return;
    try {
      localStorage.setItem(
        "ragnarok_chat_state_v1",
        JSON.stringify({
          history: conversationHistory,
          html: chatMessages.innerHTML,
        })
      );
    } catch (_) {}
  }

  function restoreChatState() {
    if (!chatMessages) return;
    try {
      const raw = localStorage.getItem("ragnarok_chat_state_v1");
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.history) && parsed.history.length > 0 && typeof parsed.html === "string") {
        conversationHistory = parsed.history;
        chatMessages.innerHTML = parsed.html;
        attachInteractiveCitationListeners(chatMessages);
        attachCodeCopyListeners(chatMessages);
      }
    } catch (_) {}
  }

  // Initial tab setup: start on Chat, ensuring evidence is shown only in Chat
  // and hidden in Vault/Library with full-width tables.
  switchTab("chat");
  restoreChatState();
  pollWarmupStatus();
});
