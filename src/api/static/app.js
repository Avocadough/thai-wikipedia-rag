const state = {
  mode: "hybrid",
  workflow: "rag",
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function loadHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    pill.textContent = `${data.total_passages} passages · ${data.total_chunks} chunks · ${data.embedding_model} · ${data.llm_model}`;
  } catch {
    pill.textContent = "ไม่สามารถเชื่อมต่อ /api/health";
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

document.querySelectorAll("#mode-selector .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#mode-selector .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
  });
});

document.querySelectorAll("#workflow-selector .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#workflow-selector .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.workflow = btn.dataset.workflow;
    document.getElementById("submit-btn").textContent =
      state.workflow === "rag" ? "ค้นหา & ตอบ" : "ค้นหาย่อหน้า";
  });
});

function renderEvidence(chunks) {
  const sec = document.getElementById("evidence-section");
  const list = document.getElementById("evidence-list");
  if (!chunks || !chunks.length) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");
  list.innerHTML = chunks
    .map(
      (c) => `
      <article class="evidence-card" id="ev-${escapeHtml(c.chunk_id)}">
        <div class="ev-head">
          <div class="ev-title">
            #${c.rank} · <a href="${escapeHtml(c.source_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.title)} ↗</a>
          </div>
          <div class="ev-ids">${escapeHtml(c.chunk_id)} · score=${c.score} · [${c.char_start}, ${c.char_end})</div>
        </div>
        <div class="ev-text">${escapeHtml(c.text)}</div>
      </article>`
    )
    .join("");
}

function highlightChunk(chunkId) {
  document.querySelectorAll(".evidence-card").forEach((el) => el.classList.remove("highlight"));
  const target = document.getElementById(`ev-${chunkId}`);
  if (target) {
    target.classList.add("highlight");
    target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

async function runSearchOrAsk(query) {
  const status = document.getElementById("search-status");
  const answerCard = document.getElementById("answer-card");
  const submitBtn = document.getElementById("submit-btn");

  submitBtn.disabled = true;
  status.classList.remove("hidden");
  status.textContent =
    state.workflow === "rag"
      ? `กำลังค้นหา (${state.mode}) และสร้างคำตอบด้วย LangGraph...`
      : `กำลังค้นหาย่อหน้า (${state.mode})...`;
  answerCard.classList.add("hidden");

  try {
    const endpoint = state.workflow === "rag" ? "/api/ask" : "/api/search";
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, mode: state.mode, top_k: 3 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");

    status.classList.add("hidden");
    if (state.workflow === "rag") {
      answerCard.classList.remove("hidden");
      const badge = document.getElementById("answer-badge");
      if (data.abstained) {
        badge.textContent = "Abstained (หลักฐานไม่พอ)";
        badge.className = "badge badge-abstain";
      } else {
        badge.textContent = "Grounded Answer";
        badge.className = "badge badge-ok";
      }
      document.getElementById("answer-meta").textContent =
        `mode=${data.mode} · rewrite=${data.rewrite_used ? "yes" : "no"} · ${data.latency_ms} ms`;
      document.getElementById("answer-body").textContent = data.answer;

      const pillsEl = document.getElementById("citation-pills");
      pillsEl.innerHTML = (data.citations || [])
        .map(
          (cid) =>
            `<button type="button" class="cit-pill" data-cid="${escapeHtml(cid)}">อ้างอิง: ${escapeHtml(cid)}</button>`
        )
        .join("");
      pillsEl.querySelectorAll(".cit-pill").forEach((p) => {
        p.addEventListener("click", () => highlightChunk(p.dataset.cid));
      });

      const traceList = document.getElementById("trace-list");
      traceList.innerHTML = (data.trace || [])
        .map(
          (t) =>
            `<li><strong>${escapeHtml(t.node)}</strong> (${t.latency_ms} ms): ${escapeHtml(t.detail)}</li>`
        )
        .join("");

      renderEvidence(data.retrieved_chunks);
    } else {
      status.classList.remove("hidden");
      status.textContent = `พบ ${data.chunks.length} ย่อหน้า (${data.mode}, ${data.latency_ms} ms)`;
      renderEvidence(data.chunks);
    }
  } catch (err) {
    status.classList.remove("hidden");
    status.textContent = `เกิดข้อผิดพลาด: ${err.message}`;
  } finally {
    submitBtn.disabled = false;
  }
}

document.getElementById("search-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = document.getElementById("query-input").value.trim();
  if (q) runSearchOrAsk(q);
});

document.querySelectorAll(".samples-row .chip:not(.compare-chip)").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.dataset.q;
    document.getElementById("query-input").value = q;
    runSearchOrAsk(q);
  });
});

async function runCompare(query) {
  const status = document.getElementById("compare-status");
  const grid = document.getElementById("compare-grid");
  const btn = document.getElementById("compare-btn");

  btn.disabled = true;
  status.classList.remove("hidden");
  status.textContent = "กำลังเปรียบเทียบ Lexical BM25 vs Qdrant Dense vs Hybrid RRF...";
  grid.classList.add("hidden");

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 3 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Compare failed");

    status.classList.add("hidden");
    grid.classList.remove("hidden");

    for (const mode of ["lexical", "dense", "hybrid"]) {
      document.getElementById(`lat-${mode}`).textContent = `${data[mode].latency_ms} ms`;
      const container = document.getElementById(`col-${mode}`);
      container.innerHTML = data[mode].chunks
        .map(
          (c) => `
          <div class="mini-card">
            <div class="mini-head">
              <span>#${c.rank} · <a href="${escapeHtml(c.source_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.title)}</a></span>
              <span>${c.score}</span>
            </div>
            <div class="ev-ids">${escapeHtml(c.chunk_id)}</div>
            <div class="mini-text">${escapeHtml(c.text.slice(0, 220))}${c.text.length > 220 ? "..." : ""}</div>
          </div>`
        )
        .join("");
    }
  } catch (err) {
    status.classList.remove("hidden");
    status.textContent = `เกิดข้อผิดพลาด: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("compare-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = document.getElementById("compare-input").value.trim();
  if (q) runCompare(q);
});

document.querySelectorAll(".compare-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const q = chip.dataset.q;
    document.getElementById("compare-input").value = q;
    runCompare(q);
  });
});

loadHealth();
