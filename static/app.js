// Browser-only RAG: bge-small query embeddings (transformers.js), int8 dot-product search over
// precomputed chunk vectors, and cited answers from gpt-oss-20b on Groq through a small Cloudflare
// Worker that keeps the API key secret (worker/worker.js).
import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

// set this to your Worker URL after deploying worker/worker.js
const ANSWER_URL = "https://hidden-paper-8744arxiv-rag.mohammed-echannaoui.workers.dev";
const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
const N_SOURCES = 6, MAX_PER_PAPER = 2, K_CHUNKS = 50;
const NO_ANSWER = "The papers in this collection do not answer this question.";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const paperOf = (cid) => cid.split("#")[0];
const arxiv = (pid) => `https://arxiv.org/abs/${pid}`;

let embed, meta, vecs;
const shards = new Map();

async function init() {
  const [m, buf, e] = await Promise.all([
    fetch("data/meta.json").then((r) => r.json()),
    fetch("data/embeddings.bin").then((r) => r.arrayBuffer()),
    pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", { dtype: "q8" }),
  ]);
  meta = m; vecs = new Int8Array(buf); embed = e;
  $("go").disabled = false; $("go").textContent = "Ask";
  $("status").textContent = `Ready: ${meta.chunks.length.toLocaleString()} chunks from ${meta.titles.length.toLocaleString()} papers.`;
}

function search(qvec, k) {
  const n = meta.chunks.length, d = meta.dim, scores = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0, o = i * d; j < d; j++) s += vecs[o + j] * qvec[j];
    scores[i] = s / 127;
  }
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a]);
  return idx.slice(0, k).map((i) => ({ i, score: scores[i] }));
}

async function text(i) {
  const s = Math.floor(i / meta.shard);
  if (!shards.has(s)) shards.set(s, fetch(`data/text/${String(s).padStart(3, "0")}.json`).then((r) => r.json()));
  return (await shards.get(s))[i % meta.shard];
}

function pickSources(hits) {
  const picked = [], per = {};
  for (const h of hits) {
    const pid = paperOf(meta.chunks[h.i][0]);
    if ((per[pid] || 0) >= MAX_PER_PAPER) continue;
    per[pid] = (per[pid] || 0) + 1;
    picked.push(h);
    if (picked.length === N_SOURCES) break;
  }
  return picked;
}

function citedNumbers(answer, n) {
  const seen = [];
  for (const m of answer.matchAll(/\[(\d+)\]/g)) {
    const i = +m[1];
    if (i >= 1 && i <= n && !seen.includes(i)) seen.push(i);
  }
  return seen;
}

function uncitedSentences(answer) {
  return answer.trim().split(/(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])/).filter((s) => s && !/\[\d+\]/.test(s));
}

async function answer(question, sources) {
  const payload = await Promise.all(sources.map(async (s) =>
    ({ title: meta.titles[meta.chunks[s.i][1]], text: await text(s.i) })));
  const r = await fetch(ANSWER_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, sources: payload }),
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `Answer service error ${r.status}`);
  return body.answer || "";
}

$("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("q").value.trim();
  $("go").disabled = true;
  $("out").innerHTML = "";
  try {
    $("status").textContent = "Searching…";
    const t0 = performance.now();
    const out = await embed(QUERY_PREFIX + question, { pooling: "cls", normalize: true });
    const hits = search(out.data, K_CHUNKS);
    const ms = Math.round(performance.now() - t0);

    const papers = [], seen = new Set();
    for (const h of hits) {
      const pid = paperOf(meta.chunks[h.i][0]);
      if (seen.has(pid)) continue;
      seen.add(pid); papers.push(h);
      if (papers.length === 5) break;
    }
    const snippets = await Promise.all(papers.map((h) => text(h.i)));
    const top = `<h2>Top papers</h2><p class="meta">Dense search in ${ms} ms, in your browser</p><ol>` +
      papers.map((h, n) => {
        const [cid, t] = meta.chunks[h.i];
        return `<li><a href="${arxiv(paperOf(cid))}" target="_blank" rel="noopener">${esc(meta.titles[t])}</a>` +
               `<div class="chunk">${esc(snippets[n].slice(0, 280))}…</div></li>`;
      }).join("") + "</ol>";
    $("out").innerHTML = top;

    $("status").textContent = "Writing a cited answer…";
    const sources = pickSources(hits);
    const t1 = performance.now();
    const raw = await answer(question, sources);
    let html = "<h2>Answer</h2>";
    if (!raw) {
      html += '<p class="warn">The model returned no answer. Try again.</p>';
    } else if (raw.includes(NO_ANSWER.slice(0, -1))) {
      html += `<div class="answer">${esc(NO_ANSWER)}</div>`;
    } else {
      html += `<div class="answer">${esc(raw)}</div>`;
      const unc = uncitedSentences(raw);
      if (unc.length) html += `<p class="warn">${unc.length} sentence(s) have no citation and may not come from the papers.</p>`;
      const groups = new Map();
      for (const n of citedNumbers(raw, sources.length)) {
        const [cid, t] = meta.chunks[sources[n - 1].i], pid = paperOf(cid);
        if (!groups.has(pid)) groups.set(pid, { pid, title: meta.titles[t], nums: [] });
        groups.get(pid).nums.push(n);
      }
      if (groups.size) html += "<h3>Cited</h3><ul>" + [...groups.values()].map((g) =>
        `<li>${g.nums.map((n) => `[${n}]`).join("")} <a href="${arxiv(g.pid)}" target="_blank" rel="noopener">${esc(g.title)}</a></li>`).join("") + "</ul>";
    }
    html += `<p class="meta">Answer in ${Math.round(performance.now() - t1)} ms (gpt-oss-20b on Groq)</p>`;
    $("out").innerHTML = html + top;
    $("status").textContent = "";
  } catch (err) {
    $("status").innerHTML = `<span class="warn">${esc(err.message || err)}</span>`;
  } finally {
    $("go").disabled = false;
  }
});

init().catch((err) => { $("status").innerHTML = `<span class="warn">Could not load: ${esc(err.message || err)}</span>`; });
