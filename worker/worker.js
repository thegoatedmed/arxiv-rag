// Cloudflare Worker: keeps the Groq key secret for the static demo.
// The page sends the question and the retrieved sources; the Worker adds the fixed instructions,
// calls gpt-oss-20b on Groq with the GROQ_API_KEY secret, and returns only the answer text.
// Deploy: Cloudflare dashboard > Workers > Create > paste this file > Settings > Variables > add secret GROQ_API_KEY.

const NO_ANSWER = "The papers in this collection do not answer this question.";
const SYSTEM =
  "You answer questions about recent AI research papers using ONLY the numbered sources given. " +
  "Do not add facts from your own knowledge. " +
  "End every sentence with the source number(s) it relies on, like [2] or [1][3]. " +
  `If the sources do not answer the question, reply with exactly this sentence and nothing else: ${NO_ANSWER} ` +
  "Keep the answer under 150 words.";

// only the demo page (any *.hf.space) and local testing may call this Worker
function allowed(origin) {
  return /^https:\/\/[a-z0-9-]+(\.static)?\.hf\.space$/.test(origin) || /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
}

function reply(body, status, origin) {
  return new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": allowed(origin) ? origin : "null",
      "Access-Control-Allow-Methods": "POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      "Vary": "Origin",
    },
  });
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get("Origin") || "";
    if (request.method === "OPTIONS") return reply({}, 204, origin);
    if (request.method !== "POST") return reply({ error: "POST only" }, 405, origin);
    if (!allowed(origin)) return reply({ error: "origin not allowed" }, 403, origin);

    let body;
    try { body = await request.json(); } catch { return reply({ error: "bad JSON" }, 400, origin); }
    const question = String(body.question || "").slice(0, 500).trim();
    const sources = Array.isArray(body.sources) ? body.sources.slice(0, 6) : [];
    if (question.length < 3 || !sources.length) return reply({ error: "need a question and sources" }, 400, origin);

    const blocks = sources.map((s, n) =>
      `[${n + 1}] ${String(s.title || "").slice(0, 300)}\n${String(s.text || "").slice(0, 4000)}`);
    const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.GROQ_API_KEY}` },
      body: JSON.stringify({
        model: "openai/gpt-oss-20b", temperature: 0.2, max_tokens: 2048, reasoning_effort: "low",
        messages: [{ role: "system", content: SYSTEM },
                   { role: "user", content: `Sources:\n\n${blocks.join("\n\n")}\n\nQuestion: ${question}` }],
      }),
    });
    if (r.status === 429) return reply({ error: "The demo hit today's free limit. Try again later." }, 429, origin);
    if (!r.ok) return reply({ error: `LLM error ${r.status}` }, 502, origin);
    const answer = ((await r.json()).choices?.[0]?.message?.content || "").trim();
    return reply({ answer }, 200, origin);
  },
};
