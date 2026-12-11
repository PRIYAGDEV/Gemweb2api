// Gemweb2api from JavaScript with plain fetch - no dependencies.
//
// Node 18+ (fetch is built in). Windows PowerShell:
//     $env:GEMWEB2API_API_KEY = "the key from your config.json"
//     node examples\javascript_client.mjs "Explain MCP in two lines"
//
// Browser notes:
//   * The same functions work in a modern browser if you replace the
//     process.env reads with your own constants and drop the demo at
//     the bottom. Streaming uses response.body.getReader(), which
//     browsers support.
//   * A page served from another origin (a dev server, a file) makes
//     a cross-origin request; the gateway answers CORS preflights,
//     but think before you rely on that beyond your own machine.
//   * NEVER ship a real API key in browser code that other people
//     load - anyone can read it. Browser use is for local pages you
//     control. For anything public, put your own backend in between.
//
// If you already use the `openai` npm package, you do not need this
// file: set its baseURL to http://localhost:8081/v1 and pass your
// gateway key as the apiKey.

const BASE_URL = (process.env.GEMWEB2API_BASE_URL || "http://localhost:8081/v1").replace(/\/$/, "");
const API_KEY = process.env.GEMWEB2API_API_KEY || "";
const MODEL = process.env.GEMWEB2API_MODEL || undefined; // gateway default

function headers() {
  const h = { "Content-Type": "application/json" };
  if (API_KEY) h.Authorization = `Bearer ${API_KEY}`;
  return h;
}

async function request(method, path, body) {
  let response;
  try {
    response = await fetch(BASE_URL + path, {
      method,
      headers: headers(),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (err) {
    throw new Error(`Cannot reach ${BASE_URL} (${err.message}). Is the server running? Start it with run.bat.`);
  }
  if (!response.ok) {
    throw new Error(`Gateway said HTTP ${response.status}: ${await response.text()}`);
  }
  return response;
}

export async function listModels() {
  const data = await (await request("GET", "/models")).json();
  return (data.data || []).map((m) => m.id);
}

export async function chat(prompt, { system, model = MODEL } = {}) {
  const messages = [];
  if (system) messages.push({ role: "system", content: system });
  messages.push({ role: "user", content: prompt });
  const data = await (await request("POST", "/chat/completions", { model, messages })).json();
  return data.choices?.[0]?.message?.content ?? "";
}

// Streaming: an async generator of text pieces (Server-Sent Events).
export async function* chatStream(prompt, { system, model = MODEL } = {}) {
  const messages = [];
  if (system) messages.push({ role: "system", content: system });
  messages.push({ role: "user", content: prompt });
  const response = await request("POST", "/chat/completions", { model, messages, stream: true });

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (!line.startsWith("data:")) continue; // blanks + heartbeats
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") return;
      const chunk = JSON.parse(payload);
      if (chunk.error) throw new Error(`Gateway error: ${JSON.stringify(chunk.error)}`);
      const text = chunk.choices?.[0]?.delta?.content;
      if (text) yield text;
    }
  }
}

// Newer gateways only (404 on old ones): run a named skill.
export async function runSkill(name, input) {
  return (await request("POST", `/skills/${encodeURIComponent(name)}`, { input })).json();
}

// Demo when run directly with Node.
if (typeof process !== "undefined" && process.argv[1] && import.meta.url.endsWith(process.argv[1].split(/[\\/]/).pop())) {
  const prompt = process.argv.slice(2).join(" ") || "Say hello in one short sentence.";
  console.log("Models:", (await listModels()).slice(0, 5).join(", "), "...\n");
  console.log(`Streaming answer to: ${prompt}\n`);
  for await (const piece of chatStream(prompt)) process.stdout.write(piece);
  console.log();
}
