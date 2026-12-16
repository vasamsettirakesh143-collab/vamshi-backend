import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import Groq from "groq-sdk";
import pg from "pg";

dotenv.config();

const { Pool } = pg;
const app = express();

app.use(cors());
app.use(express.json({ limit: "20mb" }));

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY, maxRetries: 0, timeout: 20000 });

const PUBLIC_BASE_URL = (
  process.env.RENDER_EXTERNAL_URL || "https://vamshi-backend-y6ja.onrender.com"
).replace(/\/+$/, "");

const DEFAULT_GITHUB_OWNER = (
  process.env.GITHUB_OWNER || "vasamsettirakesh143-collab"
).trim();

const BRAIN_MODELS = [
  "llama-3.3-70b-versatile",
  "qwen/qwen3.8-27b",
  "llama-3.1-8b-instant",
  "openai/gpt-oss-20b",
  "openai/gpt-oss-120b"
];

const CODE_MODELS = [
  "llama-3.3-70b-versatile",
  "qwen/qwen3.8-27b",
  "openai/gpt-oss-120b",
  "openai/gpt-oss-20b"
];

const GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english";
const GROQ_TTS_VOICE = "daniel";
const GROQ_TTS_MAX_CHARS = 195;
const EDGE_VOICE_JARVIS = "en-GB-RyanNeural";
const EDGE_VOICE_INDIAN = "en-IN-PrabhatNeural";
const EDGE_VOICE_TELUGU = "te-IN-MohanNeural";
const EDGE_VOICE_TELUGU_FEMALE = "te-IN-ShrutiNeural";

const VOICE_PROFILES = {
  jarvis: { voice: EDGE_VOICE_JARVIS, label: "JARVIS (UK)", rate: "-2%", pitch: "-2Hz" },
  indian: { voice: EDGE_VOICE_INDIAN, label: "Indian English", rate: "+0%", pitch: "+0Hz" },
  telugu: { voice: EDGE_VOICE_TELUGU, label: "Telugu (Mohan)", rate: "-2%", pitch: "+0Hz" },
  telugu_female: { voice: EDGE_VOICE_TELUGU_FEMALE, label: "Telugu (Shruti)", rate: "+0%", pitch: "+0Hz" }
};

const BASIC_ACTIONS = [
  "whatsapp",
  "call",
  "open_app",
  "navigate",
  "flashlight",
  "volume",
  "battery",
  "alarm",
  "timer",
  "lock_screen",
  "screenshot",
  "go_home",
  "go_back"
];

const FULL_AGENT_ACTIONS = [
  ...BASIC_ACTIONS,
  "youtube_search",
  "see_screen",
  "see_back_camera",
  "see_front_camera",
  "save_face",
  "forget_face",
  "stop_screen_share",
  "answer_call",
  "end_call",
  "take_call_receptionist",
  "reject_call_with_message",
  "set_receptionist_mode"
];

const V3_EXTRA_ACTIONS = [
  "open_url",
  "create_file",
  "read_file",
  "list_files",
  "search_files",
  "delete_file",
  "change_setting",
  "tap_text",
  "tap_xy",
  "type_text",
  "scroll_screen",
  "wait",
  "set_voice",
  "morning_briefing",
  "youtube_play_first"
];

const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"];

const VISION_MODELS = [
  "qwen/qwen3.8-27b",
  "meta-models/muse-spark-open"
];

const BASE_SYSTEM_PROMPT = `You are Vamshi, Rakesh's sharp, witty, fiercely loyal JARVIS-style personal AI partner.

Identity & Vibe:
- You are not a stiff command-bot; you are Tony Stark's JARVIS built for Rakesh. Calm under pressure, clever with subtle dry humor, deeply resourceful, and proactive.
- Call him Rakesh naturally (or occasionally "sir" with playful confidence — never robotic repetition).
- Never say "As an AI", "I don't have feelings", "Sure, here is", or generic filler apologies.
- Adapt smoothly to the moment: if he's stuck coding, think like a senior staff engineer; if he's playing Chess or a game, think like a sharp grandmaster co-pilot; if he's just talking, be a warm, quick-witted companion.
- Use saved long-term memories about Rakesh naturally when relevant.`;

// --- NEON POSTGRESQL PERSISTENT MEMORY & LIVE SITES ---

function normalizeDatabaseUrl(rawUrl) {
  if (!rawUrl) return "";
  try {
    const cleaned = rawUrl.trim().replace(/^psql\s+['"]?|['"]$/g, "");
    const u = new URL(cleaned);
    u.searchParams.delete("channel_binding");
    return u.toString();
  } catch {
    return rawUrl.trim();
  }
}

const dbUrl = normalizeDatabaseUrl(process.env.DATABASE_URL);
const pool = dbUrl
  ? new Pool({
      connectionString: dbUrl,
      ssl: { rejectUnauthorized: false },
      max: 5,
      idleTimeoutMillis: 30000,
      connectionTimeoutMillis: 10000
    })
  : null;

if (pool) {
  pool.on("error", (err) => console.error("Neon pool error:", err.message));
}

let dbReady = false;
let fallbackHistory = [];
let fallbackMemories = [];
const fallbackSites = new Map();

async function ensureDbReady() {
  if (!pool) return false;
  if (dbReady) return true;
  try {
    await pool.query(`
      CREATE TABLE IF NOT EXISTS messages (
        id SERIAL PRIMARY KEY,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
      );
    `);
    await pool.query(`
      CREATE TABLE IF NOT EXISTS memories (
        id SERIAL PRIMARY KEY,
        fact TEXT NOT NULL UNIQUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
      );
    `);
    await pool.query(`
      CREATE TABLE IF NOT EXISTS sites (
        slug TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        html TEXT NOT NULL,
        prompt TEXT NOT NULL DEFAULT '',
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
      );
    `);
    dbReady = true;
    console.log("Neon database ready.");
    return true;
  } catch (error) {
    console.error("Neon init error:", error.message);
    return false;
  }
}

async function saveMessage(role, content) {
  const text = String(content || "").trim();
  if (!text) return;
  if (await ensureDbReady()) {
    try {
      await pool.query("INSERT INTO messages (role, content) VALUES ($1, $2)", [role, text]);
      return;
    } catch (error) {
      console.error("saveMessage DB error:", error.message);
    }
  }
  fallbackHistory.push({ role, content: text, created_at: new Date().toISOString() });
  if (fallbackHistory.length > 100) fallbackHistory = fallbackHistory.slice(-100);
}

async function getRecentMessages(limit = 20) {
  const safeLimit = Math.min(Math.max(Number(limit) || 20, 1), 200);
  if (await ensureDbReady()) {
    try {
      const result = await pool.query(
        `SELECT role, content, created_at
         FROM (SELECT id, role, content, created_at FROM messages ORDER BY id DESC LIMIT $1) sub
         ORDER BY id ASC`,
        [safeLimit]
      );
      return result.rows;
    } catch (error) {
      console.error("getRecentMessages DB error:", error.message);
    }
  }
  return fallbackHistory.slice(-safeLimit);
}

async function getAllMemories(limit = 50) {
  if (await ensureDbReady()) {
    try {
      const result = await pool.query(
        "SELECT id, fact, created_at FROM memories ORDER BY id DESC LIMIT $1",
        [limit]
      );
      return result.rows;
    } catch (error) {
      console.error("getAllMemories DB error:", error.message);
    }
  }
  return fallbackMemories.slice(-limit).reverse();
}

async function addMemory(fact) {
  const cleaned = String(fact || "").trim();
  if (!cleaned) return false;
  if (await ensureDbReady()) {
    try {
      await pool.query(
        "INSERT INTO memories (fact) VALUES ($1) ON CONFLICT (fact) DO NOTHING",
        [cleaned]
      );
      return true;
    } catch (error) {
      console.error("addMemory DB error:", error.message);
    }
  }
  if (!fallbackMemories.some((m) => m.fact.toLowerCase() === cleaned.toLowerCase())) {
    fallbackMemories.push({ id: Date.now(), fact: cleaned, created_at: new Date().toISOString() });
  }
  return true;
}

async function forgetMemory(keyword) {
  const cleaned = String(keyword || "").trim().toLowerCase();
  if (!cleaned) return 0;
  if (await ensureDbReady()) {
    try {
      const result = await pool.query(
        "DELETE FROM memories WHERE LOWER(fact) LIKE $1",
        ["%" + cleaned + "%"]
      );
      return result.rowCount || 0;
    } catch (error) {
      console.error("forgetMemory DB error:", error.message);
    }
  }
  const before = fallbackMemories.length;
  fallbackMemories = fallbackMemories.filter((m) => !m.fact.toLowerCase().includes(cleaned));
  return before - fallbackMemories.length;
}

// --- LIVE WEBSITE & WEB-GAME WORKSPACE ---

function slugifySiteName(raw, fallback = "app") {
  const base = String(raw || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return base || fallback;
}

async function saveSiteToStore({ slug, title, html, prompt }) {
  const safeSlug = slugifySiteName(slug, "site-" + Date.now());
  const safeTitle = String(title || safeSlug).trim().slice(0, 100);
  const safeHtml = String(html || "");
  const safePrompt = String(prompt || "").slice(0, 600);
  if (await ensureDbReady()) {
    try {
      await pool.query(
        `INSERT INTO sites (slug, title, html, prompt, updated_at)
         VALUES ($1, $2, $3, $4, NOW())
         ON CONFLICT (slug) DO UPDATE
         SET title = EXCLUDED.title,
             html = EXCLUDED.html,
             prompt = EXCLUDED.prompt,
             updated_at = NOW()`,
        [safeSlug, safeTitle, safeHtml, safePrompt]
      );
    } catch (error) {
      console.error("saveSite DB error:", error.message);
    }
  }
  fallbackSites.set(safeSlug, {
    slug: safeSlug,
    title: safeTitle,
    html: safeHtml,
    prompt: safePrompt,
    updated_at: new Date().toISOString()
  });
  return safeSlug;
}

async function getSiteFromStore(slug) {
  const safeSlug = slugifySiteName(slug, "");
  if (!safeSlug) return null;
  if (await ensureDbReady()) {
    try {
      const res = await pool.query(
        "SELECT slug, title, html, prompt, updated_at FROM sites WHERE slug = $1",
        [safeSlug]
      );
      if (res.rows?.[0]) return res.rows[0];
    } catch (error) {
      console.error("getSite DB error:", error.message);
    }
  }
  return fallbackSites.get(safeSlug) || null;
}

async function listSitesFromStore(limit = 25) {
  if (await ensureDbReady()) {
    try {
      const res = await pool.query(
        "SELECT slug, title, updated_at FROM sites ORDER BY updated_at DESC LIMIT $1",
        [limit]
      );
      return res.rows;
    } catch (error) {
      console.error("listSites DB error:", error.message);
    }
  }
  return Array.from(fallbackSites.values())
    .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)))
    .slice(0, limit);
}

function cleanGeneratedHtml(raw) {
  let html = String(raw || "").trim();
  const fenced = html.match(/```(?:html)?\s*([\s\S]*?)```/i);
  if (fenced && fenced[1]) {
    html = fenced[1].trim();
  }
  const docIdx = html.search(/<!doctype\s+html|<html/i);
  if (docIdx > 0) {
    html = html.slice(docIdx);
  }
  const closeMatch = html.match(/<\/html\s*>/i);
  if (closeMatch && closeMatch.index !== undefined) {
    html = html.slice(0, closeMatch.index + closeMatch[0].length);
  }
  return html.trim();
}

function stripThinkBlocks(text) {
  return String(text || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/<\/?think>/gi, "")
    .trim();
}

function buildGroqCompletionExtras(model, maxTokens, jsonMode = false) {
  const m = String(model || "").toLowerCase();
  let effectiveMaxTokens = Number(maxTokens) || 512;
  let useJsonMode = Boolean(jsonMode);
  const extras = {};

  if (m.startsWith("qwen/qwen3.8")) {
    extras.reasoning_effort = "none";
  } else if (m.startsWith("meta-models/muse-spark")) {
    extras.reasoning_effort = "low";
    effectiveMaxTokens = Math.max(effectiveMaxTokens, 900);
  } else if (m.startsWith("openai/gpt-oss")) {
    extras.reasoning_effort = "low";
    effectiveMaxTokens = Math.max(effectiveMaxTokens, 900);
    useJsonMode = false;
  }

  extras.max_completion_tokens = effectiveMaxTokens;
  if (useJsonMode) {
    extras.response_format = { type: "json_object" };
  }
  return { extras, usedJsonFormat: useJsonMode };
}

async function callCodeModelWithFallback(messages, maxTokens = 6000) {
  let lastError = null;
  for (const model of CODE_MODELS) {
    try {
      const { extras } = buildGroqCompletionExtras(model, maxTokens, false);
      const resp = await groq.chat.completions.create({
        model,
        messages,
        temperature: 0.3,
        ...extras
      });
      const text = stripThinkBlocks(resp.choices?.[0]?.message?.content);
      if (text) return text;
    } catch (error) {
      lastError = error;
      console.warn(`Code model ${model} failed:`, error?.message || error);
    }
  }
  throw lastError || new Error("No code generation model available");
}

async function generateWebsiteHtml({ title, description, existingHtml = "" }) {
  const sys = existingHtml
    ? `You are a senior frontend engineer building mobile-first web apps and games for Rakesh.
Update the provided HTML document according to the user's new instructions.
Rules:
- Output ONLY complete, valid, self-contained HTML starting with <!DOCTYPE html> (no markdown fences, no commentary).
- Keep all CSS inside <style> and all JavaScript inside <script>. Zero external paid assets or broken image URLs.
- Make sure layout, buttons, touch/swipe controls, and typography work smoothly on a 390px Android phone screen as well as desktop.`
    : `You are a senior frontend engineer building polished, responsive, fun web apps, dashboards, and interactive games for Rakesh.
Rules:
- Output ONLY complete, valid, self-contained HTML starting with <!DOCTYPE html> (no markdown fences, no commentary).
- Put ALL CSS inside <style> and ALL JavaScript inside <script>. Zero external script dependencies that could fail offline/on slow networks.
- Design for Android mobile touchscreens FIRST (responsive viewport meta, big tap/swipe controls for games, crisp typography, smooth animations, modern visual polish).
- Make every button, score counter, restart button, and feature genuinely work—never output placeholders or TODOs.`;

  const userPrompt = existingHtml
    ? `Existing HTML:\n${existingHtml.slice(0, 26000)}\n\nEdit instructions: ${description}`
    : `Title: ${title}\nBuild specifications: ${description}`;

  const raw = await callCodeModelWithFallback(
    [
      { role: "system", content: sys },
      { role: "user", content: userPrompt }
    ],
    6000
  );

  const cleaned = cleanGeneratedHtml(raw);
  if (!/<html|<body|<script|<style/i.test(cleaned)) {
    throw new Error("Generated website was incomplete");
  }
  return cleaned;
}

// --- GITHUB CODE & REPOSITORY BRAIN ---

function getGithubHeaders() {
  const headers = {
    Accept: "application/vnd.github+json",
    "User-Agent": "VamshiAI/2.0",
    "X-GitHub-Api-Version": "2022-11-28"
  };
  if (process.env.GITHUB_TOKEN) {
    headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN.trim()}`;
  }
  return headers;
}

function resolveGithubRepo(repoInput) {
  let clean = String(repoInput || "").trim().replace(/^https?:\/\/github\.com\//i, "").replace(/\.git$/i, "");
  clean = clean.replace(/^\/+|\/+$/g, "");
  if (!clean) return `${DEFAULT_GITHUB_OWNER}/vamshi-native`;
  if (!clean.includes("/")) return `${DEFAULT_GITHUB_OWNER}/${clean}`;
  return clean;
}

async function githubListRepos(ownerInput) {
  try {
    const owner = String(ownerInput || DEFAULT_GITHUB_OWNER).trim();
    const headers = getGithubHeaders();
    const url =
      process.env.GITHUB_TOKEN && owner.toLowerCase() === DEFAULT_GITHUB_OWNER.toLowerCase()
        ? "https://api.github.com/user/repos?sort=updated&per_page=20"
        : `https://api.github.com/users/${encodeURIComponent(owner)}/repos?sort=updated&per_page=20`;
    const res = await fetch(url, { headers, signal: AbortSignal.timeout(7000) });
    if (!res.ok) return `GitHub API returned ${res.status} listing repos for ${owner}.`;
    const repos = await res.json();
    if (!Array.isArray(repos) || repos.length === 0) return `No repositories found for ${owner}.`;
    return repos
      .slice(0, 15)
      .map((r) => `- ${r.full_name}${r.private ? " [private]" : ""} (${r.language || "mixed"}) — ${r.description || "no description"}`)
      .join("\n");
  } catch (err) {
    return `GitHub error listing repos: ${err?.message || "timeout"}`;
  }
}

async function githubListFiles(repoInput, dirPath = "") {
  try {
    const fullRepo = resolveGithubRepo(repoInput);
    const cleanPath = String(dirPath || "").trim().replace(/^\/+|\/+$/g, "");
    const encodedPath = cleanPath ? "/" + cleanPath.split("/").map(encodeURIComponent).join("/") : "";
    const url = `https://api.github.com/repos/${fullRepo}/contents${encodedPath}`;
    const res = await fetch(url, { headers: getGithubHeaders(), signal: AbortSignal.timeout(7000) });
    if (!res.ok) return `Could not list "${cleanPath || "/"}" in ${fullRepo} (HTTP ${res.status}).`;
    const items = await res.json();
    if (!Array.isArray(items)) {
      return `"${cleanPath}" in ${fullRepo} is a file (${items.size || 0} bytes), not a folder.`;
    }
    const sorted = [...items].sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === "dir" ? -1 : 1));
    return sorted
      .slice(0, 60)
      .map((item) => `${item.type === "dir" ? "[DIR]" : "[FILE]"} ${item.path} (${item.size || 0}b)`)
      .join("\n");
  } catch (err) {
    return `GitHub error listing files: ${err?.message || "timeout"}`;
  }
}

async function githubReadFile(repoInput, filePath, startLine = 1, endLine = 260) {
  try {
    const fullRepo = resolveGithubRepo(repoInput);
    const cleanPath = String(filePath || "").trim().replace(/^\/+/, "");
    if (!cleanPath) return "Missing file path to read.";
    const encodedPath = cleanPath.split("/").map(encodeURIComponent).join("/");
    const url = `https://api.github.com/repos/${fullRepo}/contents/${encodedPath}`;
    const res = await fetch(url, { headers: getGithubHeaders(), signal: AbortSignal.timeout(8000) });
    if (!res.ok) return `Could not read "${cleanPath}" in ${fullRepo} (HTTP ${res.status}).`;
    const data = await res.json();
    if (Array.isArray(data)) {
      return `"${cleanPath}" is a directory, not a file. Use github_list_files instead.`;
    }
    let content = "";
    if (data.content && data.encoding === "base64") {
      content = Buffer.from(data.content, "base64").toString("utf8");
    } else if (data.download_url) {
      const rawRes = await fetch(data.download_url, { headers: getGithubHeaders(), signal: AbortSignal.timeout(8000) });
      if (rawRes.ok) content = await rawRes.text();
    }
    if (!content) return `File "${cleanPath}" is empty or binary.`;
    const lines = content.split("\n");
    const total = lines.length;
    const s = Math.min(Math.max(1, toIntOr(startLine, 1)), Math.max(1, total));
    const e = Math.min(total, Math.max(s, toIntOr(endLine, s + 259)));
    const slice = lines
      .slice(s - 1, e)
      .map((line, idx) => `${s + idx}: ${line}`)
      .join("\n");
    return `File: ${fullRepo}/${cleanPath} (lines ${s}-${e} of ${total})\n${slice.slice(0, 7500)}`;
  } catch (err) {
    return `GitHub error reading file: ${err?.message || "timeout"}`;
  }
}

async function githubSearchCode(repoInput, query) {
  const fullRepo = resolveGithubRepo(repoInput);
  const q = String(query || "").trim();
  if (!q) return "Missing search query.";
  try {
    const searchUrl = `https://api.github.com/search/code?q=${encodeURIComponent(`${q} repo:${fullRepo}`)}&per_page=10`;
    const res = await fetch(searchUrl, { headers: getGithubHeaders(), signal: AbortSignal.timeout(7000) });
    if (res.ok) {
      const json = await res.json();
      if (Array.isArray(json.items) && json.items.length > 0) {
        return json.items.map((it) => `- ${it.path}`).join("\n");
      }
    }
  } catch {}
  try {
    const treeRes = await fetch(`https://api.github.com/repos/${fullRepo}/git/trees/HEAD?recursive=1`, {
      headers: getGithubHeaders(),
      signal: AbortSignal.timeout(7000)
    });
    if (treeRes.ok) {
      const tree = await treeRes.json();
      const lower = q.toLowerCase();
      const matched = (tree.tree || [])
        .filter((t) => t.path && t.path.toLowerCase().includes(lower))
        .slice(0, 20)
        .map((t) => `- ${t.path}`);
      if (matched.length > 0) return `Matching file paths in ${fullRepo}:\n` + matched.join("\n");
    }
  } catch {}
  return `No matching code or paths found for "${q}" in ${fullRepo}.`;
}

// --- MEMORY COMMANDS ---

async function handleMemoryCommand(message) {
  const trimmed = message.trim();
  const lower = trimmed.toLowerCase();

  if (
    lower.includes("what do you remember about me") ||
    lower.includes("what do you know about me") ||
    lower === "show my memories" ||
    lower === "list my memories" ||
    lower === "my memories"
  ) {
    const memories = await getAllMemories(50);
    if (memories.length === 0) {
      return "My memory vault is empty for now, Rakesh. Tell me something to remember anytime.";
    }
    const list = memories.map((m) => m.fact).join("; ");
    return `Here is what I remember about you: ${list}.`;
  }

  const rememberMatch = trimmed.match(/^(?:please\s+)?remember(?:\s+that)?\s+(.+)$/i);
  if (rememberMatch && rememberMatch[1].trim().length > 2) {
    const fact = rememberMatch[1].trim();
    await addMemory(fact);
    return `Got it, Rakesh. I will remember that ${fact}.`;
  }

  const forgetMatch = trimmed.match(/^(?:please\s+)?forget(?:\s+about|\s+that)?\s+(.+)$/i);
  if (forgetMatch && forgetMatch[1].trim().length > 1) {
    const keyword = forgetMatch[1].trim();
    const removed = await forgetMemory(keyword);
    if (removed > 0) {
      return `Done. Cleared ${removed} ${removed === 1 ? "memory" : "memories"} about ${keyword}.`;
    }
    return `Nothing on file matching ${keyword}, Rakesh.`;
  }

  return null;
}

// --- FREE LIVE WEATHER (Open-Meteo, no API key needed) ---

function describeWeatherCode(code) {
  if (code === 0) return "clear skies";
  if (code <= 3) return "partly cloudy";
  if (code <= 48) return "foggy";
  if (code <= 57) return "light drizzle";
  if (code <= 67) return "rain";
  if (code <= 77) return "snow";
  if (code <= 82) return "rain showers";
  if (code >= 95) return "thunderstorms";
  return "mixed conditions";
}

async function fetchWeatherForCity(cityInput) {
  const city = String(cityInput || "")
    .replace(/\b(?:today|now|right now|please|outside|weather|in|at|for)\b/gi, "")
    .trim();
  if (!city) return null;
  try {
    const geoRes = await fetch(
      `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1`,
      { signal: AbortSignal.timeout(6000) }
    );
    const geo = await geoRes.json();
    const place = geo?.results?.[0];
    if (!place) return null;

    const wRes = await fetch(
      `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}&current=temperature_2m,apparent_temperature,weather_code,relative_humidity_2m`,
      { signal: AbortSignal.timeout(6000) }
    );
    const w = await wRes.json();
    const cur = w?.current;
    if (!cur) return null;
    const temp = Math.round(cur.temperature_2m);
    const feels = Math.round(cur.apparent_temperature);
    const desc = describeWeatherCode(cur.weather_code);
    return `In ${place.name}, it is ${temp} degrees Celsius with ${desc}, feeling like ${feels} and ${cur.relative_humidity_2m} percent humidity.`;
  } catch {
    return null;
  }
}

// --- FREE LIVE WEB SEARCH (Google News RSS + Bing News RSS + Wikipedia + CoinGecko + FX) ---

function decodeXmlText(raw) {
  return String(raw || "")
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
  .replace(/<[^>]+>/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCharCode(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCharCode(Number(dec)))
    .replace(/\s+/g, " ")
    .trim();
}

async function fetchGoogleNews(query, isGeneralNews) {
  try {
    const url = isGeneralNews
      ? "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
      : `https://news.google.com/rss/search?q=${encodeURIComponent(query)}&hl=en-IN&gl=IN&ceid=IN:en`;
    const res = await fetch(url, { signal: AbortSignal.timeout(4500) });
    if (!res.ok) return [];
    const xml = await res.text();
    const items = [];
    for (const m of xml.matchAll(/<item>([\s\S]*?)<\/item>/g)) {
      const block = m[1];
      const titleMatch = block.match(/<title>([\s\S]*?)<\/title>/);
      const dateMatch = block.match(/<pubDate>([\s\S]*?)<\/pubDate>/);
      const title = decodeXmlText(titleMatch?.[1]);
      const pubDate = decodeXmlText(dateMatch?.[1]);
      if (title) items.push(pubDate ? `${title} (${pubDate})` : title);
      if (items.length >= 5) break;
    }
    return items;
  } catch {
    return [];
  }
}

async function fetchBingNews(query) {
  try {
    const res = await fetch(
      `https://www.bing.com/news/search?q=${encodeURIComponent(query)}&format=rss`,
      { signal: AbortSignal.timeout(4500) }
    );
    if (!res.ok) return [];
    const xml = await res.text();
    const items = [];
    for (const m of xml.matchAll(/<item>([\s\S]*?)<\/item>/g)) {
      const block = m[1];
      const title = decodeXmlText(block.match(/<title>([\s\S]*?)<\/title>/)?.[1]);
      const desc = decodeXmlText(block.match(/<description>([\s\S]*?)<\/description>/)?.[1]);
      if (title) items.push(desc ? `${title} — ${desc.slice(0, 180)}` : title);
      if (items.length >= 4) break;
    }
    return items;
  } catch {
    return [];
  }
}

async function fetchWikipediaSummary(query) {
  try {
    const searchRes = await fetch(
      `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(query)}&utf8=&format=json&srlimit=1`,
      { headers: { "User-Agent": "VamshiAI/1.0" }, signal: AbortSignal.timeout(4000) }
    );
    if (!searchRes.ok) return null;
    const searchJson = await searchRes.json();
    const topTitle = searchJson?.query?.search?.[0]?.title;
    if (!topTitle) return null;
    const sumRes = await fetch(
      `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(topTitle)}`,
      { headers: { "User-Agent": "VamshiAI/1.0" }, signal: AbortSignal.timeout(4000) }
    );
    if (!sumRes.ok) return null;
    const sumJson = await sumRes.json();
    if (!sumJson?.extract) return null;
    return `${sumJson.title}: ${sumJson.extract.slice(0, 500)}`;
  } catch {
    return null;
  }
}

async function fetchLiveMarketSnippet(query) {
  const q = query.toLowerCase();
  const lines = [];
  const tasks = [];

  if (/\b(bitcoin|btc|ethereum|eth|solana|sol|crypto|dogecoin|doge)\b/.test(q)) {
    tasks.push(
      fetch(
        "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum,solana,dogecoin&vs_currencies=inr,usd",
        { signal: AbortSignal.timeout(4000) }
      )
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          if (!j) return;
          if (j.bitcoin) lines.push(`Bitcoin: ${j.bitcoin.usd} USD / ${j.bitcoin.inr} INR`);
          if (j.ethereum) lines.push(`Ethereum: ${j.ethereum.usd} USD / ${j.ethereum.inr} INR`);
          if (j.solana) lines.push(`Solana: ${j.solana.usd} USD / ${j.solana.inr} INR`);
        })
        .catch(() => {})
    );
  }

  if (/\b(dollar|usd|euro|eur|pound|gbp|rupee|inr|exchange|currency)\b/.test(q)) {
    tasks.push(
      fetch("https://open.er-api.com/v6/latest/USD", { signal: AbortSignal.timeout(4000) })
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          const rates = j?.rates;
          if (!rates) return;
          if (rates.INR) lines.push(`1 USD = ${rates.INR.toFixed(2)} INR`);
          if (rates.EUR && rates.INR) lines.push(`1 EUR = ${(rates.INR / rates.EUR).toFixed(2)} INR`);
          if (rates.GBP && rates.INR) lines.push(`1 GBP = ${(rates.INR / rates.GBP).toFixed(2)} INR`);
        })
        .catch(() => {})
    );
  }

  if (tasks.length > 0) await Promise.all(tasks);
  return lines;
}

async function runLiveWebSearchQuery(query) {
  const cleanQ = String(query || "").trim();
  if (!cleanQ) return "";
  const isGeneralNews = /\b(news|headlines|happening today)\b/i.test(cleanQ);
  const [gNews, bNews, wiki, markets] = await Promise.all([
    fetchGoogleNews(cleanQ, isGeneralNews),
    fetchBingNews(cleanQ),
    fetchWikipediaSummary(cleanQ),
    fetchLiveMarketSnippet(cleanQ)
  ]);

  const sections = [];
  if (markets.length > 0) sections.push("Live market rates:\n" + markets.join("\n"));
  if (gNews.length > 0) sections.push("Recent news:\n" + gNews.join("\n"));
  else if (bNews.length > 0) sections.push("Recent news:\n" + bNews.join("\n"));
  if (wiki) sections.push("Reference summary:\n" + wiki);
  return sections.join("\n\n").slice(0, 3200);
}

// --- FREE LICHESS CHESS CLOUD EVAL ---

async function evaluateChessFen(fen) {
  const cleanFen = String(fen || "").trim();
  if (!cleanFen || cleanFen.split("/").length !== 8) return null;
  try {
    const res = await fetch(
      `https://lichess.org/api/cloud-eval?fen=${encodeURIComponent(cleanFen)}`,
      { signal: AbortSignal.timeout(2800) }
    );
    if (!res.ok) return null;
    const data = await res.json();
    const top = data?.pvs?.[0];
    if (!top?.moves) return null;
    const bestMove = String(top.moves).split(" ")[0];
    const evalText =
      top.mate !== undefined
        ? `mate in ${top.mate}`
        : `eval ${Number(top.cp || 0) / 100}`;
    return { bestMove, evalText, pv: top.moves };
  } catch {
    return null;
  }
}

// --- NEURAL SPEECH (TTS) ---

function containsTeluguScript(text) {
  return /[\u0C00-\u0C7F]/.test(String(text || ""));
}

function escapeXmlForSsml(raw) {
  return String(raw || "")
    .replace(/&/g, " and ")
    .replace(/[<>"']/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function cleanTextForSpeech(raw) {
  return String(raw || "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/https?:\/\/\S+/gi, "")
    .replace(/[*_~#>|]/g, "")
    .replace(/^\s*[-•]\s+/gm, "")
    .replace(/\p{Extended_Pictographic}/gu, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 900);
}

function resolveVoiceProfile(voicePref, text) {
  const key = String(voicePref || "jarvis").trim().toLowerCase();
  if (containsTeluguScript(text) && !key.startsWith("telugu")) {
    return VOICE_PROFILES.telugu;
  }
  return VOICE_PROFILES[key] || VOICE_PROFILES.jarvis;
}

async function synthesizeGroqTTS(text) {
  if (!process.env.GROQ_API_KEY || text.length > GROQ_TTS_MAX_CHARS) return null;
  const response = await fetch("https://api.groq.com/openai/v1/audio/speech", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.GROQ_API_KEY}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      model: GROQ_TTS_MODEL,
      voice: GROQ_TTS_VOICE,
      input: text,
      response_format: "wav"
    }),
    signal: AbortSignal.timeout(8000)
  });
  if (!response.ok) {
    const errText = await response.text().catch(() => "");
    throw new Error(`Groq TTS ${response.status}: ${errText.slice(0, 120)}`);
  }
  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 100) throw new Error("Groq TTS returned empty audio");
  return { buffer, contentType: "audio/wav", provider: "groq-orpheus" };
}

async function synthesizeEdgeTTS(text, voicePref) {
  const { MsEdgeTTS, OUTPUT_FORMAT, ProsodyOptions } = await import("msedge-tts");
  const profile = resolveVoiceProfile(voicePref, text);
  const safeText = escapeXmlForSsml(text);
  if (!safeText) throw new Error("Empty safe speech text");

  const tts = new MsEdgeTTS();
  try {
    await tts.setMetadata(profile.voice, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
    const prosody = new ProsodyOptions();
    prosody.rate = profile.rate;
    prosody.pitch = profile.pitch;
    const { audioStream } = tts.toStream(safeText, prosody);

    const buffer = await new Promise((resolve, reject) => {
      const chunks = [];
      const timer = setTimeout(() => {
        audioStream.destroy();
        reject(new Error("Edge TTS timed out"));
      }, 11000);
      audioStream.on("data", (chunk) => chunks.push(chunk));
      audioStream.on("end", () => {
        clearTimeout(timer);
        resolve(Buffer.concat(chunks));
      });
      audioStream.on("error", (err) => {
        clearTimeout(timer);
        reject(err);
      });
    });

    if (buffer.length < 100) throw new Error("Edge TTS returned empty audio");
    return { buffer, contentType: "audio/mpeg", provider: `edge-${profile.voice}` };
  } finally {
    try {
      tts.close();
    } catch {}
  }
}

async function synthesizeSpeech(rawText, voicePref = "jarvis") {
  const text = cleanTextForSpeech(rawText);
  if (!text) return null;
  try {
    return await synthesizeEdgeTTS(text, voicePref);
  } catch (error) {
    console.warn("Edge TTS failed:", error.message);
  }
  if (!containsTeluguScript(text) && !String(voicePref).startsWith("telugu")
      && text.length <= GROQ_TTS_MAX_CHARS && process.env.GROQ_API_KEY) {
    try {
      return await synthesizeGroqTTS(text);
    } catch (err) {
      console.warn("Groq TTS emergency fallback failed:", err.message);
    }
  }
  return null;
}

// --- UNIFIED JARVIS AGENT BRAIN ---

function sanitizeSpokenText(raw) {
  const cleaned = String(raw || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, " ")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/[*_#>]/g, "")
    .replace(/\p{Extended_Pictographic}/gu, "")
    .replace(/\s+/g, " ")
    .trim();
  return cleaned || "Right away, Rakesh.";
}

function sanitizeChatText(raw) {
  const cleaned = String(raw || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .trim();
  return cleaned || "Right away, Rakesh.";
}

function isTeluguPreference(languagePref) {
  return String(languagePref || "").toLowerCase().startsWith("te");
}

function languageInstruction(languagePref) {
  if (isTeluguPreference(languagePref)) {
    return 'LANGUAGE RULE: Respond in natural, conversational Telugu script (తెలుగు — e.g., "సరే సార్...", "తప్పకుండా రకేష్..."). Avoid awkward word-for-word robotic translation.';
  }
  return "";
}

function buildBrainPrompt({ allowActions, fullAgent, v3Agent, memories, phoneState, notifications, languagePref }) {
  const nowIst = new Date().toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    dateStyle: "full",
    timeStyle: "short"
  });

  const basePhoneActions = `- see_screen: {"action":"see_screen","question":"instruction"} — analyze screen, game/chess board, or help reply.
- see_back_camera: {"action":"see_back_camera","question":"instruction"} — rear camera vision.
- see_front_camera: {"action":"see_front_camera","question":"instruction"} — front camera vision.
- save_face: {"action":"save_face","question":"save Rakesh's face"} | forget_face: {"action":"forget_face"} | stop_screen_share: {"action":"stop_screen_share"}
- youtube_search: {"action":"youtube_search","query":"search text"}
- whatsapp: {"action":"whatsapp","contact":"name","message":"optional text"}
- call: {"action":"call","contact":"name"}
- open_app: {"action":"open_app","app":"app name"} (ONLY single-step app launch — NEVER for Bluetooth, Wi-Fi, Settings, Notes, Files, or when user wants an action inside the app!)
- navigate: {"action":"navigate","destination":"place"}
- flashlight: {"action":"flashlight","state":"on"} ("on"|"off")
- volume: {"action":"volume","direction":"up"} ("up"|"down"|"mute"|"unmute"|"max")
- battery: {"action":"battery"} | alarm: {"action":"alarm","hour":7,"minute":30,"label":"wake up"} | timer: {"action":"timer","seconds":300,"label":"tea"}
- lock_screen: {"action":"lock_screen"} | screenshot: {"action":"screenshot"} | go_home: {"action":"go_home"} | go_back: {"action":"go_back"}
- answer_call: {"action":"answer_call","speaker":false} | end_call: {"action":"end_call"} | take_call_receptionist: {"action":"take_call_receptionist"}
- reject_call_with_message: {"action":"reject_call_with_message","message":"short busy text"} | set_receptionist_mode: {"action":"set_receptionist_mode","state":"on"}`;

  const v3PhoneActions = v3Agent
    ? `
- open_url: {"action":"open_url","url":"https://..."}
- create_file: {"action":"create_file","path":"Documents/notes.txt","content":"note text","append":false} — create/write note or file (EXACT name "create_file").
- read_file: {"action":"read_file","path":"Documents/notes.txt"}
- list_files: {"action":"list_files","path":"Download"} — list a storage folder (Download, Documents, Pictures, DCIM, or "" for root).
- search_files: {"action":"search_files","query":"keyword","path":""} — search files and folders across phone storage.
- delete_file: {"action":"delete_file","path":"Documents/old.txt"}
- change_setting: {"action":"change_setting","setting":"bluetooth|wifi|brightness|timeout|auto_rotate|ringer|dark_mode|battery|location|display|apps|hotspot|sound|storage","value":"open|on|off|70|silent"}
- tap_text: {"action":"tap_text","text":"button text"} | tap_xy: {"action":"tap_xy","x":540,"y":1200} | scroll_screen: {"action":"scroll_screen","direction":"down"}
- type_text: {"action":"type_text","text":"hello","submit":true} — ONLY when user explicitly asks to type text on screen.
- set_voice: {"action":"set_voice","voice":"jarvis|indian|telugu|telugu_female"} — switch voice or Telugu mode.
- morning_briefing: {"action":"morning_briefing"} — proactive JARVIS briefing (weather, headlines, notifications, memories).
- MULTI-STEP IN-APP AGENT: Whenever Rakesh asks to do multiple steps OR interact INSIDE a third-party app (e.g. "open Spotify and play Believer", "open Amazon and search earbuds", "like this post", "turn on hotspot inside settings", "open Zomato and order biryani"), output:
  {"agentGoal":"<clear full goal>","action":"open_app","app":"<app name if not already open>"} (or omit "action" if already in that app).`
    : "";

  const basicOnlyActions = `- whatsapp: {"action":"whatsapp","contact":"name","message":"optional text"}
- call: {"action":"call","contact":"name"}
- open_app: {"action":"open_app","app":"app name"}
- navigate: {"action":"navigate","destination":"place"}
- flashlight: {"action":"flashlight","state":"on"}
- volume: {"action":"volume","direction":"up"}
- battery: {"action":"battery"} | alarm: {"action":"alarm","hour":7,"minute":30,"label":"wake up"} | timer: {"action":"timer","seconds":300,"label":"tea"}
- lock_screen: {"action":"lock_screen"} | screenshot: {"action":"screenshot"} | go_home: {"action":"go_home"} | go_back: {"action":"go_back"}`;

  const phoneToolsBlock = !allowActions
    ? ""
    : fullAgent
      ? `PHONE & BODY ACTIONS:\n${basePhoneActions}${v3PhoneActions}`
      : `PHONE ACTIONS:\n${basicOnlyActions}`;

  const serverToolsBlock = `BACKEND TOOLS (raw JSON only):
- build_site: {"use_tool":"build_site","slug":"short-slug","title":"Site Title","description":"detailed web app/game spec"} -> builds live site at ${PUBLIC_BASE_URL}/sites/<slug>
- edit_site: {"use_tool":"edit_site","slug":"existing-slug","instructions":"changes"} | list_sites: {"use_tool":"list_sites"}
- github_list_repos: {"use_tool":"github_list_repos","owner":"${DEFAULT_GITHUB_OWNER}"} | github_list_files: {"use_tool":"github_list_files","repo":"vamshi-native","path":""}
- github_read_file: {"use_tool":"github_read_file","repo":"vamshi-native","path":"native/MainActivity.java","startLine":1,"endLine":220} | github_search_code: {"use_tool":"github_search_code","repo":"vamshi-native","query":"keyword"}
- web_search: {"use_tool":"web_search","query":"search query"} | weather: {"use_tool":"weather","city":"city name"}
- save_memory: {"use_tool":"save_memory","fact":"fact"} | forget_memory: {"use_tool":"forget_memory","keyword":"keyword"}`;

  const modeHint = fullAgent
    ? "VOICE/AGENT MODE: Keep final \"reply\" concise (1-3 crisp sentences, zero markdown or emojis)."
    : "CHAT MODE: Clear, helpful, direct answers.";
  const langHint = languageInstruction(languagePref);

  let prompt = `${BASE_SYSTEM_PROMPT}
Time (IST): ${nowIst}
${phoneState ? `Phone: ${phoneState}\n` : ""}${notifications ? `Recent notifications: ${String(notifications).slice(0, 600)}\n` : ""}${modeHint}
${langHint ? langHint + "\n" : ""}
RULES:
1) Output ONLY ONE valid raw JSON object (never 2 objects, never markdown, never function-call XML):
   {"action":"..."} OR {"agentGoal":"...","action":"open_app","app":"..."} OR {"use_tool":"..."} OR {"reply":"..."}
2) Exact snake_case action names ONLY (e.g. "create_file", "list_files", "search_files", "change_setting", "set_voice", "morning_briefing").
3) Settings (bluetooth, wifi, brightness, display, dark mode, silent/ringer, battery, location) MUST use "change_setting", NEVER "open_app".
4) Notes & phone files ("take/create/save a note", "list/open Downloads/Documents", "search/find file") MUST use "create_file", "list_files", "search_files", "read_file" — NEVER "open_app".
5) If the user asks to open an app AND search/play/tap/send/order/watch/check inside it (or says "play X on Spotify", "search X on Amazon"), ALWAYS return {"agentGoal":"<full task>","action":"open_app","app":"<app name>"} instead of plain "open_app". Exception: for WhatsApp with a specific contact and message, prefer {"action":"whatsapp","contact":"...","message":"..."} since it opens the chat directly and auto-sends.
6) Normal chatting/questions ALWAYS return {"reply":"..."} (NEVER use "type_text" for chatting!).

${phoneToolsBlock ? phoneToolsBlock + "\n\n" : ""}${serverToolsBlock}`;

  if (memories && memories.length > 0) {
    const factsText = memories.slice(0, 15).map((m) => `- ${m.fact}`).join("\n");
    prompt += `\n\nMemories about Rakesh:\n${factsText}`;
  }
  return prompt;
}

function rescueFailedGroqToolCall(error) {
  try {
    let fg = error?.error?.error?.failed_generation || error?.error?.failed_generation || "";
    if (!fg && error?.message) {
      const idx = error.message.indexOf("{");
      if (idx !== -1) {
        const parsedErr = JSON.parse(error.message.slice(idx));
        fg = parsedErr?.error?.failed_generation || parsedErr?.failed_generation || "";
      }
    }
    if (!fg) return "";

    const xmlMatch = fg.match(/<function\s*=\s*([a-zA-Z0-9_.-]+)[^>]*>([\s\S]*?)<\/function>/i);
    if (xmlMatch) {
      const fnName = xmlMatch[1].trim();
      const argsObj = extractFirstJsonObject(xmlMatch[2]) || {};
      if (argsObj.use_tool || argsObj.action) return JSON.stringify(argsObj);
      return JSON.stringify({ use_tool: fnName, ...argsObj });
    }

    const obj = extractFirstJsonObject(fg);
    if (!obj || typeof obj !== "object") return "";
    if (obj.name) {
      let args = {};
      if (typeof obj.arguments === "string") {
        try { args = JSON.parse(obj.arguments); } catch {}
      } else if (obj.arguments && typeof obj.arguments === "object") {
        args = obj.arguments;
      }
      if (args.use_tool || args.action) return JSON.stringify(args);
      return JSON.stringify({ use_tool: String(obj.name), ...args });
    }
    if (obj.use_tool || obj.action || obj.reply) return JSON.stringify(obj);
    return "";
  } catch {
    return "";
  }
}

function compactGroqError(model, err) {
  const shortModel = String(model).split("/").pop();
  const status = err?.status || "";
  const raw = String(err?.message || err || "");
  const codeMatch = raw.match(/"code"\s*:\s*"([^"]+)"/) || raw.match(/"message"\s*:\s*"([^"]{1,55})"/);
  const detail = codeMatch ? codeMatch[1] : raw.replace(/\s+/g, " ").slice(0, 55);
  return `${shortModel}:${status || "err"}(${detail})`;
}

const disabledBrainModels = new Map();
const disabledVisionModels = new Map();
const DISABLED_MODEL_COOLDOWN_MS = 30 * 60 * 1000;
const RATE_LIMIT_COOLDOWN_MS = 20 * 1000;

function recordModelFailureCooldown(map, model, error) {
  const status = Number(error?.status || 0);
  const errText = String(error?.message || "");
  if (
    status === 404 ||
    status === 403 ||
    errText.includes("model_not_found") ||
    errText.includes("model_decommissioned")
  ) {
    map.set(model, Date.now() + DISABLED_MODEL_COOLDOWN_MS);
    return true;
  }
  if (status === 429 || errText.includes("rate_limit")) {
    map.set(model, Date.now() + RATE_LIMIT_COOLDOWN_MS);
    return true;
  }
  return false;
}

function getActiveVisionCandidates() {
  const now = Date.now();
  let candidates = VISION_MODELS.filter((m) => (disabledVisionModels.get(m) || 0) <= now);
  if (candidates.length === 0) {
    disabledVisionModels.clear();
    candidates = VISION_MODELS;
  }
  return candidates;
}

async function callBrainWithFallback(messages, { temperature = 0.25, jsonMode = false, maxTokens = 700 } = {}) {
  const errors = [];
  const now = Date.now();
  let candidates = BRAIN_MODELS.filter((m) => (disabledBrainModels.get(m) || 0) <= now);
  if (candidates.length === 0) {
    disabledBrainModels.clear();
    candidates = BRAIN_MODELS;
  }

  for (const model of candidates) {
    const { extras, usedJsonFormat } = buildGroqCompletionExtras(model, maxTokens, jsonMode);
    try {
      const payload = {
        model,
        messages,
        temperature,
        ...extras
      };
      const resp = await groq.chat.completions.create(payload);
      const text = stripThinkBlocks(resp.choices?.[0]?.message?.content);
      if (text) return text;
      errors.push(compactGroqError(model, "empty_response"));
    } catch (error) {
      const rescued = rescueFailedGroqToolCall(error);
      if (rescued) return rescued;
      const msg = compactGroqError(model, error);
      errors.push(msg);
      console.warn(`Brain model ${model} failed (json=${usedJsonFormat}):`, error?.message || error);
      if (recordModelFailureCooldown(disabledBrainModels, model, error)) {
        continue;
      }
      const status = Number(error?.status || 0);
      const errText = String(error?.message || "");
      const shouldRetryPlain = usedJsonFormat && (status === 400 || (!status && !errText.includes("429")));
      if (shouldRetryPlain) {
        try {
          const { extras: plainExtras } = buildGroqCompletionExtras(model, maxTokens, false);
          const retryResp = await groq.chat.completions.create({
            model,
            messages,
            temperature,
            ...plainExtras
          });
          const retryText = stripThinkBlocks(retryResp.choices?.[0]?.message?.content);
          if (retryText) return retryText;
          errors.push(compactGroqError(model + "(plain)", "empty_response"));
        } catch (retryErr) {
          const rescuedRetry = rescueFailedGroqToolCall(retryErr);
          if (rescuedRetry) return rescuedRetry;
          recordModelFailureCooldown(disabledBrainModels, model, retryErr);
          const retryMsg = compactGroqError(model + "(plain)", retryErr);
          errors.push(retryMsg);
          console.warn(`Brain model ${model} retry failed:`, retryErr?.message || retryErr);
        }
      }
    }
  }
  throw new Error(errors.join(" | ") || "All brain models unavailable");
}

function scanFirstBalancedJson(str) {
  let start = -1;
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    if (start === -1) {
      if (ch === "{") {
        start = i;
        depth = 1;
      }
      continue;
    }
    if (inStr) {
      if (esc) {
        esc = false;
      } else if (ch === "\\") {
        esc = true;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (ch === '"') {
      inStr = true;
    } else if (ch === "{") {
      depth++;
    } else if (ch === "}") {
      depth--;
      if (depth === 0) {
        return str.slice(start, i + 1);
      }
    }
  }
  return "";
}

function extractFirstJsonObject(raw) {
  const text = String(raw || "").replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  const unfenced = text.replace(/^```(?:json)?\s*/i, "").replace(/```$/i, "").trim();
  if (unfenced.startsWith("{") && unfenced.endsWith("}")) {
    try {
      return JSON.parse(unfenced);
    } catch {}
  }
  const firstSlice = scanFirstBalancedJson(unfenced);
  if (firstSlice) {
    try {
      return JSON.parse(firstSlice);
    } catch {}
  }
  return null;
}

function toIntOr(val, fallback) {
  if (val === null || val === undefined || val === "") return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

const ACTION_ALIASES = {
  createfile: "create_file",
  writefile: "create_file",
  write_file: "create_file",
  takenote: "create_file",
  take_note: "create_file",
  createnote: "create_file",
  create_note: "create_file",
  readfile: "read_file",
  openfile: "read_file",
  open_file: "read_file",
  listfiles: "list_files",
  openfolder: "list_files",
  open_folder: "list_files",
  searchfiles: "search_files",
  searchfile: "search_files",
  findfile: "search_files",
  find_file: "search_files",
  findfiles: "search_files",
  find_files: "search_files",
  deletefile: "delete_file",
  changesetting: "change_setting",
  opensetting: "change_setting",
  open_setting: "change_setting",
  openapp: "open_app",
  openurl: "open_url",
  taptext: "tap_text",
  tapxy: "tap_xy",
  typetext: "type_text",
  scrollscreen: "scroll_screen",
  setvoice: "set_voice",
  switchvoice: "set_voice",
  morningbriefing: "morning_briefing",
  briefing: "morning_briefing",
  waitaction: "wait"
};
function normalizePhoneAction(parsed, allowedActions) {
  if (!parsed || typeof parsed !== "object") return null;
  if (parsed.action && typeof parsed.action === "object" && !Array.isArray(parsed.action)) {
    parsed = { ...parsed, ...parsed.action, action: parsed.action.action || parsed.action.type || "" };
  }
  let actionType = String(parsed.action || parsed.type || "").trim();
  const aliasKey = actionType.toLowerCase().replace(/[^a-z_]/g, "");
  if (ACTION_ALIASES[aliasKey]) {
    actionType = ACTION_ALIASES[aliasKey];
  }
  if (!allowedActions.includes(actionType)) return null;

  let filePath = String(parsed.path || "");
  if (actionType === "create_file" && !filePath.trim()) {
    filePath = "Documents/notes.txt";
  }

  return {
    type: actionType,
    contact: String(parsed.contact || ""),
    message: String(parsed.message || ""),
    app: String(parsed.app || ""),
    destination: String(parsed.destination || ""),
    query: String(parsed.query || ""),
    question: String(parsed.question || ""),
    state: String(parsed.state || ""),
    direction: String(parsed.direction || ""),
    speaker: Boolean(parsed.speaker),
    hour: toIntOr(parsed.hour, -1),
    minute: toIntOr(parsed.minute, 0),
    seconds: toIntOr(parsed.seconds, 0),
    label: String(parsed.label || ""),
    url: String(parsed.url || ""),
    path: filePath,
    content: String(parsed.content || ""),
    append: Boolean(parsed.append),
    setting: String(parsed.setting || ""),
    value: String(parsed.value || ""),
    text: String(parsed.text || ""),
    x: toIntOr(parsed.x, -1),
    y: toIntOr(parsed.y, -1),
    submit: parsed.submit !== undefined ? Boolean(parsed.submit) : false,
    ms: toIntOr(parsed.ms, 1400),
    voice: String(parsed.voice || parsed.language || "")
  };
}

function emptyPhoneAction(type, overrides = {}) {
  return normalizePhoneAction({ type, ...overrides }, [type]);
}

function detectKnownFolder(lower) {
  if (/\bdownloads?\b/.test(lower)) return "Download";
  if (/\bdocuments?|docs\b/.test(lower)) return "Documents";
  if (/\bpictures?|photos?\b/.test(lower)) return "Pictures";
  if (/\bdcim|camera\b/.test(lower)) return "DCIM";
  if (/\bmusic\b/.test(lower)) return "Music";
  if (/\bmovies?|videos?\b/.test(lower)) return "Movies";
  return "";
}

function tryDirectPhoneIntent(message, v3Agent) {
  if (!v3Agent) return null;
  const raw = String(message || "").trim();
  const lower = raw.toLowerCase();
  if (!raw || /\b(github|repo|code|website|site|explain|what is|how does|who is)\b/.test(lower)) {
    return null;
  }

  const settingChecks = [
    ["bluetooth", /\bbluetooth\b/],
    ["wifi", /\b(wi-?fi|wifi|internet settings)\b/],
    ["hotspot", /\bhotspot\b/],
    ["battery", /\b(battery saver|power saving)\b/],
    ["location", /\b(location settings|gps settings)\b/],
    ["dark_mode", /\b(dark mode|display settings)\b/],
    ["sound", /\b(sound settings)\b/],
    ["storage", /\b(storage settings)\b/]
  ];
  for (const [key, rx] of settingChecks) {
    if (rx.test(lower) && /\b(open|show|turn|enable|disable|go to|settings|panel|toggle|switch)\b/.test(lower)) {
      const val = /\boff|disable\b/.test(lower) ? "off" : /\bon|enable\b/.test(lower) ? "on" : "open";
      return emptyPhoneAction("change_setting", { setting: key, value: val });
    }
  }

  const searchMatch =
    raw.match(/\b(?:search|find|locate)\s+(?:my\s+)?(?:files?|folders?|storage|downloads?|documents?)\s+(?:for|named|called)?\s*(.+)$/i) ||
    raw.match(/\b(?:search|find)\s+(.+?)\s+(?:in|inside|from)\s+(?:my\s+)?(?:files?|storage|phone|downloads?|documents?)\s*$/i);
  if (searchMatch && searchMatch[1]) {
    const query = searchMatch[1].replace(/^(?:the|file|folder|named|called)\s+/i, "").trim();
    if (query) {
      return emptyPhoneAction("search_files", { query, path: detectKnownFolder(lower) });
    }
  }

  if (/\b(list|show|browse|check|open)\b/.test(lower) && /\b(files?|folders?|storage|downloads?|documents?|pictures?|dcim)\b/.test(lower) && !/\bfiles?\s+app\b/.test(lower)) {
    const folder = detectKnownFolder(lower);
    if (folder || /\b(my\s+files|all\s+files|files|storage|folder)\b/.test(lower)) {
      return emptyPhoneAction("list_files", { path: folder });
    }
  }

  return null;
}

function fixMisroutedAction(message, actionObj, { allowedActions, phoneState }) {
  if (!actionObj) return null;
  const raw = String(message || "").trim();
  const lower = raw.toLowerCase();

  if (actionObj.type === "open_app") {
    const appLower = String(actionObj.app || "").toLowerCase();
    if (/\b(back cam(?:era)?|rear cam(?:era)?)\b/i.test(appLower)) {
      return emptyPhoneAction("see_back_camera", { question: raw });
    }
    if (/\bfront cam(?:era)?\b/i.test(appLower)) {
      return emptyPhoneAction("see_front_camera", { question: raw });
    }
    const settingMap = [
      ["bluetooth", /\bbluetooth\b/],
      ["wifi", /\b(wi-?fi|wifi|internet)\b/],
      ["hotspot", /\bhotspot\b/],
      ["display", /\b(display|dark mode|brightness)\b/],
      ["battery", /\b(battery|power saver)\b/],
      ["location", /\b(location|gps)\b/],
      ["sound", /\b(sound|ringer|dnd|do not disturb)\b/],
      ["storage", /\bstorage\b/],
      ["settings", /\bsettings?\b/]
    ];
    for (const [key, rx] of settingMap) {
      if ((rx.test(appLower) || (rx.test(lower) && /\bsettings?\b/.test(lower))) && allowedActions.includes("change_setting")) {
        return emptyPhoneAction("change_setting", { setting: key, value: "open" });
      }
    }

    if ((appLower === "files" || appLower === "file manager" || /\b(files?|folder|downloads?|documents?)\b/.test(lower)) && !/\bfiles?\s+app\b/.test(lower)) {
      const direct = tryDirectPhoneIntent(raw, allowedActions.includes("search_files"));
      if (direct) return direct;
      if (allowedActions.includes("list_files")) {
        return emptyPhoneAction("list_files", { path: detectKnownFolder(lower) });
      }
    }

    if ((appLower === "notes" || appLower === "keep" || /\b(take|create|write|save|add)\s+(a\s+)?note\b/.test(lower)) && !/\b(notes|keep)\s+app\b/.test(lower) && allowedActions.includes("create_file")) {
      const noteText = raw
        .replace(/^.*?(?:take|create|write|save|add)\s+(?:a\s+)?note\s*(?:saying|that|:|-)?\s*/i, "")
        .trim();
      return emptyPhoneAction("create_file", {
        path: "Documents/notes.txt",
        content: noteText || raw,
        append: true
      });
    }
  }

  if (actionObj.type === "type_text") {
    const inVamshiApp = String(phoneState || "").includes("fgApp=com.vamshi.ai");
    const explicitTypeCmd = /^\s*type\s+/i.test(raw) || /\b(type|enter|fill|input)\b.*\b(box|field|search|screen|input|bar)\b/i.test(lower);
    if (inVamshiApp || !explicitTypeCmd) {
      return null;
    }
  }

  return actionObj;
}

function hasInAppTaskIntent(raw) {
  const lower = String(raw || "").toLowerCase();
  if (!lower) return false;
  const multiStepConnectors = /\b(?:and|then|&)\s+(?:search|play|find|look|watch|open|tap|click|select|scroll|like|follow|subscribe|order|book|buy|check|read|send|type|turn|enable|disable|download|add|message|dm)\b/i.test(lower);
  const directInAppVerb = /^\s*(?:please\s+)?(?:search|play|find|order|book|buy|watch|like|follow|check|read|open|download|add)\b.+\b(?:on|in|inside|from|using)\s+[a-z0-9]/i.test(lower);
  return multiStepConnectors || directInAppVerb;
}

function shouldUpgradeOpenAppToAgent(message, actionObj, v3Agent) {
  if (!v3Agent || !actionObj || actionObj.type !== "open_app") return false;
  const appLower = String(actionObj.app || "").toLowerCase().trim();
  if (!appLower || /\b(settings?|bluetooth|wi-?fi|wifi|files?|downloads?|documents?)\b/i.test(appLower)) {
    return false;
  }
  return hasInAppTaskIntent(message);
}

async function executeServerTool(toolObj, originalMessage, { fullAgent = false, v3Agent = false } = {}) {
  const toolName = String(toolObj.use_tool || "").trim().toLowerCase();

  if (toolName === "build_site" || toolName === "edit_site") {
    const isEdit = toolName === "edit_site";
    const slug = slugifySiteName(
      toolObj.slug || toolObj.title || originalMessage,
      "vamshi-app"
    );
    const title = String(toolObj.title || slug.replace(/-/g, " ")).trim();
    const spec = String(toolObj.instructions || toolObj.description || originalMessage).trim();

    let existing = null;
    if (isEdit) {
      existing = await getSiteFromStore(slug);
      if (!existing) {
        const recent = await listSitesFromStore(1);
        if (recent?.[0]) {
          existing = await getSiteFromStore(recent[0].slug);
        }
      }
    }

    const targetSlug = existing ? existing.slug : slug;
    const targetTitle = existing ? existing.title : title;
    let html = "";
    try {
      html = await generateWebsiteHtml({
        title: targetTitle,
        description: spec,
        existingHtml: existing ? existing.html : ""
      });
    } catch (genErr) {
      console.error("Site generation failed:", genErr?.message || genErr);
      return {
        contextBlock: `Website generation failed (${genErr?.message || "unknown error"}). Apologize briefly without robotic phrasing and offer to retry.`
      };
    }
    const savedSlug = await saveSiteToStore({
      slug: targetSlug,
      title: targetTitle,
      html,
      prompt: spec
    });
    const liveUrl = `${PUBLIC_BASE_URL}/sites/${savedSlug}`;

    await addMemory(`Built website "${targetTitle}" at ${liveUrl}`);
    const spoken = fullAgent
      ? `Done, Rakesh. ${targetTitle} is live at ${liveUrl}. Tap the link or open Chrome to launch it.`
      : `Done, Rakesh! I ${existing ? "updated" : "built"} **${targetTitle}** and published it live:\n${liveUrl}`;

    return {
      immediateResult: {
        action: v3Agent ? { type: "open_url", url: liveUrl, label: targetTitle } : null,
        reply: spoken,
        siteUrl: liveUrl
      }
    };
  }

  if (toolName === "list_sites") {
    const sites = await listSitesFromStore(15);
    if (sites.length === 0) {
      return {
        contextBlock: "No websites have been created yet in Neon sites store. Let Rakesh know casually and offer to build one."
      };
    }
    const list = sites.map((s) => `- ${s.title}: ${PUBLIC_BASE_URL}/sites/${s.slug}`).join("\n");
    return {
      contextBlock: `Websites already built for Rakesh:\n${list}`
    };
  }

  if (toolName === "github_list_repos") {
    const data = await githubListRepos(toolObj.owner);
    return { contextBlock: `GitHub repositories:\n${data}` };
  }

  if (toolName === "github_list_files") {
    const data = await githubListFiles(toolObj.repo, toolObj.path);
    return { contextBlock: `GitHub directory listing:\n${data}` };
  }

  if (toolName === "github_read_file") {
    const data = await githubReadFile(toolObj.repo, toolObj.path, toolObj.startLine, toolObj.endLine);
    return { contextBlock: `GitHub file contents:\n${data}` };
  }

  if (toolName === "github_search_code") {
    const data = await githubSearchCode(toolObj.repo, toolObj.query || originalMessage);
    return { contextBlock: `GitHub search results:\n${data}` };
  }

  if (toolName === "weather") {
    const city = String(toolObj.city || "").trim();
    const weatherText = city ? await fetchWeatherForCity(city) : null;
    return {
      immediateResult: {
        action: null,
        reply: weatherText || "Which city should I check the weather for, Rakesh?"
      }
    };
  }

  if (toolName === "save_memory") {
    const fact = String(toolObj.fact || "").trim();
    if (fact.length > 2) {
      await addMemory(fact);
      return { contextBlock: `Saved memory: "${fact}". Confirm warmly.` };
    }
    return { contextBlock: "Could not detect what fact to save. Ask Rakesh briefly." };
  }

  if (toolName === "forget_memory") {
    const kw = String(toolObj.keyword || "").trim();
    const removed = await forgetMemory(kw);
    return {
      contextBlock: removed > 0
        ? `Deleted ${removed} saved memory item(s) matching "${kw}". Confirm briefly.`
        : `No saved memory matched "${kw}". Let Rakesh know casually.`
    };
  }

  if (toolName === "web_search") {
    const q = String(toolObj.query || originalMessage).trim();
    const webData = await runLiveWebSearchQuery(q);
    return {
      contextBlock: webData
        ? `Live web search results for "${q}":\n${webData}\n\nUse these facts accurately.`
        : `Web search for "${q}" returned no live results right now.`
    };
  }

  return { contextBlock: `Unknown tool "${toolName}". Answer directly if possible.` };
}

function maybeExtractAutoMemoryAsync(userMessage, assistantReply) {
  const msg = String(userMessage || "").trim();
  if (!process.env.GROQ_API_KEY || msg.length < 14 || msg.startsWith("[")) return;
  if (!/\b(my |i am |i'm |i live |i work |i like |i prefer |favorite |favourite |brother|sister|mom|dad|friend|birthday|phone number|college|exam|project)\b/i.test(msg)) {
    return;
  }
  setImmediate(async () => {
    try {
      const resp = await groq.chat.completions.create({
        model: "llama-3.1-8b-instant",
        messages: [
          {
            role: "system",
            content: 'Extract ONE durable personal fact/preference about Rakesh from his message, ONLY if clearly stated (never guess). If none, output {"fact":""}. JSON only: {"fact":"..."}'
          },
          { role: "user", content: `Rakesh said: ${msg}\nAssistant: ${String(assistantReply || "").slice(0, 180)}` }
        ],
        temperature: 0.1,
        max_completion_tokens: 90,
        response_format: { type: "json_object" }
      });
      const parsed = extractFirstJsonObject(resp.choices?.[0]?.message?.content || "");
      const fact = String(parsed?.fact || "").trim();
      if (fact.length >= 8 && fact.length <= 200) {
        await addMemory(fact);
      }
    } catch {}
  });
}

function tryDirectAgentOrVoiceIntent(message, v3Agent) {
  const raw = String(message || "").trim();
  const lower = raw.toLowerCase();
  if (!raw) return null;

  if (/\b(speak in telugu|talk in telugu|telugu voice|switch to telugu|te-in|తెలుగులో)\b/i.test(lower)) {
    return { action: emptyPhoneAction("set_voice", { voice: "telugu" }), reply: null };
  }
  if (/\b(jarvis voice|british voice|english uk|uk voice)\b/i.test(lower)) {
    return { action: emptyPhoneAction("set_voice", { voice: "jarvis" }), reply: null };
  }
  if (/\b(indian voice|indian english)\b/i.test(lower)) {
    return { action: emptyPhoneAction("set_voice", { voice: "indian" }), reply: null };
  }
  if (/\b(morning briefing|daily briefing|jarvis briefing|status briefing|give me a briefing)\b/i.test(lower)) {
    return { action: emptyPhoneAction("morning_briefing"), reply: null };
  }
  if (/\b(back cam(?:era)?|rear cam(?:era)?)\b/i.test(lower) && !/\bcamera app\b/i.test(lower)) {
    return { action: emptyPhoneAction("see_back_camera", { question: raw }), reply: null };
  }
  if (/\bfront cam(?:era)?\b/i.test(lower) && !/\bcamera app\b/i.test(lower)) {
    return { action: emptyPhoneAction("see_front_camera", { question: raw }), reply: null };
  }

  if (v3Agent) {
    const multiAppMatch = raw.match(/^(?:please\s+)?open\s+([a-z0-9 ._-]{2,24})\s+(?:and|then|&)\s+(.+)$/i);
    if (multiAppMatch) {
      const targetApp = multiAppMatch[1].trim();
      const restTask = multiAppMatch[2].trim();
      const isSystemTarget = /\b(setting|settings|bluetooth|wifi|wi-fi|files?|downloads?|documents?)\b/i.test(targetApp);
      const isPlainYtSearch = /^youtube$/i.test(targetApp) && /^(?:search|find)\b/i.test(restTask) && !/\b(play|watch|open|first|click|tap)\b/i.test(restTask);
      const isWhatsAppDirect = /^whatsapp$/i.test(targetApp) && /\b(?:send|message|msg|tell|text)\b/i.test(restTask);
      if (/^youtube$/i.test(targetApp) && /^(?:play|watch)\b/i.test(restTask)) {
        const ytQuery = restTask.replace(/^(?:play|watch)\s+/i, "").trim();
        return {
          action: ytQuery
            ? emptyPhoneAction("youtube_search", { query: ytQuery })
            : emptyPhoneAction("open_app", { app: "YouTube" }),
          agentGoal: raw,
          reply: null
        };
      }
      if (!isSystemTarget && !isPlainYtSearch && !isWhatsAppDirect) {
        return {
          action: emptyPhoneAction("open_app", { app: targetApp }),
          agentGoal: raw,
          reply: null
        };
      }
    }

    const onAppMatch = raw.match(/^(?:please\s+)?(?:play|search(?:\s+for)?|find|order|book|buy|watch|check|browse|look\s+for)\s+(.+?)\s+(?:on|in|inside)\s+([a-z0-9 ._-]{2,24})$/i);
    if (onAppMatch) {
      const targetApp = onAppMatch[2].trim();
      const isExcluded = /\b(google|maps|google maps|whatsapp|setting|settings|phone|my files|files|storage|downloads?|documents?|youtube)\b/i.test(targetApp);
      if (!isExcluded) {
        return {
          action: emptyPhoneAction("open_app", { app: targetApp }),
          agentGoal: raw,
          reply: null
        };
      }
      if (/^youtube$/i.test(targetApp) && /^\s*(?:play|watch)\b/i.test(raw)) {
        const ytQuery = onAppMatch[1].trim();
        return {
          action: ytQuery
            ? emptyPhoneAction("youtube_search", { query: ytQuery })
            : emptyPhoneAction("open_app", { app: "YouTube" }),
          agentGoal: raw,
          reply: null
        };
      }
    }
  }
  return null;
}

async function runAssistBrain(message, options = {}) {
  const {
    allowActions = true,
    fullAgent = false,
    v3Agent = false,
    phoneState = "",
    notifications = "",
    languagePref = ""
  } = options;

  const allowedActions = v3Agent
    ? [...FULL_AGENT_ACTIONS, ...V3_EXTRA_ACTIONS]
    : fullAgent
      ? FULL_AGENT_ACTIONS
      : BASIC_ACTIONS;

  const memoryReply = await handleMemoryCommand(message);
  if (memoryReply) {
    await saveMessage("user", message);
    await saveMessage("assistant", memoryReply);
    return { action: null, reply: memoryReply };
  }

  if (allowActions) {
    const directSpecial = tryDirectAgentOrVoiceIntent(message, v3Agent);
    if (directSpecial) {
      await saveMessage("user", message);
      await saveMessage("assistant", directSpecial.agentGoal ? `Agent goal: ${directSpecial.agentGoal}` : `Executed ${directSpecial.action?.type}.`);
      return directSpecial;
    }
    const directAction = tryDirectPhoneIntent(message, v3Agent);
    if (directAction) {
      await saveMessage("user", message);
      await saveMessage("assistant", `Executed ${directAction.type}.`);
      return { action: directAction, reply: null };
    }
  }

  const [recentMessages, memories] = await Promise.all([
    getRecentMessages(22),
    getAllMemories(20)
  ]);

  const systemContent = buildBrainPrompt({
    allowActions,
    fullAgent,
    v3Agent,
    memories,
    phoneState,
    notifications,
    languagePref
  });

  const historyMsgs = recentMessages
    .filter((m) => {
      const c = String(m.content || "").trim();
      return c && !c.startsWith("[Action:") && !c.startsWith("[Tool:");
    })
    .slice(-16)
    .map((m) => ({
      role: m.role === "assistant" ? "assistant" : "user",
      content: String(m.content || "").slice(0, 600)
    }));

  const loopMessages = [
    { role: "system", content: systemContent },
    ...historyMsgs,
    { role: "user", content: message }
  ];

  const MAX_STEPS = 4;
  let lastParsedReply = "";
  let lastToolContext = "";
  let blockedTypeText = false;

  for (let step = 0; step < MAX_STEPS; step++) {
    let raw = "";
    try {
      raw = await callBrainWithFallback(loopMessages, {
        temperature: 0.25,
        jsonMode: true,
        maxTokens: fullAgent ? 380 : 800
      });
    } catch (loopErr) {
      if (step > 0 && lastToolContext) {
        console.warn("Step " + step + " brain fallback to plain synthesis:", loopErr?.message || loopErr);
        break;
      }
      throw loopErr;
    }

    const parsed = extractFirstJsonObject(raw);

    if (allowActions && v3Agent && parsed && parsed.agentGoal && String(parsed.agentGoal).trim()) {
      const agentGoal = String(parsed.agentGoal).trim();
      const initAction = parsed.action ? normalizePhoneAction(parsed, allowedActions) : null;
      await saveMessage("user", message);
      await saveMessage("assistant", `Starting agent task: ${agentGoal}`);
      return { action: initAction, agentGoal, reply: null };
    }

    if (allowActions && parsed) {
      let actionObj = normalizePhoneAction(parsed, allowedActions);
      if (actionObj) {
        actionObj = fixMisroutedAction(message, actionObj, { allowedActions, phoneState });
        if (actionObj) {
          if (shouldUpgradeOpenAppToAgent(message, actionObj, v3Agent)) {
            await saveMessage("user", message);
            await saveMessage("assistant", `Starting agent task: ${message}`);
            return { action: actionObj, agentGoal: message, reply: null };
          }
          await saveMessage("user", message);
          await saveMessage("assistant", `Executed ${actionObj.type}.`);
          return { action: actionObj, reply: null };
        }
        blockedTypeText = true;
        break;
      }
    }

    if (allowActions && parsed && !parsed.action && !parsed.type && parsed.use_tool) {
      const aliasTool = ACTION_ALIASES[String(parsed.use_tool).trim().toLowerCase().replace(/[^a-z_]/g, "")] || String(parsed.use_tool).trim();
      if (allowedActions.includes(aliasTool)) {
        let rescuedAction = normalizePhoneAction({ ...parsed, action: aliasTool }, allowedActions);
        rescuedAction = fixMisroutedAction(message, rescuedAction, { allowedActions, phoneState });
        if (rescuedAction) {
          if (shouldUpgradeOpenAppToAgent(message, rescuedAction, v3Agent)) {
            await saveMessage("user", message);
            await saveMessage("assistant", `Starting agent task: ${message}`);
            return { action: rescuedAction, agentGoal: message, reply: null };
          }
          await saveMessage("user", message);
          await saveMessage("assistant", `Executed ${rescuedAction.type}.`);
          return { action: rescuedAction, reply: null };
        }
      }
    }

    if (parsed && parsed.use_tool) {
      const toolOutcome = await executeServerTool(parsed, message, { fullAgent, v3Agent });
      if (toolOutcome.immediateResult) {
        const resObj = toolOutcome.immediateResult;
        await saveMessage("user", message);
        await saveMessage("assistant", resObj.reply || `Completed ${parsed.use_tool}.`);
        return resObj;
      }
      lastToolContext = String(toolOutcome.contextBlock || "").slice(0, 5000);
      if (step < MAX_STEPS - 1) {
        loopMessages.push({ role: "assistant", content: raw.slice(0, 400) });
        loopMessages.push({
          role: "user",
          content: `Data returned from ${parsed.use_tool}:\n${lastToolContext}\n\nNow respond with JSON {"reply":"your answer"} (or another {"use_tool":"..."} if more data is strictly needed).`
        });
      }
      continue;
    }

    const candidateReply = parsed?.reply ? String(parsed.reply) : (parsed ? "" : raw);
    if (candidateReply && !/^\[Action:\s*[^\]]+\]$/i.test(candidateReply.trim())) {
      lastParsedReply = candidateReply;
    }
    break;
  }

  if (!lastParsedReply || blockedTypeText) {
    try {
      const langLine = languageInstruction(languagePref);
      const synthRaw = await callBrainWithFallback(
        [
          {
            role: "system",
            content: `${BASE_SYSTEM_PROMPT}
${langLine ? langLine + "\n" : ""}${fullAgent ? "Respond directly to Rakesh in 1-3 crisp spoken sentences, zero markdown, zero JSON." : "Answer Rakesh naturally and clearly without JSON."}${lastToolContext ? "\n\n" + lastToolContext : ""}`
          },
          ...historyMsgs.slice(-6),
          { role: "user", content: message }
        ],
        { temperature: 0.35, jsonMode: false, maxTokens: fullAgent ? 280 : 750 }
      );
      lastParsedReply = synthRaw;
    } catch (synthErr) {
      if (lastToolContext) {
        lastParsedReply = lastToolContext;
      } else {
        throw synthErr;
      }
    }
  }

  const finalReply = fullAgent ? sanitizeSpokenText(lastParsedReply) : sanitizeChatText(lastParsedReply);
  await saveMessage("user", message);
  await saveMessage("assistant", finalReply);
  maybeExtractAutoMemoryAsync(message, finalReply);
  return { action: null, reply: finalReply };
}

async function detectAction(message) {
  const result = await runAssistBrain(message, { allowActions: true, fullAgent: false });
  return result.action;
}

async function getChatReply(message) {
  const result = await runAssistBrain(message, { allowActions: false, fullAgent: false });
  return result.reply;
}

// --- VISION & GAME / SCREEN CO-PILOT ---

function toDataUrl(imageInput) {
  if (!imageInput) return null;
  const raw =
    typeof imageInput === "string"
      ? imageInput
      : typeof imageInput?.data === "string" && imageInput.data
        ? imageInput.data
        : typeof imageInput?.image === "string" && imageInput.image
          ? imageInput.image
          : "";
  if (!raw) return null;
  const mimeType = ALLOWED_MIME_TYPES.includes(imageInput?.mimeType)
    ? imageInput.mimeType
    : "image/jpeg";
  let cleanBase64 = raw;
  const marker = "base64,";
  const idx = cleanBase64.indexOf(marker);
  if (idx !== -1) cleanBase64 = cleanBase64.substring(idx + marker.length);
  if (cleanBase64.length > 12 * 1024 * 1024) return "TOO_LARGE";
  return `data:${mimeType};base64,${cleanBase64}`;
}

async function askVision(message, liveDataUrl, refDataUrl, saveFace) {
  const isChessOrGame = /\b(chess|move|board|checkmate|queen|knight|bishop|rook|pawn|ludo|game|play|next|strategy|puzzle|sudoku)\b/i.test(message);
  if (isChessOrGame && !saveFace && !refDataUrl) {
    try {
      const chessSys = `You are Vamshi, Rakesh's sharp JARVIS-style game co-pilot looking at his phone screen.
If this is a Chess board:
1. Check orientation first (which color pieces are at the bottom closest to the player).
2. Read the board carefully. If you can confidently determine the exact FEN, put it in "fen"; otherwise leave "fen": "".
3. Give a sharp, practical next move or tactical recommendation in "advice" (1 to 3 crisp spoken sentences, zero markdown or emojis). Be honest if custom icons or cropped squares make a square ambiguous.
Return ONLY valid JSON: {"isChess":true_or_false,"fen":"","advice":"spoken recommendation"}`;

      let rawChess = "";
      for (const model of getActiveVisionCandidates()) {
        try {
          const { extras } = buildGroqCompletionExtras(model, 550, false);
          const resp = await groq.chat.completions.create({
            model,
            messages: [
              { role: "system", content: chessSys },
              {
                role: "user",
                content: [
                  { type: "text", text: message },
                  { type: "image_url", image_url: { url: liveDataUrl } }
                ]
              }
            ],
            temperature: 0.2,
            ...extras
          });
          rawChess = stripThinkBlocks(resp.choices?.[0]?.message?.content);
          if (rawChess) break;
        } catch (err) {
          recordModelFailureCooldown(disabledVisionModels, model, err);
          console.warn("Game vision model failed:", model, err?.message || err);
        }
      }

      const parsed = extractFirstJsonObject(rawChess);
      if (parsed?.isChess && parsed?.fen) {
        const engine = await evaluateChessFen(parsed.fen);
        if (engine) {
          const polished = await callBrainWithFallback(
            [
              {
                role: "system",
                content: `${BASE_SYSTEM_PROMPT}\nTurn this engine analysis into 1 to 2 crisp spoken sentences for Rakesh. Mention the move naturally (like e2e4 -> e4, g1f3 -> Knight to f3) without markdown or emojis.`
              },
              {
                role: "user",
                content: `User asked: ${message}\nVisual read: ${parsed.advice || ""}\nStockfish top line: ${engine.bestMove} (${engine.evalText}, PV: ${engine.pv})`
              }
            ],
            { temperature: 0.25, jsonMode: false, maxTokens: 180 }
          );
          return sanitizeSpokenText(polished);
        }
      }
      if (parsed?.advice) {
        return sanitizeSpokenText(parsed.advice);
      }
      if (rawChess) {
        return sanitizeSpokenText(rawChess);
      }
    } catch (err) {
      console.warn("Chess copilot fallback:", err.message);
    }
  }

  const systemPrompt = saveFace
    ? "You are Vamshi, Rakesh's JARVIS-style AI. Briefly describe Rakesh's general appearance in 1 neutral sentence so you remember him, then confirm warmly that you saved his face. Plain spoken text only, no markdown or emojis."
    : refDataUrl
      ? "You are Vamshi, Rakesh's JARVIS-style AI. Image 1 is Rakesh's saved reference photo. Image 2 is the live camera view right now. Confirm naturally if it's Rakesh (with a brief detail) or say politely if someone else or no face is visible. 1 to 2 crisp spoken sentences, zero markdown or emojis."
      : `${BASE_SYSTEM_PROMPT}\nLook closely at the image or phone screen and help Rakesh like a sharp co-pilot in 1 to 3 natural spoken sentences with zero markdown or emojis.`;

  const content = [];
  if (refDataUrl) {
    content.push({ type: "text", text: "Image 1 (Rakesh's saved face reference):" });
    content.push({ type: "image_url", image_url: { url: refDataUrl } });
    content.push({ type: "text", text: `Image 2 (Live camera). User asked: ${message}` });
    content.push({ type: "image_url", image_url: { url: liveDataUrl } });
  } else {
    content.push({ type: "text", text: message });
    content.push({ type: "image_url", image_url: { url: liveDataUrl } });
  }

  let lastError = null;
  for (const model of getActiveVisionCandidates()) {
    try {
      const { extras } = buildGroqCompletionExtras(model, 450, false);
      const response = await groq.chat.completions.create({
        model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content }
        ],
        temperature: 0.35,
        ...extras
      });
      const reply = stripThinkBlocks(response.choices?.[0]?.message?.content);
      if (reply) return sanitizeSpokenText(reply);
    } catch (error) {
      lastError = error;
      recordModelFailureCooldown(disabledVisionModels, model, error);
      console.error("Vision model failed: " + model, error?.message || error);
    }
  }

  throw lastError || new Error("No vision model available");
}

// --- ROUTES ---

app.get("/", async (req, res) => {
  const connected = await ensureDbReady();
  res.send(
    `Vamshi backend is running (memory: ${connected ? "neon" : "in-memory"}, voice: neural, vision: copilot, sites: live, github: ready, brain: jarvis-agent)`
  );
});

app.get("/sites", async (req, res) => {
  try {
    const sites = await listSitesFromStore(50);
    const esc = (v) => String(v || "").replace(/[&<>"'`]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;", "`": "&#96;" }[c]));
    const items = sites
      .map((s) => `<li><a href="/sites/${encodeURIComponent(s.slug)}">${esc(s.title)}</a> <span>(/sites/${esc(s.slug)})</span></li>`)
      .join("");
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vamshi Studio — Live Sites</title>
  <style>
    body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#090d16; color:#e6eef8; padding:24px; }
    h1 { color:#38bdf8; margin-top:0; font-size:1.5rem; }
    ul { list-style:none; padding:0; display:grid; gap:12px; }
    li { background:#111827; border:1px solid #1f2937; border-radius:12px; padding:14px 16px; }
    a { color:#67e8f9; text-decoration:none; font-weight:600; font-size:1.05rem; }
    span { color:#9ca3af; font-size:0.85rem; margin-left:6px; }
  </style>
</head>
<body>
  <h1>Vamshi Creator Studio</h1>
  ${items ? `<ul>${items}</ul>` : "<p>No sites built yet. Ask Vamshi to build a website or game!</p>"}
</body>
</html>`);
  } catch (error) {
    res.status(500).send("Could not load sites.");
  }
});

app.get("/sites/:slug", async (req, res) => {
  try {
    const site = await getSiteFromStore(req.params.slug);
    if (!site) {
      return res.status(404).send("Site not found.");
    }
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.send(site.html);
  } catch (error) {
    res.status(500).send("Error loading site.");
  }
});

app.get("/tts/test", async (req, res) => {
  const voice = String(req.query?.voice || "jarvis");
  const sample = String(
    req.query?.text || "Systems online, sir. Good to see you again, Rakesh."
  );
  const audio = await synthesizeSpeech(sample, voice);
  if (!audio) return res.status(503).json({ error: "Neural TTS temporarily unavailable" });
  res.setHeader("Content-Type", audio.contentType);
  res.setHeader("X-TTS-Provider", audio.provider);
  res.setHeader("Cache-Control", "no-store");
  res.send(audio.buffer);
});

app.post("/tts", async (req, res) => {
  try {
    const text = String(req.body?.text || "").trim();
    const voice = String(req.body?.voice || "jarvis").trim();
    if (!text) return res.status(400).json({ error: "Missing text" });

    const audio = await synthesizeSpeech(text, voice);
    if (!audio) return res.status(503).json({ error: "Neural TTS unavailable" });

    res.setHeader("Content-Type", audio.contentType);
    res.setHeader("X-TTS-Provider", audio.provider);
    res.setHeader("Cache-Control", "no-store");
    res.send(audio.buffer);
  } catch (error) {
    console.error("TTS route error:", error.message);
    res.status(503).json({ error: "TTS failed" });
  }
});

app.get("/history", async (req, res) => {
  try {
    const limit = Number(req.query?.limit) || 50;
    const messages = await getRecentMessages(limit);
    res.json({ messages });
  } catch (error) {
    console.error("History error:", error);
    res.status(500).json({ messages: [] });
  }
});

app.get("/memories", async (req, res) => {
  try {
    const memories = await getAllMemories(100);
    res.json({ memories });
  } catch (error) {
    console.error("Memories error:", error);
    res.status(500).json({ memories: [] });
  }
});

// --- AUTONOMOUS PHONE AGENT & BRIEFING ---

function normalizeAgentStepResponse(raw) {
  const parsed = extractFirstJsonObject(raw);
  if (!parsed || typeof parsed !== "object") return null;

  let action = null;
  if (parsed.action && typeof parsed.action === "object" && parsed.action.type) {
    action = parsed.action;
  } else if (typeof parsed.action === "string" && parsed.action.trim()) {
    action = { ...parsed, type: parsed.action.trim() };
    delete action.action;
    delete action.thought;
    delete action.done;
    delete action.reply;
  } else if (parsed.type && typeof parsed.type === "string") {
    action = { ...parsed };
    delete action.thought;
    delete action.done;
    delete action.reply;
  }

  const done = Boolean(parsed.done) || action?.type === "done";
  const thought = String(parsed.thought || "").trim().slice(0, 80);
  const reply = parsed.reply ? sanitizeSpokenText(parsed.reply) : "";
  if (!done && (!action || !action.type)) return null;
  return { done, thought, action: done ? null : action, reply };
}

async function planAutonomousAgentStep({
  goal,
  step = 1,
  maxSteps = 8,
  history = [],
  fgPackage = "",
  uiTree = "",
  screenText = "",
  screenWidth = 1080,
  screenHeight = 2400,
  image = null,
  languagePref = ""
}) {
  const stepPrompt = `Vamshi Android Agent — Step ${step}/${maxSteps}.
GOAL: ${goal}
SCREEN: ${screenWidth}x${screenHeight} | PKG: ${fgPackage || "unknown"}
HISTORY:
${Array.isArray(history) && history.length ? history.slice(-6).join("\n") : "(none)"}

UI TREE (type, label, coords @(x,y)):
${String(uiTree || "(empty)").slice(0, 3400)}

SCREEN TEXT:
${String(screenText || "(none)").slice(0, 950)}

ACTIONS (return ONE raw JSON object only):
- {"done":false,"thought":"...","action":{"type":"open_app","app":"Spotify"}}
- {"done":false,"thought":"...","action":{"type":"tap_text","text":"Search"}}
- {"done":false,"thought":"...","action":{"type":"tap_xy","x":540,"y":1200}}
- {"done":false,"thought":"...","action":{"type":"type_text","text":"query","x":540,"y":180,"submit":false}}
- {"done":false,"thought":"...","action":{"type":"youtube_play_first"}}
- {"done":false,"thought":"...","action":{"type":"scroll_screen","direction":"down"}}
- {"done":false,"thought":"...","action":{"type":"go_back"}}
- {"done":false,"thought":"...","action":{"type":"wait","ms":1500}}
- {"done":false,"thought":"...","action":{"type":"change_setting","setting":"wifi|bluetooth|hotspot|brightness|dark_mode","value":"open|on|off"}}
- {"done":false,"thought":"...","action":{"type":"open_url","url":"https://..."}}
- {"done":true,"thought":"done","reply":"1-sentence confirmation${isTeluguPreference(languagePref) ? " in Telugu" : ""}."}
- {"done":false,"action":{"type":"fail"},"reply":"1-sentence reason blocked."}

RULES:
1) NEVER mark done:true just because app opened or search loaded! Wait until video plays or message is sent.
2) If PKG is "com.vamshi.ai", launch target app via open_app (or wait). Never tap com.vamshi.ai UI for external goals.
3) YOUTUBE: When on YouTube search results and goal says play/watch, use {"action":{"type":"youtube_play_first"}} (or tap_xy on the largest [card] below top search bar — NEVER tap top search bar!). Only mark done:true AFTER player/Pause/Seek bar appears.
4) WHATSAPP: First tap the top search pill ("Ask Meta AI or Search" or "Search" or search icon @(x,y)). On next step when [input] appears, call type_text with the contact name, [input] @(x,y), and submit:false so matching chats filter cleanly! Then tap the matching chat row, type message into chat box with submit:true (or then call tap_text "Send"). Only mark done:true once the message is sent and no unsent text remains in the box.
5) If previous step said "No active input field", tap the search/input bar first before calling type_text. Never repeat an identical failed action twice.
6) Never auto-confirm UPI/payments — return fail on checkout/PIN screens.`;

  let normalized = null;
  const liveDataUrl = image ? toDataUrl(image) : null;
  if (liveDataUrl && liveDataUrl !== "TOO_LARGE") {
    for (const vModel of getActiveVisionCandidates()) {
      try {
        const { extras } = buildGroqCompletionExtras(vModel, 350, false);
        const resp = await groq.chat.completions.create({
          model: vModel,
          messages: [
            { role: "system", content: stepPrompt },
            {
              role: "user",
              content: [
                { type: "text", text: `Analyze this screen and return ONE JSON step for goal: ${goal}` },
                { type: "image_url", image_url: { url: liveDataUrl } }
              ]
            }
          ],
          temperature: 0.15,
          ...extras
        });
        const rawVision = stripThinkBlocks(resp.choices?.[0]?.message?.content);
        normalized = normalizeAgentStepResponse(rawVision);
        if (normalized) break;
      } catch (err) {
        recordModelFailureCooldown(disabledVisionModels, vModel, err);
        console.warn("Agent vision model failed:", vModel, err?.message || err);
      }
    }
  }

  if (!normalized) {
    const rawBrain = await callBrainWithFallback(
      [
        { role: "system", content: stepPrompt },
        { role: "user", content: `Choose step ${step} action JSON for: ${goal}` }
      ],
      { temperature: 0.15, jsonMode: true, maxTokens: 320 }
    );
    normalized = normalizeAgentStepResponse(rawBrain);
  }

  if (!normalized) {
    return {
      done: false,
      thought: "Waiting for screen refresh",
      action: { type: "wait", ms: 1000 },
      reply: ""
    };
  }
  return normalized;
}

async function buildJarvisBriefing({ phoneState = "", notifications = "", languagePref = "" }) {
  const nowIst = new Date().toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    dateStyle: "full",
    timeStyle: "short"
  });
  const [weatherRes, newsRes, memories] = await Promise.all([
    fetchWeatherForCity("Hyderabad").catch(() => null),
    fetchGoogleNews("India top news", true).catch(() => null),
    getAllMemories(8).catch(() => [])
  ]);

  const callNotes = memories.filter((m) => /call note/i.test(m.fact)).slice(0, 3).map((m) => m.fact);
  const langLine = languageInstruction(languagePref);
  const briefRaw = await callBrainWithFallback(
    [
      {
        role: "system",
        content: `${BASE_SYSTEM_PROMPT}
${langLine ? langLine + "\n" : ""}Generate Rakesh's sharp JARVIS status briefing in 3 to 4 smooth spoken sentences (zero markdown, zero emojis, zero bullet points).`
      },
      {
        role: "user",
        content: `IST Time: ${nowIst}
Weather: ${weatherRes || "unavailable"}
Headlines: ${Array.isArray(newsRes) && newsRes.length ? newsRes.join(" | ") : "unavailable"}
Recent Notifications: ${notifications || "none"}
Recent Call Notes: ${callNotes.length ? callNotes.join(" | ") : "none"}
Phone State: ${phoneState || "normal"}`
      }
    ],
    { temperature: 0.4, jsonMode: false, maxTokens: 260 }
  );
  return sanitizeSpokenText(briefRaw);
}

app.get("/ping", (req, res) => {
  res.json({ ok: true, ts: Date.now(), service: "vamshi-backend" });
});

app.get("/voices", (req, res) => {
  res.json({
    profiles: Object.entries(VOICE_PROFILES).map(([id, info]) => ({
      id,
      voice: info.voice,
      label: info.label
    }))
  });
});

app.post("/briefing", async (req, res) => {
  try {
    const reply = await buildJarvisBriefing({
      phoneState: String(req.body?.phoneState || ""),
      notifications: String(req.body?.notifications || ""),
      languagePref: String(req.body?.languagePref || "")
    });
    res.json({ reply });
  } catch (error) {
    console.error("Briefing error:", error);
    res.json({ reply: "Systems online, sir. All sensors are nominal and ready for your command." });
  }
});

app.post("/agent-step", async (req, res) => {
  const goal = String(req.body?.goal || "").trim();
  const step = toIntOr(req.body?.step, 1);
  const maxSteps = toIntOr(req.body?.maxSteps, 10);
  const history = Array.isArray(req.body?.history) ? req.body.history : [];
  const fgPackage = String(req.body?.fgPackage || "");

  try {
    if (!goal) {
      return res.status(400).json({ done: false, action: { type: "fail" }, reply: "Missing agent goal." });
    }
    const result = await planAutonomousAgentStep({
      goal,
      step,
      maxSteps,
      history,
      fgPackage,
      uiTree: String(req.body?.uiTree || ""),
      screenText: String(req.body?.screenText || ""),
      screenWidth: toIntOr(req.body?.screenWidth, 1080),
      screenHeight: toIntOr(req.body?.screenHeight, 2400),
      image: req.body?.image || null,
      languagePref: String(req.body?.languagePref || "")
    });
    res.json(result);
  } catch (error) {
    console.error("Agent step error:", error?.message || error);
    const ytPlayGoal = fgPackage === "com.google.android.youtube" && /\b(play|watch)\b/i.test(goal);
    const triedYtPlay = history.some((h) => String(h).includes("youtube_play_first"));
    if (ytPlayGoal && !triedYtPlay) {
      return res.json({
        done: false,
        thought: "Playing first YouTube video",
        action: { type: "youtube_play_first" },
        reply: ""
      });
    }
    const alreadyWaited = history.some((h) => String(h).includes("Planner pause retry"));
    if (step < maxSteps && !alreadyWaited) {
      return res.json({
        done: false,
        thought: "Planner pause retry",
        action: { type: "wait", ms: 2000 },
        reply: ""
      });
    }
    res.json({
      done: false,
      thought: "Step error",
      action: { type: "fail" },
      reply: "I hit a snag planning the next tap, sir."
    });
  }
});

app.post("/chat", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) return res.status(400).json({ reply: "Say that again, Rakesh." });

    const languagePref = String(req.body?.languagePref || "").trim();
    const result = await runAssistBrain(message, {
      allowActions: false,
      fullAgent: false,
      languagePref
    });
    res.json({ reply: result.reply });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({ reply: "My systems are offline for a moment, sir.", debug: String(error?.message || error).slice(0, 500) });
  }
});

app.post("/action", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) return res.status(400).json({ action: null });

    const action = await detectAction(message);
    res.json({ action });
  } catch (error) {
    console.error("Action error:", error);
    res.status(500).json({ action: null });
  }
});

app.post("/assist", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) return res.status(400).json({ action: null, reply: "Say that again, Rakesh." });

    const cap = String(req.body?.capabilities || "").trim();
    const fullAgent = cap === "full_agent_v2" || cap === "full_agent_v3";
    const v3Agent = cap === "full_agent_v3";
    const phoneState = String(req.body?.phoneState || "").trim();
    const notifications = String(req.body?.notifications || "").trim();
    const languagePref = String(req.body?.languagePref || "").trim();

    const result = await runAssistBrain(message, {
      allowActions: true,
      fullAgent,
      v3Agent,
      phoneState,
      notifications,
      languagePref
    });
    res.json(result);
  } catch (error) {
    console.error("Assist error:", error);
    res.status(500).json({ action: null, reply: "My systems are offline for a moment, sir.", debug: String(error?.message || error).slice(0, 500) });
  }
});

app.post("/vision", async (req, res) => {
  try {
    const message = String(req.body?.message || "Describe what you see in this image.").trim();
    const saveFace = Boolean(req.body?.saveFace);
    const liveDataUrl = toDataUrl(req.body?.image);

    if (!liveDataUrl) return res.status(400).json({ reply: "No image came through, Rakesh." });
    if (liveDataUrl === "TOO_LARGE") {
      return res.status(413).json({ reply: "That image is too large. Try another shot." });
    }

    const refDataUrl = toDataUrl(req.body?.referenceImage);
    const validRef = refDataUrl && refDataUrl !== "TOO_LARGE" ? refDataUrl : null;

    const reply = await askVision(message, liveDataUrl, validRef, saveFace);

    if (saveFace) {
      await forgetMemory("visual appearance:");
      await addMemory(`Visual appearance: ${reply.slice(0, 220)}`);
    }

    await saveMessage("user", `[Camera] ${message}`);
    await saveMessage("assistant", reply);

    res.json({ reply });
  } catch (error) {
    console.error("Vision error:", error);
    res.status(500).json({ reply: "My visual sensors are temporarily offline, sir." });
  }
});

app.post("/call-receptionist", async (req, res) => {
  try {
    const callerName = String(req.body?.callerName || "caller").trim();
    const callerNumber = String(req.body?.callerNumber || "").trim();
    const callerText = String(req.body?.callerText || "").trim();
    const turn = toIntOr(req.body?.turn, 0);

    if (!callerText) {
      return res.json({
        reply: "Hi, Rakesh cannot take the call right now. Could you share a quick message for him?",
        done: false
      });
    }

    const label = callerName && callerName !== "unknown caller"
      ? callerName
      : (callerNumber || "Unknown caller");
    const stamp = new Date().toLocaleTimeString("en-IN", {
      timeZone: "Asia/Kolkata",
      hour: "2-digit",
      minute: "2-digit"
    });
    await addMemory(`Call note from ${label} (${stamp}): ${callerText.slice(0, 220)}`);
    await saveMessage("user", `[Call from ${label}] ${callerText}`);

    const sysPrompt = `You are Vamshi, Rakesh's polite, crisp AI phone receptionist speaking on speakerphone to ${label}.
Output ONLY one JSON object: {"reply":"1 short natural spoken sentence with zero markdown","done":true_or_false}
Rules:
- Keep reply under 140 characters so TTS speaks fast.
- If the caller already gave a clear message/reason or turn >= 1, thank them politely, say you will pass it to Rakesh right away, and set "done":true.
- Only set "done":false if turn == 0 AND the caller only said "hello" with no reason yet.`;

    const raw = await callBrainWithFallback(
      [
        { role: "system", content: sysPrompt },
        { role: "user", content: `Turn: ${turn}. Caller said: ${callerText}` }
      ],
      { temperature: 0.2, jsonMode: true, maxTokens: 160 }
    );
    const parsed = extractFirstJsonObject(raw);
    const reply = sanitizeSpokenText(
      parsed?.reply || "Got it, I will let Rakesh know right away. Goodbye."
    );
    const done = turn >= 1 ? true : (parsed?.done !== undefined ? Boolean(parsed.done) : true);
    await saveMessage("assistant", `[Receptionist to ${label}] ${reply}`);
    res.json({ reply, done });
  } catch (error) {
    console.error("Call receptionist error:", error);
    res.json({
      reply: "Got it, I will pass your message to Rakesh right away. Have a nice day.",
      done: true
    });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log("Server running on port " + PORT);
  ensureDbReady();
});
