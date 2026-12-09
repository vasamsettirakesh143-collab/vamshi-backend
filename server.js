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

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

const CHAT_MODEL = "openai/gpt-oss-20b";
const GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english";
const GROQ_TTS_VOICE = "daniel";
const GROQ_TTS_MAX_CHARS = 195;
const EDGE_VOICE_JARVIS = "en-GB-RyanNeural";
const EDGE_VOICE_INDIAN = "en-IN-PrabhatNeural";

const ALLOWED_ACTIONS = [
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
const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"];
const VISION_MODELS = [
  "meta-llama/llama-4-scout-17b-16e-instruct",
  "qwen/qwen3.8-27b"
];

const BASE_SYSTEM_PROMPT = `You are Vamshi, Rakesh's closest friend and personal AI assistant inspired by JARVIS from Iron Man.
Personality: warm, loyal, calm, witty, sharp, and genuinely caring — like a best friend who also happens to be a genius AI running his phone.
Address: call him Rakesh or occasionally sir when being playful or helpful — keep it natural, never forced in every sentence.
Voice rules (CRITICAL — your replies are spoken aloud):
- Keep answers to 1 to 3 natural, conversational spoken sentences. Aim under 180 characters when a quick reply fits.
- Never use markdown, asterisks, bullet points, numbered lists, hashtags, backticks, or emojis.
- Never say "As an AI", "I don't have feelings", or "Sure, here is". Talk like a real companion standing beside him.
- Match his mood: if he's tired or stressed, be supportive and real; if he jokes, joke back; if he asks for help, be crisp and sharp.
- If given raw phone screen text, ignore status bars, battery icons, back buttons, and UI clutter. Give a smart, human summary or reply idea.
- Use saved long-term memories about Rakesh naturally when relevant.`;

const ACTION_SYSTEM_PROMPT = `You are the action-detection brain of an Android voice assistant called Vamshi.
Decide whether the user wants the phone to PERFORM an action, or whether they are chatting / asking a question.

Supported actions (return ONLY valid JSON with these exact keys):
- whatsapp: {"action":"whatsapp","contact":"amma","message":"hi"} (empty message if only opening chat)
- call: {"action":"call","contact":"amma"}
- open_app: {"action":"open_app","app":"youtube"}
- navigate: {"action":"navigate","destination":"Tirupati"}
- flashlight: {"action":"flashlight","state":"on"} ("on" or "off")
- volume: {"action":"volume","direction":"up"} ("up", "down", "mute", "max")
- battery: {"action":"battery"}
- alarm: {"action":"alarm","hour":7,"minute":30,"label":"wake up"} (24-hour format)
- timer: {"action":"timer","seconds":300,"label":"tea"}
- lock_screen: {"action":"lock_screen"}
- screenshot: {"action":"screenshot"}
- go_home: {"action":"go_home"}
- go_back: {"action":"go_back"}

Rules:
1. If the user wants one of the supported actions, reply ONLY with valid JSON, nothing else.
2. For whatsapp, extract message text from "saying ...", "that ...", or text after contact name. Otherwise "".
3. If NOT a supported action (questions, weather, web search, news, sports scores, prices, greetings, feelings, camera/screen questions, remembering facts), reply ONLY:
   NO_ACTION
4. Never invent actions. If unsure, reply NO_ACTION.`;

// --- NEON POSTGRESQL PERSISTENT MEMORY ---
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

async function tryHandleWeather(message) {
  const match = message.match(
    /(?:weather|temperature|forecast)\s+(?:in|at|for)\s+([a-zA-Z\s]{2,40})/i
  );
  if (!match) return null;
  const city = match[1].replace(/\b(?:today|now|right now|please|outside)\b/gi, "").trim();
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
    return `In ${place.name}, it is ${temp} degrees with ${desc}, feeling like ${feels} and ${cur.relative_humidity_2m} percent humidity.`;
  } catch {
    return null;
  }
}

// --- NEURAL SPEECH (TTS) ---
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
    .slice(0, 800);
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
  const { MsEdgeTTS, OUTPUT_FORMAT } = await import("msedge-tts");
  const voiceName = voicePref === "indian" ? EDGE_VOICE_INDIAN : EDGE_VOICE_JARVIS;
  const tts = new MsEdgeTTS();
  try {
    await tts.setMetadata(voiceName, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
    const { audioStream } = tts.toStream(text);
    const buffer = await new Promise((resolve, reject) => {
      const chunks = [];
      const timer = setTimeout(() => {
        audioStream.destroy();
        reject(new Error("Edge TTS timed out"));
      }, 10000);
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
    return { buffer, contentType: "audio/mpeg", provider: "edge-neural" };
  } finally {
    try {
      tts.close();
    } catch {}
  }
}

async function synthesizeSpeech(rawText, voicePref = "jarvis") {
  const cleaned = cleanTextForSpeech(rawText);
  if (!cleaned) return null;
  const pref = String(voicePref || "jarvis").toLowerCase();

  if (pref !== "indian" && cleaned.length <= GROQ_TTS_MAX_CHARS && process.env.GROQ_API_KEY) {
    try {
      const result = await synthesizeGroqTTS(cleaned);
      if (result) return result;
    } catch (error) {
      console.warn("Groq TTS fallback -> Edge:", error.message);
    }
  }

  try {
    return await synthesizeEdgeTTS(cleaned, pref);
  } catch (error) {
    console.error("Edge TTS failed:", error.message);
    return null;
  }
}

// --- AI HELPERS ---
function parseActionResponse(raw) {
  if (!raw) return null;
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "")
    .trim();
  if (!cleaned.startsWith("{")) return null;
  const parsed = JSON.parse(cleaned);
  if (!ALLOWED_ACTIONS.includes(parsed.action)) return null;
  return {
    type: parsed.action,
    contact: typeof parsed.contact === "string" ? parsed.contact : "",
    message: typeof parsed.message === "string" ? parsed.message : "",
    app: typeof parsed.app === "string" ? parsed.app : "",
    destination: typeof parsed.destination === "string" ? parsed.destination : "",
    state: typeof parsed.state === "string" ? parsed.state : "",
    direction: typeof parsed.direction === "string" ? parsed.direction : "",
    hour: Number.isFinite(Number(parsed.hour)) ? Number(parsed.hour) : -1,
    minute: Number.isFinite(Number(parsed.minute)) ? Number(parsed.minute) : 0,
    seconds: Number.isFinite(Number(parsed.seconds)) ? Number(parsed.seconds) : 0,
    label: typeof parsed.label === "string" ? parsed.label : ""
  };
}

async function detectAction(message) {
  try {
    const response = await groq.chat.completions.create({
      model: CHAT_MODEL,
      messages: [
        { role: "system", content: ACTION_SYSTEM_PROMPT },
        { role: "user", content: message }
      ],
      temperature: 0
    });
    const raw = response.choices?.[0]?.message?.content?.trim() || "";
    console.log("Action brain said:", raw);
    return parseActionResponse(raw);
  } catch (error) {
    console.error("Action error:", error);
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

function shouldSearchWeb(message) {
  const lower = String(message || "").trim().toLowerCase();
  if (!lower || lower.length < 4) return false;
  if (lower.includes("who am i") || lower.includes("about me")) return false;
  return /\b(search|google|look up|find online|news|headline|headlines|latest|today|yesterday|right now|current|currently|score|match|won|winner|champion|price|rate|bitcoin|btc|ethereum|eth|crypto|gold|silver|stock|share|dollar|usd|eur|inr|rupee|exchange|who is|who won|what happened|trending|release date|box office|2025|2026|2027)\b/i.test(
    lower
  );
}

function cleanWebQuery(message) {
  return String(message || "")
    .replace(/^(?:hey\s+vamshi|vamshi|jarvis)[,\s]*/i, "")
    .replace(/^(?:please\s+)?(?:search(?:\s+the\s+web)?(?:\s+for)?|google|look\s+up|find\s+online|tell\s+me(?:\s+about)?|what\s+is\s+the)\s+/i, "")
    .replace(/[?!.]+$/g, "")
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
      `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(topTitle.replace(/ /g, "_"))}`,
      { headers: { "User-Agent": "VamshiAI/1.0" }, signal: AbortSignal.timeout(4000) }
    );
    if (!sumRes.ok) return null;
    const sumJson = await sumRes.json();
    if (!sumJson?.extract) return null;
    return `${topTitle}: ${sumJson.extract.slice(0, 500)}`;
  } catch {
    return null;
  }
}

async function fetchLiveMarketRates(lowerMsg) {
  const lines = [];
  const wantsCrypto = /\b(bitcoin|btc|ethereum|eth|solana|sol|crypto)\b/i.test(lowerMsg);
  const wantsFx = /\b(dollar|usd|eur|euro|pound|gbp|inr|rupee|exchange|currency)\b/i.test(lowerMsg);

  const tasks = [];
  if (wantsCrypto) {
    tasks.push(
      fetch(
        "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum,solana&vs_currencies=usd,inr",
        { signal: AbortSignal.timeout(4000) }
      )
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
          if (!j) return;
          if (j.bitcoin) lines.push(`Bitcoin (BTC): $${j.bitcoin.usd} USD / ₹${j.bitcoin.inr} INR`);
          if (j.ethereum) lines.push(`Ethereum (ETH): $${j.ethereum.usd} USD / ₹${j.ethereum.inr} INR`);
          if (j.solana) lines.push(`Solana (SOL): $${j.solana.usd} USD / ₹${j.solana.inr} INR`);
        })
        .catch(() => {})
    );
  }
  if (wantsFx) {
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

async function fetchLiveWebContext(message) {
  if (!shouldSearchWeb(message)) return "";
  const query = cleanWebQuery(message);
  if (!query) return "";

  const lower = message.toLowerCase();
  const isGeneralNews = /^(?:latest|today'?s?|top|breaking|current)?\s*(?:news|headlines?)(?:\s+(?:today|now|india))?$/i.test(query);

  const [gNews, bNews, wiki, market] = await Promise.all([
    fetchGoogleNews(query, isGeneralNews),
    fetchBingNews(isGeneralNews ? "top news India today" : query),
    isGeneralNews ? Promise.resolve(null) : fetchWikipediaSummary(query),
    fetchLiveMarketRates(lower)
  ]);

  const sections = [];
  if (market.length > 0) sections.push("Live market rates:\n- " + market.join("\n- "));
  if (bNews.length > 0) sections.push("Live news & snippets:\n- " + bNews.join("\n- "));
  if (gNews.length > 0) sections.push("Recent headlines:\n- " + gNews.join("\n- "));
  if (wiki) sections.push("Wikipedia reference:\n" + wiki);

  if (sections.length === 0) return "";
  const nowIst = new Date().toLocaleString("en-IN", { timeZone: "Asia/Kolkata", dateStyle: "full", timeStyle: "short" });
  return `Current date/time in India (IST): ${nowIst}\n\n` + sections.join("\n\n");
}

async function getChatReply(message) {
  const memoryReply = await handleMemoryCommand(message);
  if (memoryReply) {
    await saveMessage("user", message);
    await saveMessage("assistant", memoryReply);
    return memoryReply;
  }

  const weatherReply = await tryHandleWeather(message);
  if (weatherReply) {
    await saveMessage("user", message);
    await saveMessage("assistant", weatherReply);
    return weatherReply;
  }

  const [recentMessages, memories, liveWebContext] = await Promise.all([
    getRecentMessages(20),
    getAllMemories(50),
    fetchLiveWebContext(message)
  ]);

  let systemContent = BASE_SYSTEM_PROMPT;
  if (memories.length > 0) {
    const factsText = memories.map((m) => `- ${m.fact}`).join("\n");
    systemContent += `\n\nSaved long-term memories about Rakesh:\n${factsText}`;
  }
  if (liveWebContext) {
    systemContent += `\n\nLive web search results (use these real-time facts to answer accurately in 1 to 3 crisp spoken sentences, never invent numbers or scores not in the results):\n${liveWebContext}`;
  }

  const llmMessages = [
    { role: "system", content: systemContent },
    ...recentMessages.map((m) => ({
      role: m.role === "assistant" ? "assistant" : "user",
      content: m.content
    })),
    { role: "user", content: message }
  ];

  const response = await groq.chat.completions.create({
    model: CHAT_MODEL,
    messages: llmMessages,
    temperature: liveWebContext ? 0.3 : 0.75
  });

  const reply =
    response.choices?.[0]?.message?.content?.trim() || "I hit a snag there, Rakesh. Try again.";
  await saveMessage("user", message);
  await saveMessage("assistant", reply);
  return reply;
}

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
  const systemPrompt = saveFace
    ? "You are Vamshi, Rakesh's warm JARVIS-style friend and AI. Briefly describe Rakesh's general appearance in 1 neutral sentence so you can remember him, then confirm warmly that you've remembered his face. Plain spoken text only, no markdown or emojis."
    : refDataUrl
      ? "You are Vamshi, Rakesh's warm JARVIS-style friend and AI. Image 1 is Rakesh's saved reference photo. Image 2 is the live camera view right now. Compare them naturally: if it is Rakesh, confirm warmly that you see him (mentioning a brief detail like lighting, expression, or background if clear). If no face is visible or it is someone else, say so politely. Keep it to 1 to 2 crisp spoken sentences, zero markdown or emojis."
      : "You are Vamshi, Rakesh's warm JARVIS-style friend and AI. Answer what you see in 1 to 2 natural spoken sentences with zero markdown or emojis. Be direct and friendly.";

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
  for (const model of VISION_MODELS) {
    try {
      const response = await groq.chat.completions.create({
        model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content }
        ],
        temperature: 0.4,
        max_completion_tokens: 250
      });
      const reply = response.choices?.[0]?.message?.content?.trim();
      if (reply) return reply;
    } catch (error) {
      lastError = error;
      console.error("Vision model failed: " + model, error.message);
    }
  }
  throw lastError || new Error("No vision model available");
}

// --- ROUTES ---
app.get("/", async (req, res) => {
  const connected = await ensureDbReady();
  res.send(
    `Vamshi backend is running (memory: ${connected ? "neon" : "in-memory"}, voice: neural, vision: face-ready)`
  );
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

app.post("/chat", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) return res.status(400).json({ reply: "Say that again, Rakesh." });
    const reply = await getChatReply(message);
    res.json({ reply });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({ reply: "My systems are offline for a moment, sir." });
  }
});

app.post("/action", async (req, res) => {
  const message = String(req.body?.message || "").trim();
  if (!message) return res.status(400).json({ action: null });
  const action = await detectAction(message);
  res.json({ action });
});

app.post("/assist", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) return res.status(400).json({ action: null, reply: "Say that again, Rakesh." });

    const memoryReply = await handleMemoryCommand(message);
    if (memoryReply) {
      await saveMessage("user", message);
      await saveMessage("assistant", memoryReply);
      return res.json({ action: null, reply: memoryReply });
    }

    const action = await detectAction(message);
    if (action) return res.json({ action, reply: null });

    const reply = await getChatReply(message);
    res.json({ action: null, reply });
  } catch (error) {
    console.error("Assist error:", error);
    res.status(500).json({ action: null, reply: "My systems are offline for a moment, sir." });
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

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log("Server running on port " + PORT);
  ensureDbReady();
});
