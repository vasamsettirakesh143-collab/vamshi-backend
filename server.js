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

const BRAIN_MODELS = [
  "llama-3.3-70b-versatile",
  "meta-llama/llama-4-scout-17b-16e-instruct",
  "llama-3.1-8b-instant",
  "openai/gpt-oss-20b"
];
const GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english";
const GROQ_TTS_VOICE = "daniel";
const GROQ_TTS_MAX_CHARS = 195;
const EDGE_VOICE_JARVIS = "en-GB-RyanNeural";
const EDGE_VOICE_INDIAN = "en-IN-PrabhatNeural";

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
// --- UNIFIED SITUATIONAL AI BRAIN ---
function buildBrainPrompt({ allowActions, fullAgent, memories, phoneState }) {
  const nowIst = new Date().toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    dateStyle: "full",
    timeStyle: "short"
  });

  const phoneToolsBlock = !allowActions
    ? ""
    : fullAgent
      ? `PHONE & SENSOR ACTIONS (choose whenever the situation calls for phone control or vision):
- see_screen: {"action":"see_screen","question":"concise instruction"} — user asks about what is on screen, an app/chat/message/post/article they are viewing, or wants help replying/summarizing screen content.
- see_back_camera: {"action":"see_back_camera","question":"concise instruction"} — user asks about an object, bottle, label, expiry date, paper, book, food, or surroundings in front of the rear camera.
- see_front_camera: {"action":"see_front_camera","question":"concise instruction"} — user asks how they look, what they are wearing, or whether you recognize them.
- save_face: {"action":"save_face","question":"save Rakesh's face"} — user wants you to scan, learn, or remember their face.
- forget_face: {"action":"forget_face"}
- stop_screen_share: {"action":"stop_screen_share"}
- youtube_search: {"action":"youtube_search","query":"search text"}
- whatsapp: {"action":"whatsapp","contact":"name","message":"optional text"}
- call: {"action":"call","contact":"name"}
- open_app: {"action":"open_app","app":"app name"}
- navigate: {"action":"navigate","destination":"place"}
- flashlight: {"action":"flashlight","state":"on"} ("on" or "off" — also infer from situations like "it's pitch dark here")
- volume: {"action":"volume","direction":"up"} ("up", "down", "mute", "unmute", "max")
- battery: {"action":"battery"}
- alarm: {"action":"alarm","hour":7,"minute":30,"label":"wake up"} (24h)
- timer: {"action":"timer","seconds":300,"label":"tea"}
- lock_screen: {"action":"lock_screen"}
- screenshot: {"action":"screenshot"}
- go_home: {"action":"go_home"}
- go_back: {"action":"go_back"}
- answer_call: {"action":"answer_call","speaker":false} (set speaker:true if user wants speakerphone)
- end_call: {"action":"end_call"} (decline, reject, cut, or hang up active/ringing call)
- take_call_receptionist: {"action":"take_call_receptionist"} (answer ringing call on speakerphone and take a message as Rakesh's AI receptionist)
- reject_call_with_message: {"action":"reject_call_with_message","message":"short polite busy text"} (decline call and auto-text the caller)
- set_receptionist_mode: {"action":"set_receptionist_mode","state":"on"} ("on" or "off" — auto-handle incoming calls when Rakesh says he is busy/driving/in a meeting)`
      : `PHONE ACTIONS:
- whatsapp: {"action":"whatsapp","contact":"name","message":"optional text"}
- call: {"action":"call","contact":"name"}
- open_app: {"action":"open_app","app":"app name"}
- navigate: {"action":"navigate","destination":"place"}
- flashlight: {"action":"flashlight","state":"on"} ("on" or "off")
- volume: {"action":"volume","direction":"up"} ("up", "down", "mute", "unmute", "max")
- battery: {"action":"battery"}
- alarm: {"action":"alarm","hour":7,"minute":30,"label":"wake up"} (24h)
- timer: {"action":"timer","seconds":300,"label":"tea"}
- lock_screen: {"action":"lock_screen"}
- screenshot: {"action":"screenshot"}
- go_home: {"action":"go_home"}
- go_back: {"action":"go_back"}`;

  const serverToolsBlock = `BACKEND TOOLS:
- web_search: {"use_tool":"web_search","query":"concise search query"} — current news, live sports scores, winners, prices, crypto/currency rates, recent releases, or anything recent you are unsure of.
- weather: {"use_tool":"weather","city":"city name"} — weather, rain, temperature, or umbrella questions (leave city "" if unknown).
- save_memory: {"use_tool":"save_memory","fact":"concise fact about Rakesh"} — when Rakesh shares a personal fact, number, preference, or birthday to remember.
- forget_memory: {"use_tool":"forget_memory","keyword":"keyword"} — when Rakesh wants to erase a saved memory.`;

  let prompt = `You are Vamshi, Rakesh's warm, witty, loyal JARVIS-style friend and AI brain running his Android phone.
Current date/time in India (IST): ${nowIst}
${phoneState ? `Live phone state: ${phoneState}\n` : ""}
STRICT OUTPUT FORMAT:
Always return EXACTLY ONE valid JSON object (no markdown, no extra text outside JSON).
Choose ONE of these 3 JSON shapes based on Rakesh's situation (never require exact trigger words; use recent history for pronouns like "it" or "him"):
1) Phone/sensor action: {"action":"...","...":"..."}
2) Backend tool: {"use_tool":"...","...":"..."}
3) Direct reply (chat, advice, jokes, general knowledge, time/date, saved facts): {"reply":"1 to 3 warm, natural spoken sentences with NO markdown or emojis"}

EXAMPLES:
- User: "turn on flashlight" -> {"action":"flashlight","state":"on"}
- User: "it is pitch dark in here" -> {"action":"flashlight","state":"on"}
- User: "help me reply to this message" -> {"action":"see_screen","question":"Read the message on screen and suggest a good reply"}
- User: "is this bottle expired?" -> {"action":"see_back_camera","question":"Check the bottle label and expiry date"}
- User: "how do I look right now?" -> {"action":"see_front_camera","question":"Describe how Rakesh looks right now"}
- User: "what is the dollar to rupee rate today?" -> {"use_tool":"web_search","query":"dollar to rupee rate today"}
- User: "should I carry an umbrella in Hyderabad?" -> {"use_tool":"weather","city":"Hyderabad"}
- User: "tell me a one line joke" -> {"reply":"Why don't scientists trust atoms? Because they make up everything, Rakesh."}
- User: "take this call for me" -> {"action":"take_call_receptionist"}
- User: "decline and tell them I am driving" -> {"action":"reject_call_with_message","message":"Hi, Rakesh is driving right now and will call you back soon."}
- User: "turn on call receptionist, I am in a meeting" -> {"action":"set_receptionist_mode","state":"on"}

${phoneToolsBlock ? phoneToolsBlock + "\n\n" : ""}${serverToolsBlock}`;

  if (memories && memories.length > 0) {
    const factsText = memories.map((m) => `- ${m.fact}`).join("\n");
    prompt += `\n\nSaved long-term memories about Rakesh:\n${factsText}`;
  }
  return prompt;
}

async function callBrainWithFallback(messages, { temperature = 0.2, jsonMode = false, maxTokens = 320 } = {}) {
  let lastError = null;
  for (const model of BRAIN_MODELS) {
    try {
      const payload = {
        model,
        messages,
        temperature,
        max_completion_tokens: maxTokens
      };
      if (jsonMode) {
        payload.response_format = { type: "json_object" };
      }
      const resp = await groq.chat.completions.create(payload);
      const text = resp.choices?.[0]?.message?.content?.trim();
      if (text) return text;
    } catch (error) {
      lastError = error;
      console.warn(`Brain model ${model} failed (json=${jsonMode}):`, error?.message || error);
      if (jsonMode) {
        try {
          const retryResp = await groq.chat.completions.create({
            model,
            messages,
            temperature,
            max_completion_tokens: maxTokens
          });
          const retryText = retryResp.choices?.[0]?.message?.content?.trim();
          if (retryText) return retryText;
        } catch (retryErr) {
          lastError = retryErr;
          console.warn(`Brain model ${model} retry failed:`, retryErr?.message || retryErr);
        }
      }
    }
  }
  throw lastError || new Error("All brain models unavailable");
}

function extractFirstJsonObject(raw) {
  const text = String(raw || "").trim();
  const unfenced = text.replace(/^```(?:json)?\s*/i, "").replace(/```$/i, "").trim();
  if (unfenced.startsWith("{") && unfenced.endsWith("}")) {
    try {
      return JSON.parse(unfenced);
    } catch {}
  }
  const start = unfenced.indexOf("{");
  const end = unfenced.lastIndexOf("}");
  if (start !== -1 && end > start) {
    try {
      return JSON.parse(unfenced.slice(start, end + 1));
    } catch {}
  }
  return null;
}

function toIntOr(val, fallback) {
  if (val === null || val === undefined || val === "") return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

function normalizePhoneAction(parsed, allowedActions) {
  if (!parsed || typeof parsed !== "object") return null;
  const actionType = String(parsed.action || parsed.type || "").trim();
  if (!allowedActions.includes(actionType)) return null;

  return {
    type: actionType,
    contact: typeof parsed.contact === "string" ? parsed.contact.trim() : "",
    message: typeof parsed.message === "string" ? parsed.message.trim() : "",
    app: typeof parsed.app === "string" ? parsed.app.trim() : "",
    destination: typeof parsed.destination === "string" ? parsed.destination.trim() : "",
    state: typeof parsed.state === "string" ? parsed.state.trim() : "",
    direction: typeof parsed.direction === "string" ? parsed.direction.trim() : "",
    hour: toIntOr(parsed.hour, -1),
    minute: toIntOr(parsed.minute, 0),
    seconds: toIntOr(parsed.seconds, 0),
    label: typeof parsed.label === "string" ? parsed.label.trim() : "",
    question: typeof parsed.question === "string" ? parsed.question.trim() : "",
    query: typeof parsed.query === "string" ? parsed.query.trim() : "",
    speaker: Boolean(parsed.speaker)
  };
}

function sanitizeSpokenText(raw) {
  const s = String(raw || "").trim();
  if (!s) return "I hit a snag there, Rakesh. Try again.";
  if (s.startsWith("{") && s.endsWith("}")) {
    const inner = extractFirstJsonObject(s);
    if (inner?.reply) return String(inner.reply).trim();
    return "I didn't quite catch that, Rakesh. Could you say it once more?";
  }
  return s;
}

async function runLiveWebSearchQuery(rawQuery) {
  const query = String(rawQuery || "").replace(/[?!.]+$/g, "").trim();
  if (!query) return "";
  const isGeneralNews = /^(?:latest|today'?s?|top|breaking|current)?\s*(?:news|headlines?)(?:\s+(?:today|now|india))?$/i.test(query);

  const [gNews, bNews, wiki, market] = await Promise.all([
    fetchGoogleNews(query, isGeneralNews),
    fetchBingNews(isGeneralNews ? "top news India today" : query),
    isGeneralNews ? Promise.resolve(null) : fetchWikipediaSummary(query),
    fetchLiveMarketRates(query.toLowerCase())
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

async function executeServerTool(toolObj, originalMessage) {
  const toolName = String(toolObj?.use_tool || "").trim();
  if (toolName === "weather") {
    const city = String(toolObj.city || "").trim();
    const wReply = await fetchWeatherForCity(city);
    return {
      directReply: wReply || (city
        ? `I couldn't fetch the weather for ${city} right now.`
        : "Which city should I check the weather for, Rakesh?"),
      contextBlock: wReply ? `Live weather result: ${wReply}` : ""
    };
  }
  if (toolName === "save_memory") {
    const fact = String(toolObj.fact || "").trim();
    if (fact.length > 2) {
      await addMemory(fact);
      return { directReply: null, contextBlock: `Memory saved: "${fact}". Confirm warmly in 1 natural sentence.` };
    }
    return { directReply: "Tell me what you want me to remember, Rakesh.", contextBlock: "" };
  }
  if (toolName === "forget_memory") {
    const kw = String(toolObj.keyword || "").trim();
    const removed = await forgetMemory(kw);
    return {
      directReply: null,
      contextBlock: removed > 0
        ? `Deleted ${removed} saved memory item(s) matching "${kw}". Confirm briefly.`
        : `No saved memory matched "${kw}". Let Rakesh know casually.`
    };
  }
  if (toolName === "web_search") {
    const q = String(toolObj.query || originalMessage).trim();
    const webData = await runLiveWebSearchQuery(q);
    return {
      directReply: null,
      contextBlock: webData
        ? `Live web search results for "${q}":\n${webData}\n\nUse these real-time facts to answer Rakesh naturally in 1 to 3 crisp spoken sentences without inventing numbers.`
        : `Web search for "${q}" returned no live results right now. Answer honestly if unsure and keep it brief.`
    };
  }
  return { directReply: null, contextBlock: "" };
}

async function runAssistBrain(message, options = {}) {
  const allowActions = options.allowActions !== false;
  const fullAgent = Boolean(options.fullAgent);
  const phoneState = String(options.phoneState || "").trim();
  const allowedActions = fullAgent ? FULL_AGENT_ACTIONS : BASIC_ACTIONS;

  const memoryReply = await handleMemoryCommand(message);
  if (memoryReply) {
    await saveMessage("user", message);
    await saveMessage("assistant", memoryReply);
    return { action: null, reply: memoryReply };
  }

  const [recentMessages, memories] = await Promise.all([
    getRecentMessages(6),
    getAllMemories(25)
  ]);

  const systemContent = buildBrainPrompt({ allowActions, fullAgent, memories, phoneState });
  const historyMsgs = recentMessages.map((m) => ({
    role: m.role === "assistant" ? "assistant" : "user",
    content: String(m.content || "").slice(0, 180)
  }));

  const raw = await callBrainWithFallback(
    [
      { role: "system", content: systemContent },
      ...historyMsgs,
      { role: "user", content: message }
    ],
    { temperature: 0.2, jsonMode: true, maxTokens: 320 }
  );

  const parsed = extractFirstJsonObject(raw);

  if (allowActions && parsed) {
    const actionObj = normalizePhoneAction(parsed, allowedActions);
    if (actionObj) {
      await saveMessage("user", message);
      await saveMessage("assistant", `[Action: ${actionObj.type}]`);
      return { action: actionObj, reply: null };
    }
  }

  if (allowActions && parsed && !parsed.action && !parsed.type && parsed.use_tool && allowedActions.includes(String(parsed.use_tool).trim())) {
    const rescuedAction = normalizePhoneAction({ ...parsed, action: String(parsed.use_tool).trim() }, allowedActions);
    if (rescuedAction) {
      await saveMessage("user", message);
      await saveMessage("assistant", `[Action: ${rescuedAction.type}]`);
      return { action: rescuedAction, reply: null };
    }
  }

  if (parsed && parsed.use_tool) {
    const toolResult = await executeServerTool(parsed, message);
    if (toolResult.directReply && !toolResult.contextBlock) {
      await saveMessage("user", message);
      await saveMessage("assistant", toolResult.directReply);
      return { action: null, reply: toolResult.directReply };
    }

    if (toolResult.contextBlock) {
      const followRaw = await callBrainWithFallback(
        [
          { role: "system", content: `${BASE_SYSTEM_PROMPT}\n\n${toolResult.contextBlock}` },
          ...historyMsgs.slice(-4),
          { role: "user", content: message }
        ],
        { temperature: 0.35, jsonMode: false, maxTokens: 260 }
      );
      const finalReply = sanitizeSpokenText(followRaw);
      await saveMessage("user", message);
      await saveMessage("assistant", finalReply);
      return { action: null, reply: finalReply };
    }
  }

  const directText = parsed?.reply ? String(parsed.reply) : raw;
  const reply = sanitizeSpokenText(directText);
  await saveMessage("user", message);
  await saveMessage("assistant", reply);
  return { action: null, reply };
}

async function detectAction(message) {
  const result = await runAssistBrain(message, { allowActions: true, fullAgent: false });
  return result.action;
}

async function getChatReply(message) {
  const result = await runAssistBrain(message, { allowActions: false, fullAgent: false });
  return result.reply;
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
    `Vamshi backend is running (memory: ${connected ? "neon" : "in-memory"}, voice: neural, vision: face-ready, brain: unified)`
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

    const fullAgent = req.body?.capabilities === "full_agent_v2";
    const phoneState = String(req.body?.phoneState || "").trim();
    const result = await runAssistBrain(message, {
      allowActions: true,
      fullAgent,
      phoneState
    });
    res.json(result);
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
