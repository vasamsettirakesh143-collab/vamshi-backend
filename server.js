import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import Groq from "groq-sdk";
import pg from "pg";

dotenv.config();

const { Pool } = pg;
const app = express();
app.use(cors());
app.use(express.json({ limit: "15mb" }));

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

const CHAT_MODEL = "openai/gpt-oss-20b";
const GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english";
const GROQ_TTS_VOICE = "daniel";
const GROQ_TTS_MAX_CHARS = 195;
const EDGE_VOICE_JARVIS = "en-GB-RyanNeural";
const EDGE_VOICE_INDIAN = "en-IN-PrabhatNeural";

const ALLOWED_ACTIONS = ["whatsapp", "call", "open_app", "navigate"];
const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"];
const VISION_MODELS = [
  "qwen/qwen3.8-27b",
  "meta-llama/llama-4-scout-17b-16e-instruct"
];

const BASE_SYSTEM_PROMPT = `You are Vamshi, Rakesh's personal AI assistant inspired by JARVIS from Iron Man.
Personality: calm, sharp, confident, loyal, and occasionally dry-witted — never robotic, stiff, or overly apologetic.
Address: call him Rakesh or occasionally sir, naturally, not in every sentence.
Voice rules (CRITICAL — your replies are spoken aloud):
- Keep answers to 1 to 3 crisp, natural spoken sentences. Aim under 180 characters whenever a short answer works.
- Never use markdown, asterisks, bullet points, numbered lists, hashtags, backticks, or emojis.
- Never say "As an AI" or "Sure, here is". Jump straight to the point like a real assistant standing beside him.
- If the user sends raw phone screen text, ignore status bars, battery icons, back buttons, and UI clutter. Give a sharp, human summary or suggest a natural reply.
- Use saved long-term memories about Rakesh subtly and naturally when relevant.`;

const ACTION_SYSTEM_PROMPT = `You are the action-detection brain of an Android voice assistant called Vamshi.
Decide whether the user wants the phone to PERFORM an action, or whether they are asking a question / chatting.

Supported actions:
- whatsapp: send or open a WhatsApp message. Fields: contact, message (empty string if only opening chat).
- call: phone call. Fields: contact.
- open_app: open an installed app. Fields: app.
- navigate: start Google Maps navigation. Fields: destination.

Rules:
1. If the user wants an action, reply ONLY with valid JSON:
   {"action":"whatsapp","contact":"amma","message":"hi"}
   {"action":"call","contact":"rakesh"}
   {"action":"open_app","app":"youtube"}
   {"action":"navigate","destination":"Tirupati"}
2. For whatsapp, extract message text from "saying ...", "that ...", or text after the contact name. Otherwise use "".
3. If NOT an action (questions, greetings, chat, screen questions, remembering facts), reply ONLY:
   NO_ACTION
4. Never invent actions. If unsure, reply NO_ACTION.
5. Ignore unsupported actions (alarms, SMS, emails) and reply NO_ACTION.`;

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
      return "My memory vault is empty for now, sir. Tell me something to remember anytime.";
    }
    const list = memories.map((m) => m.fact).join("; ");
    return `Here is what I have on file for you: ${list}.`;
  }

  const rememberMatch = trimmed.match(/^(?:please\s+)?remember(?:\s+that)?\s+(.+)$/i);
  if (rememberMatch && rememberMatch[1].trim().length > 2) {
    const fact = rememberMatch[1].trim();
    await addMemory(fact);
    return `Noted, sir. I will remember that ${fact}.`;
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
  if (!process.env.GROQ_API_KEY) return null;
  if (text.length > GROQ_TTS_MAX_CHARS) return null;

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

  // Tier 1: Groq Orpheus (ultra-natural, short replies up to 195 chars)
  if (pref !== "indian" && cleaned.length <= GROQ_TTS_MAX_CHARS && process.env.GROQ_API_KEY) {
    try {
      const result = await synthesizeGroqTTS(cleaned);
      if (result) return result;
    } catch (error) {
      console.warn("Groq TTS fallback -> Edge:", error.message);
    }
  }

  // Tier 2: Microsoft Edge Neural TTS (unlimited length, British Jarvis or Indian)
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
    destination: typeof parsed.destination === "string" ? parsed.destination : ""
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

async function getChatReply(message) {
  const memoryReply = await handleMemoryCommand(message);
  if (memoryReply) {
    await saveMessage("user", message);
    await saveMessage("assistant", memoryReply);
    return memoryReply;
  }

  const [recentMessages, memories] = await Promise.all([
    getRecentMessages(20),
    getAllMemories(50)
  ]);

  let systemContent = BASE_SYSTEM_PROMPT;
  if (memories.length > 0) {
    const factsText = memories.map((m) => `- ${m.fact}`).join("\n");
    systemContent += `\n\nSaved long-term memories about Rakesh:\n${factsText}`;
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
    temperature: 0.7
  });

  const reply =
    response.choices?.[0]?.message?.content?.trim() || "I hit a snag there, sir. Try that again.";
  await saveMessage("user", message);
  await saveMessage("assistant", reply);
  return reply;
}

async function askVision(message, dataUrl) {
  let lastError = null;
  for (const model of VISION_MODELS) {
    try {
      const response = await groq.chat.completions.create({
        model,
        messages: [
          {
            role: "system",
            content:
              "You are Vamshi, Rakesh's sharp JARVIS-style assistant. Answer in 1 to 3 concise spoken sentences with zero markdown or emojis."
          },
          {
            role: "user",
            content: [
              { type: "text", text: message },
              { type: "image_url", image_url: { url: dataUrl } }
            ]
          }
        ],
        temperature: 0.3,
        max_completion_tokens: 300
      });
      const reply = response.choices?.[0]?.message?.content?.trim();
      if (reply) return reply;
    } catch (error) {
      lastError = error;
      console.error("Vision model failed: " + model, error);
    }
  }
  throw lastError || new Error("No vision model available");
}

// --- ROUTES ---
app.get("/", async (req, res) => {
  const connected = await ensureDbReady();
  res.send(`Vamshi backend is running (memory: ${connected ? "neon" : "in-memory"}, voice: neural)`);
});

app.get("/tts/test", async (req, res) => {
  const voice = String(req.query?.voice || "jarvis");
  const sample = String(
    req.query?.text || "Systems online, sir. Vamshi neural voice is ready when you are."
  );
  const audio = await synthesizeSpeech(sample, voice);
  if (!audio) {
    return res.status(503).json({ error: "Neural TTS temporarily unavailable" });
  }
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
    if (!audio) {
      return res.status(503).json({ error: "Neural TTS unavailable" });
    }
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
    if (!message) return res.status(400).json({ reply: "Say that again, sir." });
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
    if (!message) return res.status(400).json({ action: null, reply: "Say that again, sir." });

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
    const image = req.body?.image;
    const rawImage =
      typeof image === "string"
        ? image
        : typeof image?.data === "string" && image.data
          ? image.data
          : typeof image?.image === "string" && image.image
            ? image.image
            : "";

    if (!rawImage) return res.status(400).json({ reply: "No image came through, sir." });

    const mimeType = ALLOWED_MIME_TYPES.includes(image?.mimeType) ? image.mimeType : "image/jpeg";
    let cleanBase64 = rawImage;
    const marker = "base64,";
    const markerIndex = cleanBase64.indexOf(marker);
    if (markerIndex !== -1) cleanBase64 = cleanBase64.substring(markerIndex + marker.length);

    if (cleanBase64.length > 12 * 1024 * 1024) {
      return res.status(413).json({ reply: "That image is too large. Try another shot." });
    }

    const dataUrl = `data:${mimeType};base64,${cleanBase64}`;
    const reply = await askVision(message, dataUrl);
    await saveMessage("user", `[Camera] ${message}`);
    await saveMessage("assistant", reply);
    res.json({ reply });
  } catch (error) {
    console.error("Vision error:", error);
    res.status(500).json({ reply: "Visual systems are temporarily down, sir." });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log("Server running on port " + PORT);
  ensureDbReady();
});
