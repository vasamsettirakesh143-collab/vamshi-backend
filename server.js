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

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY
});

const CHAT_MODEL = "openai/gpt-oss-20b";
const ALLOWED_ACTIONS = ["whatsapp", "call", "open_app", "navigate"];
const ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/webp"];
const VISION_MODELS = [
  "qwen/qwen3.8-27b",
  "meta-llama/llama-4-scout-17b-16e-instruct"
];

const BASE_SYSTEM_PROMPT =
  "You are Vamshi, a helpful, smart AI assistant created by Rakesh. " +
  "Be concise, natural, and personal. Remember and use any saved facts about Rakesh naturally when relevant.";

const ACTION_SYSTEM_PROMPT = `You are the action-detection brain of an Android voice assistant called Vamshi.

The user's spoken command will be given to you. Decide whether the user wants the phone to PERFORM an action, or whether they are just asking a question / chatting.

You may return ONE of these actions:

- whatsapp: send or open a WhatsApp message. Fields: contact (name as spoken), message (the text to send, may be empty if they only want the chat opened).
- call: phone call. Fields: contact (name as spoken).
- open_app: open an installed app. Fields: app (app name as spoken).
- navigate: start Google Maps navigation. Fields: destination.

Rules:

1. If the user wants an action, reply ONLY with valid JSON, nothing else, in this exact format:
   {"action":"whatsapp","contact":"amma","message":"hi"}
   {"action":"call","contact":"rakesh"}
   {"action":"open_app","app":"youtube"}
   {"action":"navigate","destination":"Tirupati"}

2. For whatsapp, extract the message text from phrases like "saying ...", "that ...", or whatever follows the contact name. If no message text is given, use "".

3. If the user is NOT requesting an action (questions, greetings, general chat, remembering facts), reply with exactly:
   NO_ACTION

4. Never invent actions. If unsure, reply NO_ACTION.

5. Ignore requests for actions you do not support (alarms, texts via SMS, emails) and reply NO_ACTION.

Examples:
"text mom I'll be late" -> {"action":"whatsapp","contact":"mom","message":"I'll be late"}
"ping rakesh on whatsapp" -> {"action":"whatsapp","contact":"rakesh","message":""}
"open whatsapp chat with amma" -> {"action":"whatsapp","contact":"amma","message":""}
"call amma" -> {"action":"call","contact":"amma"}
"open youtube" -> {"action":"open_app","app":"youtube"}
"navigate to hyderabad" -> {"action":"navigate","destination":"hyderabad"}
"remember my birthday is June 5" -> NO_ACTION
"what is the capital of France" -> NO_ACTION
"tell me a joke" -> NO_ACTION`;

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
  pool.on("error", (err) => {
    console.error("Neon pool error:", err.message);
  });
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
      await pool.query(
        "INSERT INTO messages (role, content) VALUES ($1, $2)",
        [role, text]
      );
      return;
    } catch (error) {
      console.error("saveMessage DB error:", error.message);
    }
  }

  fallbackHistory.push({
    role,
    content: text,
    created_at: new Date().toISOString()
  });
  if (fallbackHistory.length > 100) {
    fallbackHistory = fallbackHistory.slice(-100);
  }
}

async function getRecentMessages(limit = 20) {
  const safeLimit = Math.min(Math.max(Number(limit) || 20, 1), 200);

  if (await ensureDbReady()) {
    try {
      const result = await pool.query(
        `SELECT role, content, created_at
         FROM (
           SELECT id, role, content, created_at
           FROM messages
           ORDER BY id DESC
           LIMIT $1
         ) sub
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
    fallbackMemories.push({
      id: Date.now(),
      fact: cleaned,
      created_at: new Date().toISOString()
    });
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
  fallbackMemories = fallbackMemories.filter(
    (m) => !m.fact.toLowerCase().includes(cleaned)
  );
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
      return "I don't have any saved long-term memories yet. Tell me something like 'remember my favorite food is biryani'.";
    }
    const list = memories.map((m, i) => `${i + 1}. ${m.fact}`).join("\n");
    return "Here is what I remember about you:\n" + list;
  }

  const rememberMatch = trimmed.match(
    /^(?:please\s+)?remember(?:\s+that)?\s+(.+)$/i
  );
  if (rememberMatch && rememberMatch[1].trim().length > 2) {
    const fact = rememberMatch[1].trim();
    await addMemory(fact);
    return `Got it, Rakesh. I'll remember: ${fact}`;
  }

  const forgetMatch = trimmed.match(
    /^(?:please\s+)?forget(?:\s+about|\s+that)?\s+(.+)$/i
  );
  if (forgetMatch && forgetMatch[1].trim().length > 1) {
    const keyword = forgetMatch[1].trim();
    const removed = await forgetMemory(keyword);
    if (removed > 0) {
      return `Done. I forgot ${removed} saved ${removed === 1 ? "memory" : "memories"} about "${keyword}".`;
    }
    return `I couldn't find any saved memory matching "${keyword}".`;
  }

  return null;
}

// --- AI HELPERS ---
function parseActionResponse(raw) {
  if (!raw) return null;

  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "")
    .trim();

  if (!cleaned.startsWith("{")) {
    return null;
  }

  const parsed = JSON.parse(cleaned);

  if (!ALLOWED_ACTIONS.includes(parsed.action)) {
    return null;
  }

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
    messages: llmMessages
  });

  const reply =
    response.choices?.[0]?.message?.content || "I could not create a reply.";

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
            role: "user",
            content: [
              { type: "text", text: message },
              { type: "image_url", image_url: { url: dataUrl } }
            ]
          }
        ],
        temperature: 0.3,
        max_completion_tokens: 500
      });

      const reply = response.choices?.[0]?.message?.content;
      if (reply) {
        return reply;
      }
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
  res.send(
    `Vamshi backend is running (memory: ${connected ? "neon" : "in-memory"})`
  );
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
    if (!message) {
      return res.status(400).json({ reply: "Please send a message." });
    }

    const reply = await getChatReply(message);
    res.json({ reply });
  } catch (error) {
    console.error("Chat error:", error);
    res.status(500).json({
      reply: "Sorry, my brain is temporarily unavailable."
    });
  }
});

app.post("/action", async (req, res) => {
  const message = String(req.body?.message || "").trim();
  if (!message) {
    return res.status(400).json({ action: null });
  }

  const action = await detectAction(message);
  res.json({ action });
});

app.post("/assist", async (req, res) => {
  try {
    const message = String(req.body?.message || "").trim();
    if (!message) {
      return res.status(400).json({
        action: null,
        reply: "Please send a message."
      });
    }

    const memoryReply = await handleMemoryCommand(message);
    if (memoryReply) {
      await saveMessage("user", message);
      await saveMessage("assistant", memoryReply);
      return res.json({ action: null, reply: memoryReply });
    }

    const action = await detectAction(message);
    if (action) {
      return res.json({ action, reply: null });
    }

    const reply = await getChatReply(message);
    res.json({ action: null, reply });
  } catch (error) {
    console.error("Assist error:", error);
    res.status(500).json({
      action: null,
      reply: "Sorry, my brain is temporarily unavailable."
    });
  }
});

app.post("/vision", async (req, res) => {
  try {
    const message = String(
      req.body?.message || "Describe what you see in this image."
    ).trim();

    const image = req.body?.image;
    const rawImage =
      typeof image === "string"
        ? image
        : typeof image?.data === "string" && image.data
          ? image.data
          : typeof image?.image === "string" && image.image
            ? image.image
            : "";

    if (!rawImage) {
      return res.status(400).json({
        reply: "Please attach an image first."
      });
    }

    const mimeType = ALLOWED_MIME_TYPES.includes(image?.mimeType)
      ? image.mimeType
      : "image/jpeg";

    let cleanBase64 = rawImage;
    const marker = "base64,";
    const markerIndex = cleanBase64.indexOf(marker);
    if (markerIndex !== -1) {
      cleanBase64 = cleanBase64.substring(markerIndex + marker.length);
    }

    if (cleanBase64.length > 12 * 1024 * 1024) {
      return res.status(413).json({
        reply: "This image is too large. Please try again."
      });
    }

    const dataUrl = `data:${mimeType};base64,${cleanBase64}`;
    const reply = await askVision(message, dataUrl);

    // Save only text summary to Neon (never huge base64 images).
    await saveMessage("user", `[Camera] ${message}`);
    await saveMessage("assistant", reply);

    res.json({ reply });
  } catch (error) {
    console.error("Vision error:", error);
    res.status(500).json({
      reply: "Image understanding is temporarily unavailable."
    });
  }
});

const PORT = process.env.PORT || 3000;

app.listen(PORT, () => {
  console.log("Server running on port " + PORT);
  ensureDbReady();
});
