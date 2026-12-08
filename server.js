import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import Groq from "groq-sdk";

dotenv.config();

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

let chatHistory = [
  {
    role: "system",
    content: "You are Vamshi, a helpful AI assistant created by Rakesh."
  }
];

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

3. If the user is NOT requesting an action (questions, greetings, general chat), reply with exactly:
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
"what is the capital of France" -> NO_ACTION
"tell me a joke" -> NO_ACTION`;

function parseActionResponse(raw) {
  if (!raw) return null;

  // Strip optional ```json ... ``` fences BEFORE checking for "{"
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
  const nextHistory = [
    chatHistory[0],
    ...chatHistory.slice(1).slice(-19),
    { role: "user", content: message }
  ];

  const response = await groq.chat.completions.create({
    model: CHAT_MODEL,
    messages: nextHistory
  });

  const reply =
    response.choices?.[0]?.message?.content || "I could not create a reply.";

  chatHistory = [
    ...nextHistory,
    { role: "assistant", content: reply }
  ];

  if (chatHistory.length > 21) {
    chatHistory = [chatHistory[0], ...chatHistory.slice(-20)];
  }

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

app.get("/", (req, res) => {
  res.send("Vamshi backend is running");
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

    // Accept image.data (new/web), image.image (older APK), or raw string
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
});
