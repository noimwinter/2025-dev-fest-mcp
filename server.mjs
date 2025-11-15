import express from "express";
import dotenv from "dotenv";
import { GoogleGenerativeAI } from "@google/generative-ai";
import path from "path";
import { fileURLToPath } from "url";

// --- Setup paths & env ---
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config();

// --- Create Express app ---
const app = express();
app.use(express.json());

// Serve static frontend from ./public
app.use(express.static(path.join(__dirname, "public")));

// --- Gemini client ---
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// In-memory vector store
const vectorStore = [];

// Generate embeddings using text-embedding-004
async function embedText(text) {
  const embeddingModel = genAI.getGenerativeModel({
    model: "text-embedding-004",
  });

  const result = await embeddingModel.embedContent({
    content: {
      parts: [{ text }]
    }
  });

  return result.embedding.values;
}

// Cosine similarity
function cosineSimilarity(a, b) {
  const dot = a.reduce((sum, v, i) => sum + v * b[i], 0);
  const magA = Math.sqrt(a.reduce((sum, v) => sum + v * v, 0));
  const magB = Math.sqrt(b.reduce((sum, v) => sum + v * v, 0));
  return dot / (magA * magB || 1e-9);
}

// Store document
app.post("/store", async (req, res) => {
  try {
    const { id, text } = req.body;
    if (!id || !text) {
      return res.status(400).json({ error: "id and text required" });
    }

    const embedding = await embedText(text);
    vectorStore.push({ id, text, embedding });

    res.json({ ok: true, id, count: vectorStore.length });
  } catch (err) {
    console.error("Error in /store:", err);
    res.status(500).json({ error: err.message });
  }
});

// Query RAG
app.post("/query", async (req, res) => {
  try {
    const { query } = req.body;
    if (!query) return res.status(400).json({ error: "query is required" });

    const queryEmbedding = await embedText(query);

    const ranked = vectorStore
      .map(doc => ({
        ...doc,
        score: cosineSimilarity(queryEmbedding, doc.embedding),
      }))
      .sort((a, b) => b.score - a.score);

    const topDocs = ranked.slice(0, 3);
    const context = topDocs.map(d => d.text).join("\n\n");

    const model = genAI.getGenerativeModel({ model: "gemini-2.5-pro" });

    const prompt = `
You are a helpful assistant. Use the following context to answer.

CONTEXT:
${context}

QUESTION:
${query}

Answer concisely but clearly.
    `;

    const result = await model.generateContent(prompt);
    const textResult = result.response.text();

    res.json({ answer: textResult, topDocs });
  } catch (err) {
    console.error("Error in /query:", err);
    res.status(500).json({ error: err.message });
  }
});

// Return raw embedding as JSON
app.post("/embed", async (req, res) => {
  try {
    const { text, id } = req.body;
    if (!text) {
      return res.status(400).json({ error: "text is required" });
    }

    const embedding = await embedText(text);

    res.json({
      id: id || null,
      text,
      embedding,
      dimension: embedding.length,
    });
  } catch (err) {
    console.error("Error in /embed:", err);
    res.status(500).json({ error: err.message || String(err) });
  }
});

// --- Start server LAST ---
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`RAG server running on http://localhost:${PORT}`);
});