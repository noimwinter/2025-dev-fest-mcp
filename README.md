# RAG Embedding MCP Service (Gemini 2.5 Pro)

A lightweight **Retrieval-Augmented Generation (RAG)** backend and frontend built with **Node.js**, **Express**, and **Google Gemini models**.  
This project allows you to generate embeddings, store text vectors, search using cosine similarity, and query Gemini using retrieved context.


## 📌 Features

### 🔹 Generate Embeddings
Create **High Dimensional Vector Space** using Gemini’s `text-embedding-004`.

### 🔹 In-Memory Vector Store
Store your documents and embeddings directly in memory (resets on restart).

### 🔹 RAG Query Pipeline
1. Embed the user query  
2. Find the closest stored vectors using cosine similarity  
3. Feed the relevant context to **gemini-2.5-pro**  
4. Return a synthesized answer  

### 🔹 Simple Frontend
A UI (served from `/public`) that:
- Accepts user text  
- Generates embeddings  
- Displays the vector length  
- Allows embedding download as `.json`  

## 🛠️ Tech Stack

**Backend**
- Node.js  
- Express  
- Google Generative AI (`@google/generative-ai`)  
- dotenv  

**Frontend**
- HTML + CSS + JavaScript  
- Served from Express static folder

## 🔧 Installation

### 1. Install dependencies
```bash
npm install
```

```Add API in .env
cp env.example .env
```

```Start frontend
npm start
```
