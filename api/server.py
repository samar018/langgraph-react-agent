"""
FastAPI backend for the Multi-Tool AI Agent.

Endpoints
─────────
POST /chat          — send a message, get a response (with tool calls).
POST /chat/stream   — same but streams the final text token-by-token.
DELETE /chat/{sid}  — clear a session's history.
GET  /health        — liveness probe.
GET  /sessions      — list active session IDs.
"""

from __future__ import annotations

import os
import sys
import time
from typing import AsyncGenerator, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from agent import AgentState, graph, memory

load_dotenv()

# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────

app = FastAPI(
    title="Multi-Tool AI Agent",
    description="LangGraph ReAct agent with calculator, Wikipedia, web search, and weather.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Serve UI
# ──────────────────────────────────────────────

_EMBEDDED_UI = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multi-Tool AI Agent</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600&family=Syne:wght@400;600;700;800&display=swap');

  :root {
    --bg:        #0a0c10;
    --surface:   #111318;
    --border:    #1e2330;
    --accent:    #7c6ef7;
    --accent2:   #4fd1c5;
    --accent3:   #f6ad55;
    --danger:    #fc8181;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --tool-calc: #f6ad55;
    --tool-wiki: #68d391;
    --tool-web:  #63b3ed;
    --tool-wthr: #b794f4;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'JetBrains Mono', monospace;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: grid;
    grid-template-columns: 260px 1fr;
    grid-template-rows: 1fr;
    overflow: hidden;
  }

  /* ── Sidebar ── */
  aside {
    background: var(--surface);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 24px 16px;
    gap: 20px;
    overflow-y: auto;
  }

  .logo {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }

  .logo-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
  }

  .logo-text {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 14px;
    line-height: 1.2;
    color: var(--text);
  }

  .logo-text span { color: var(--accent); }

  .section-title {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: var(--muted);
    text-transform: uppercase;
  }

  /* Tools */
  .tools-list { display: flex; flex-direction: column; gap: 8px; }

  .tool-badge {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    cursor: default;
    transition: all 0.2s;
    font-size: 12px;
  }

  .tool-badge.active {
    border-color: currentColor;
    box-shadow: 0 0 10px -2px currentColor;
    background: color-mix(in srgb, currentColor 8%, var(--bg));
  }

  .tool-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: currentColor;
    flex-shrink: 0;
  }

  .tool-calc { color: var(--tool-calc); }
  .tool-wiki { color: var(--tool-wiki); }
  .tool-web  { color: var(--tool-web);  }
  .tool-wthr { color: var(--tool-wthr); }

  /* Sessions */
  .session-controls { display: flex; flex-direction: column; gap: 8px; }

  .session-id-display {
    font-size: 11px;
    color: var(--muted);
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    word-break: break-all;
  }

  .btn-small {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 7px 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--muted);
    cursor: pointer;
    transition: all 0.15s;
    text-align: left;
  }

  .btn-small:hover { border-color: var(--accent); color: var(--accent); }
  .btn-small.danger:hover { border-color: var(--danger); color: var(--danger); }

  /* Stats */
  .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }

  .stat-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }

  .stat-num {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 22px;
    color: var(--accent);
  }

  .stat-label { font-size: 10px; color: var(--muted); margin-top: 2px; }

  /* Example prompts */
  .examples { display: flex; flex-direction: column; gap: 6px; }

  .example-btn {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    padding: 8px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--muted);
    cursor: pointer;
    text-align: left;
    transition: all 0.15s;
    line-height: 1.4;
  }

  .example-btn:hover { border-color: var(--accent2); color: var(--accent2); }

  /* ── Main area ── */
  main {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  header {
    padding: 20px 28px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }

  .header-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 18px;
  }

  .status-pill {
    display: flex; align-items: center; gap: 7px;
    padding: 5px 12px;
    border-radius: 100px;
    border: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
  }

  .status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--accent2);
    animation: pulse 2s infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
  }

  /* Chat */
  #chat {
    flex: 1;
    overflow-y: auto;
    padding: 24px 28px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    scroll-behavior: smooth;
  }

  #chat::-webkit-scrollbar { width: 4px; }
  #chat::-webkit-scrollbar-track { background: transparent; }
  #chat::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

  /* Messages */
  .msg {
    display: flex;
    gap: 14px;
    max-width: 820px;
    animation: fadeUp 0.25s ease both;
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .msg.user { align-self: flex-end; flex-direction: row-reverse; }

  .avatar {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
    margin-top: 2px;
  }

  .msg.user .avatar {
    background: linear-gradient(135deg, var(--accent), #a78bfa);
  }

  .msg.ai .avatar {
    background: linear-gradient(135deg, var(--accent2), var(--accent));
  }

  .msg-body { display: flex; flex-direction: column; gap: 8px; flex: 1; }

  .bubble {
    padding: 14px 16px;
    border-radius: 12px;
    line-height: 1.65;
    font-size: 13px;
    white-space: pre-wrap;
    word-break: break-word;
  }

  .msg.user .bubble {
    background: var(--accent);
    color: #fff;
    border-radius: 12px 4px 12px 12px;
    align-self: flex-end;
  }

  .msg.ai .bubble {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px 12px 12px 12px;
    align-self: flex-start;
  }

  /* Tool traces */
  .tool-trace {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    font-size: 11px;
  }

  .tool-trace-header {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    background: color-mix(in srgb, var(--accent) 6%, var(--bg));
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    user-select: none;
  }

  .tool-trace-header:hover { background: color-mix(in srgb, var(--accent) 12%, var(--bg)); }

  .tool-name {
    font-weight: 600;
    font-size: 11px;
  }

  .tool-chevron { margin-left: auto; color: var(--muted); transition: transform 0.2s; }
  .tool-trace.open .tool-chevron { transform: rotate(180deg); }

  .tool-body { display: none; padding: 10px 12px; }
  .tool-trace.open .tool-body { display: block; }

  .tool-section-label {
    font-size: 9px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
  }

  .tool-code {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 8px;
    font-size: 11px;
    white-space: pre-wrap;
    word-break: break-all;
    margin-bottom: 10px;
    color: var(--text);
  }

  .meta { font-size: 10px; color: var(--muted); display: flex; gap: 12px; }

  /* Thinking indicator */
  .thinking {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    animation: fadeUp 0.2s ease both;
  }

  .thinking-bubble {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px 12px 12px 12px;
    padding: 14px 18px;
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 12px;
    color: var(--muted);
  }

  .dots { display: flex; gap: 4px; }

  .dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--accent);
    animation: bounce 1.2s infinite ease;
  }

  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }

  @keyframes bounce {
    0%, 80%, 100% { transform: translateY(0); opacity: 0.4; }
    40%           { transform: translateY(-6px); opacity: 1; }
  }

  /* Input */
  .input-area {
    padding: 16px 28px 20px;
    border-top: 1px solid var(--border);
    display: flex;
    gap: 10px;
    flex-shrink: 0;
    background: var(--surface);
  }

  #input {
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    color: var(--text);
    resize: none;
    outline: none;
    min-height: 48px;
    max-height: 160px;
    line-height: 1.5;
    transition: border-color 0.15s;
  }

  #input:focus { border-color: var(--accent); }
  #input::placeholder { color: var(--muted); }

  #send {
    background: linear-gradient(135deg, var(--accent), #a78bfa);
    border: none;
    border-radius: 10px;
    width: 48px;
    min-width: 48px;
    cursor: pointer;
    font-size: 18px;
    color: #fff;
    transition: all 0.15s;
    align-self: flex-end;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  #send:hover { transform: scale(1.05); }
  #send:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

  /* Scrollbar global */
  ::-webkit-scrollbar { width: 4px; height: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

  /* Welcome */
  .welcome {
    margin: auto;
    text-align: center;
    padding: 40px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 16px;
  }

  .welcome-icon {
    width: 64px; height: 64px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 20px;
    display: flex; align-items: center; justify-content: center;
    font-size: 28px;
    box-shadow: 0 0 40px -10px var(--accent);
  }

  .welcome h2 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 24px;
  }

  .welcome p { font-size: 12px; color: var(--muted); max-width: 360px; line-height: 1.7; }

  .api-warning {
    background: color-mix(in srgb, var(--accent3) 10%, var(--bg));
    border: 1px solid var(--accent3);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 11px;
    color: var(--accent3);
    max-width: 440px;
    line-height: 1.6;
    text-align: left;
  }

  .api-warning strong { display: block; margin-bottom: 4px; font-size: 12px; }

  /* Config panel */
  .config-area {
    padding: 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
  }

  .config-row { display: flex; flex-direction: column; gap: 4px; margin-bottom: 10px; }
  .config-row:last-child { margin-bottom: 0; }

  .config-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }

  .config-input {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 6px 8px;
    color: var(--text);
    outline: none;
    width: 100%;
    transition: border-color 0.15s;
  }

  .config-input:focus { border-color: var(--accent); }

  .btn-apply {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 7px 12px;
    border-radius: 6px;
    border: none;
    background: var(--accent);
    color: #fff;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.15s;
  }

  .btn-apply:hover { opacity: 0.85; }
</style>
</head>
<body>

<!-- ── Sidebar ── -->
<aside>
  <div class="logo">
    <div class="logo-icon">🤖</div>
    <div class="logo-text">Multi<span>Tool</span><br>AI Agent</div>
  </div>

  <div>
    <div class="section-title" style="margin-bottom:10px">Tools</div>
    <div class="tools-list">
      <div class="tool-badge tool-calc" id="badge-calculator">
        <div class="tool-dot"></div> calculator
      </div>
      <div class="tool-badge tool-wiki" id="badge-wikipedia_search">
        <div class="tool-dot"></div> wikipedia
      </div>
      <div class="tool-badge tool-web" id="badge-web_search">
        <div class="tool-dot"></div> web_search
      </div>
      <div class="tool-badge tool-wthr" id="badge-weather">
        <div class="tool-dot"></div> weather
      </div>
    </div>
  </div>

  <div>
    <div class="section-title" style="margin-bottom:10px">Stats</div>
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-num" id="stat-turns">0</div>
        <div class="stat-label">Turns</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" id="stat-calls">0</div>
        <div class="stat-label">Tool calls</div>
      </div>
    </div>
  </div>

  <div>
    <div class="section-title" style="margin-bottom:10px">Session</div>
    <div class="session-controls">
      <div class="session-id-display" id="session-display">default</div>
      <button class="btn-small" onclick="newSession()">+ new session</button>
      <button class="btn-small danger" onclick="clearSession()">↺ clear history</button>
    </div>
  </div>

  <div>
    <div class="section-title" style="margin-bottom:10px">API Config</div>
    <div class="config-area">
      <div class="config-row">
        <label class="config-label">Backend URL</label>
        <input class="config-input" id="api-url" value="http://localhost:8000" placeholder="http://localhost:8000">
      </div>
      <button class="btn-apply" onclick="applyConfig()">Apply</button>
    </div>
  </div>

  <div>
    <div class="section-title" style="margin-bottom:8px">Try these</div>
    <div class="examples">
      <button class="example-btn" onclick="useExample(this)">What is 2^32 + sqrt(1764)?</button>
      <button class="example-btn" onclick="useExample(this)">Summarise the history of the internet</button>
      <button class="example-btn" onclick="useExample(this)">What's the weather in Tokyo?</button>
      <button class="example-btn" onclick="useExample(this)">Search the web for latest AI news</button>
      <button class="example-btn" onclick="useExample(this)">Who invented calculus and when?</button>
    </div>
  </div>
</aside>

<!-- ── Main ── -->
<main>
  <header>
    <div class="header-title">Agent Chat</div>
    <div class="status-pill">
      <div class="status-dot"></div>
      LangGraph · claude-sonnet-4
    </div>
  </header>

  <div id="chat">
    <div class="welcome" id="welcome">
      <div class="welcome-icon">⚡</div>
      <h2>Multi-Tool Agent</h2>
      <p>Ask me anything. I'll automatically choose the right tool — calculator, Wikipedia, web search, or weather — to answer your question.</p>
      <div class="api-warning">
        <strong>⚠ Setup required</strong>
        Start the FastAPI backend first:<br>
        <code>uvicorn api.server:app --reload</code><br><br>
        Add your keys to <code>.env</code> (see <code>.env.example</code>).
        The UI calls <strong>your local server</strong> at <code>localhost:8000</code>.
      </div>
    </div>
  </div>

  <div class="input-area">
    <textarea id="input" rows="1" placeholder="Ask me anything…"
      onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendMessage()}"
      oninput="autoResize(this)"></textarea>
    <button id="send" onclick="sendMessage()">↑</button>
  </div>
</main>

<script>
let sessionId = 'default';
let apiBase   = 'http://localhost:8000';
let turns     = 0;
let toolCalls = 0;

const TOOL_COLORS = {
  calculator:       'var(--tool-calc)',
  wikipedia_search: 'var(--tool-wiki)',
  web_search:       'var(--tool-web)',
  weather:          'var(--tool-wthr)',
};

const TOOL_ICONS = {
  calculator:       '🧮',
  wikipedia_search: '📖',
  web_search:       '🔍',
  weather:          '🌤',
};

// ── Config ──────────────────────────────────

function applyConfig() {
  apiBase = document.getElementById('api-url').value.trim().replace(/\\/$/, '');
  flash('API URL updated');
}

function flash(msg) {
  const el = document.getElementById('api-url');
  el.style.borderColor = 'var(--accent2)';
  setTimeout(() => el.style.borderColor = '', 800);
}

// ── Session ──────────────────────────────────

function newSession() {
  sessionId = 'session-' + Math.random().toString(36).slice(2, 8);
  document.getElementById('session-display').textContent = sessionId;
  document.getElementById('chat').innerHTML = '';
  turns = 0; toolCalls = 0;
  updateStats();
  showWelcome();
}

async function clearSession() {
  try {
    await fetch(`${apiBase}/chat/${sessionId}`, { method: 'DELETE' });
  } catch (_) {}
  document.getElementById('chat').innerHTML = '';
  turns = 0; toolCalls = 0;
  updateStats();
  showWelcome();
}

function showWelcome() {
  const w = document.createElement('div');
  w.className = 'welcome';
  w.id = 'welcome';
  w.innerHTML = `
    <div class="welcome-icon">⚡</div>
    <h2>Multi-Tool Agent</h2>
    <p>Ask me anything. I'll automatically choose the right tool to answer.</p>`;
  document.getElementById('chat').appendChild(w);
}

// ── Stats ────────────────────────────────────

function updateStats() {
  document.getElementById('stat-turns').textContent = turns;
  document.getElementById('stat-calls').textContent = toolCalls;
}

// ── Tool badges ──────────────────────────────

function flashTool(name) {
  const el = document.getElementById('badge-' + name);
  if (!el) return;
  el.classList.add('active');
  setTimeout(() => el.classList.remove('active'), 2000);
}

// ── UI helpers ───────────────────────────────

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 160) + 'px';
}

function useExample(btn) {
  document.getElementById('input').value = btn.textContent;
  autoResize(document.getElementById('input'));
  document.getElementById('input').focus();
}

function scrollBottom() {
  const c = document.getElementById('chat');
  c.scrollTop = c.scrollHeight;
}

// ── Render helpers ───────────────────────────

function renderToolTrace(tc) {
  const color = TOOL_COLORS[tc.tool] || 'var(--accent)';
  const icon  = TOOL_ICONS[tc.tool]  || '🔧';
  const inputStr = JSON.stringify(tc.input, null, 2);
  const id = 'trace-' + Math.random().toString(36).slice(2);
  return `
    <div class="tool-trace" id="${id}">
      <div class="tool-trace-header" onclick="toggleTrace('${id}')">
        <span style="color:${color}">${icon}</span>
        <span class="tool-name" style="color:${color}">${tc.tool}</span>
        <span class="tool-chevron">▾</span>
      </div>
      <div class="tool-body">
        <div class="tool-section-label">Input</div>
        <div class="tool-code">${escHtml(inputStr)}</div>
        <div class="tool-section-label">Output</div>
        <div class="tool-code">${escHtml(tc.output.slice(0, 800))}${tc.output.length > 800 ? '…' : ''}</div>
      </div>
    </div>`;
}

function toggleTrace(id) {
  document.getElementById(id).classList.toggle('open');
}

function escHtml(s) {
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function addMessage(role, content, toolTraces = []) {
  const welcome = document.getElementById('welcome');
  if (welcome) welcome.remove();

  const chat = document.getElementById('chat');
  const div  = document.createElement('div');
  div.className = 'msg ' + role;

  const avatar = role === 'user' ? '👤' : '🤖';
  const tracesHtml = toolTraces.map(renderToolTrace).join('');

  div.innerHTML = `
    <div class="avatar">${avatar}</div>
    <div class="msg-body">
      ${tracesHtml}
      <div class="bubble">${escHtml(content)}</div>
      <div class="meta">
        <span>${new Date().toLocaleTimeString()}</span>
        ${toolTraces.length ? `<span>${toolTraces.length} tool call${toolTraces.length>1?'s':''}</span>` : ''}
      </div>
    </div>`;

  chat.appendChild(div);
  scrollBottom();
}

function showThinking() {
  const chat = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = 'thinking';
  div.id = 'thinking';
  div.innerHTML = `
    <div class="avatar" style="background:linear-gradient(135deg,var(--accent2),var(--accent))">🤖</div>
    <div class="thinking-bubble">
      <div class="dots">
        <div class="dot"></div>
        <div class="dot"></div>
        <div class="dot"></div>
      </div>
      <span id="thinking-label">Reasoning…</span>
    </div>`;
  chat.appendChild(div);
  scrollBottom();
}

function hideThinking() {
  const el = document.getElementById('thinking');
  if (el) el.remove();
}

function setThinkingLabel(text) {
  const el = document.getElementById('thinking-label');
  if (el) el.textContent = text;
}

// ── Send ─────────────────────────────────────

async function sendMessage() {
  const input = document.getElementById('input');
  const send  = document.getElementById('send');
  const text  = input.value.trim();
  if (!text) return;

  input.value = '';
  input.style.height = '';
  input.disabled = true;
  send.disabled  = true;

  addMessage('user', text);
  showThinking();

  try {
    setThinkingLabel('Calling LLM…');

    const res = await fetch(`${apiBase}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    });

    if (!res.ok) {
      const err = await res.text();
      throw new Error(`HTTP ${res.status}: ${err}`);
    }

    const data = await res.json();

    // Flash tool badges
    (data.tool_calls || []).forEach(tc => {
      flashTool(tc.tool);
      toolCalls++;
    });

    turns++;
    updateStats();
    hideThinking();
    addMessage('ai', data.message, data.tool_calls || []);

  } catch (err) {
    hideThinking();
    addMessage('ai',
      `⚠ Could not reach the backend.\\n\\n${err.message}\\n\\nMake sure:\\n• uvicorn is running on ${apiBase}\\n• ANTHROPIC_API_KEY is set in .env`,
      []
    );
  } finally {
    input.disabled = false;
    send.disabled  = false;
    input.focus();
  }
}
</script>
</body>
</html>
"""

@app.get("/", include_in_schema=False)
def serve_ui():
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=_EMBEDDED_UI)

# ──────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field("default", max_length=64)


class ToolCallInfo(BaseModel):
    tool: str
    input: dict
    output: str


class ChatResponse(BaseModel):
    session_id: str
    message: str
    tool_calls: list[ToolCallInfo]
    duration_ms: int


# ──────────────────────────────────────────────
# Helper: run graph and collect response
# ──────────────────────────────────────────────

def _run_agent(session_id: str, user_text: str) -> ChatResponse:
    t0 = time.monotonic()

    # Build state: existing history + new user message
    history = memory.get(session_id)
    new_user_msg = HumanMessage(content=user_text)
    state = AgentState(messages=history + [new_user_msg], session_id=session_id)

    # Run the graph (synchronous invoke — use astream for streaming)
    result = graph.invoke(state)

    # Collect new messages (everything after the history we passed in)
    new_messages = result["messages"][len(history):]

    # Persist the full updated history
    memory.append(session_id, new_messages)

    # Extract final AI text
    ai_text = ""
    tool_calls_info: list[ToolCallInfo] = []

    for msg in new_messages:
        if isinstance(msg, AIMessage) and isinstance(msg.content, str):
            ai_text = msg.content
        elif isinstance(msg, ToolMessage):
            # Match with the corresponding AIMessage tool_calls for input info
            pass

    # Pair up tool calls and results
    ai_messages = [m for m in new_messages if isinstance(m, AIMessage)]
    tool_messages = [m for m in new_messages if isinstance(m, ToolMessage)]

    for ai_msg in ai_messages:
        if hasattr(ai_msg, "tool_calls"):
            for tc in ai_msg.tool_calls or []:
                # Find matching ToolMessage by tool_call_id
                result_msg = next(
                    (t for t in tool_messages if t.tool_call_id == tc["id"]), None
                )
                tool_calls_info.append(
                    ToolCallInfo(
                        tool=tc["name"],
                        input=tc["args"],
                        output=result_msg.content if result_msg else "",
                    )
                )

    duration = int((time.monotonic() - t0) * 1000)
    return ChatResponse(
        session_id=session_id,
        message=ai_text,
        tool_calls=tool_calls_info,
        duration_ms=duration,
    )


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": "claude-sonnet-4-20250514"}


@app.get("/sessions")
def list_sessions():
    return {"sessions": memory.all_sessions()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a message and receive the agent's full response."""
    try:
        return _run_agent(req.session_id, req.message)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Stream the agent's final text response token-by-token using
    Server-Sent Events. Tool calls still run synchronously before
    streaming begins.
    """
    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            resp = _run_agent(req.session_id, req.message)
            # Emit tool call summary first
            if resp.tool_calls:
                tools_used = ", ".join(t.tool for t in resp.tool_calls)
                yield f"data: [Tools used: {tools_used}]\n\n"
            # Stream final text word-by-word (simulated streaming from sync call)
            for word in resp.message.split(" "):
                yield f"data: {word} \n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: [ERROR] {exc}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.delete("/chat/{session_id}")
def clear_session(session_id: str):
    """Clear conversation history for a session."""
    memory.clear(session_id)
    return {"cleared": session_id}


# ──────────────────────────────────────────────
# Dev runner
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=True,
    )
