let session_id = null;

function escapeHtml(unsafe) {
  return unsafe
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function appendMessage(role, content) {
  const div = document.getElementById("messages");
  const msg = document.createElement("div");
  msg.className = role === "user" ? "msg user" : "msg bot";
  msg.innerHTML = content;
  div.appendChild(msg);
  div.scrollTop = div.scrollHeight;
}

async function sendMessage() {
  const input = document.getElementById("user-input");
  const message = input.value.trim();
  if (!message) return;

  appendMessage("user", `<div class="bubble"><b>You</b><br>${escapeHtml(message)}</div>`);
  input.value = "";

  const resp = await fetch("/chat", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ message, session_id })
  });

  const data = await resp.json();
  session_id = data.session_id;

  const r = data.response;
  const meta = `<div class="meta">category: ${escapeHtml(r.category)} | confidence: ${escapeHtml(r.confidence)} | sources: ${escapeHtml((r.sources||[]).join(", ") || "none")}</div>`;
  const body = `<div class="bubble"><b>Tina</b><br>${escapeHtml(r.answer)}<div class="disclaimer">${escapeHtml(r.disclaimer)}</div>${meta}</div>`;
  appendMessage("bot", body);
}

async function clearChat() {
  document.getElementById("messages").innerHTML = "";
  if (session_id) {
    await fetch("/clear", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ session_id })
    });
  }
  session_id = null;
}

document.getElementById("send-btn").addEventListener("click", sendMessage);
document.getElementById("clear-btn").addEventListener("click", clearChat);
document.getElementById("user-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});
