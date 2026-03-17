document.addEventListener("DOMContentLoaded", () => {
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const userInput     = $("#userInput");
  const sendBtn       = $("#sendBtn");
  const messagesEl    = $("#messages");
  const chatContainer = $("#chatContainer");
  const welcomeScreen = $("#welcomeScreen");
  const welcomeSub    = $("#welcomeSub");
  const quickPrompts  = $("#quickPrompts");
  const newChatBtn    = $("#newChatBtn");
  const menuBtn       = $("#menuBtn");
  const sidebar       = $("#sidebar");
  const modeBadge     = $("#modeBadge");
  const historyGroup  = $("#historyGroup");

  const uploadBtn       = $("#uploadBtn");
  const imageInput      = $("#imageInput");
  const imagePreviewBar = $("#imagePreviewBar");
  const imagePreviewImg = $("#imagePreviewImg");
  const imageRemoveBtn  = $("#imageRemoveBtn");

  const llmDot    = $("#llmDot");
  const vlmDot    = $("#vlmDot");
  const llmStatus = $("#llmStatus");
  const vlmStatus = $("#vlmStatus");

  const tempSlider     = $("#temperature");
  const topPSlider     = $("#topP");
  const historySlider  = $("#historyRounds");
  const maxTokenSlider = $("#maxNewTokens");
  const tempVal        = $("#tempVal");
  const topPVal        = $("#topPVal");
  const historyVal     = $("#historyVal");
  const maxTokensVal   = $("#maxTokensVal");

  let conversationMessages = [];
  let isGenerating = false;
  let currentMode = "llm";
  let currentImageB64 = null;

  /* ── Slider Sync ── */
  function bindSlider(slider, display, fixed) {
    slider.addEventListener("input", () => {
      display.textContent = parseFloat(slider.value).toFixed(fixed);
    });
  }
  bindSlider(tempSlider, tempVal, 2);
  bindSlider(topPSlider, topPVal, 2);
  bindSlider(historySlider, historyVal, 0);
  bindSlider(maxTokenSlider, maxTokensVal, 0);

  /* ── Fetch Status ── */
  fetch("/api/status")
    .then((r) => r.json())
    .then((data) => {
      if (data.llm_ready) {
        llmDot.classList.add("ok");
        llmStatus.textContent = "LLM: 已就绪";
      } else {
        llmDot.classList.add("error");
        llmStatus.textContent = "LLM: 未加载";
      }
      if (data.vlm_ready) {
        vlmDot.classList.add("ok");
        vlmStatus.textContent = "VLM: 已就绪";
      } else {
        vlmDot.classList.add("error");
        vlmStatus.textContent = "VLM: 未加载";
      }
      if (data.defaults) {
        const d = data.defaults;
        tempSlider.value = d.temperature;
        tempVal.textContent = d.temperature.toFixed(2);
        topPSlider.value = d.top_p;
        topPVal.textContent = d.top_p.toFixed(2);
        historySlider.value = d.history_rounds;
        historyVal.textContent = d.history_rounds;
        maxTokenSlider.value = d.max_new_tokens;
        maxTokensVal.textContent = d.max_new_tokens;
      }
    })
    .catch(() => {
      llmDot.classList.add("error");
      llmStatus.textContent = "LLM: 连接失败";
      vlmDot.classList.add("error");
      vlmStatus.textContent = "VLM: 连接失败";
    });

  /* ── Mode Switching ── */
  $$(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.mode === currentMode || isGenerating) return;
      $$(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentMode = btn.dataset.mode;
      applyMode();
    });
  });

  function applyMode() {
    const isVlm = currentMode === "vlm";
    modeBadge.textContent = isVlm ? "VLM 看图" : "LLM + LoRA";
    modeBadge.className = "topbar-badge" + (isVlm ? " vlm" : "");

    if (isVlm) {
      uploadBtn.classList.remove("hidden");
      historyGroup.classList.add("hidden");
      userInput.placeholder = "输入关于图片的问题…";
      welcomeSub.textContent = "基于 MoXin 视觉语言模型，上传图片开始对话";
      quickPrompts.classList.add("hidden");
    } else {
      uploadBtn.classList.add("hidden");
      historyGroup.classList.remove("hidden");
      userInput.placeholder = "输入你的问题…";
      welcomeSub.textContent = "基于 MoXin 大语言模型，支持 LoRA 微调推理";
      quickPrompts.classList.remove("hidden");
      removeImage();
    }
    clearChat();
  }

  /* ── Image Upload ── */
  uploadBtn.addEventListener("click", () => imageInput.click());

  imageInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (ev) => {
      currentImageB64 = ev.target.result;
      imagePreviewImg.src = currentImageB64;
      imagePreviewBar.classList.remove("hidden");
      updateSendBtn();
    };
    reader.readAsDataURL(file);
    imageInput.value = "";
  });

  imageRemoveBtn.addEventListener("click", removeImage);

  function removeImage() {
    currentImageB64 = null;
    imagePreviewBar.classList.add("hidden");
    imagePreviewImg.src = "";
    updateSendBtn();
  }

  function updateSendBtn() {
    const hasText = !!userInput.value.trim();
    if (currentMode === "vlm") {
      sendBtn.disabled = !hasText || !currentImageB64 || isGenerating;
    } else {
      sendBtn.disabled = !hasText || isGenerating;
    }
  }

  /* ── Input Handling ── */
  userInput.addEventListener("input", () => {
    userInput.style.height = "auto";
    userInput.style.height = Math.min(userInput.scrollHeight, 180) + "px";
    updateSendBtn();
  });

  userInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) sendMessage();
    }
  });

  sendBtn.addEventListener("click", () => {
    if (!sendBtn.disabled) sendMessage();
  });

  /* ── Quick Prompts ── */
  $$(".quick-prompt").forEach((btn) => {
    btn.addEventListener("click", () => {
      userInput.value = btn.dataset.prompt;
      userInput.dispatchEvent(new Event("input"));
      sendMessage();
    });
  });

  /* ── New Chat ── */
  newChatBtn.addEventListener("click", clearChat);

  function clearChat() {
    conversationMessages = [];
    messagesEl.innerHTML = "";
    messagesEl.classList.add("hidden");
    welcomeScreen.classList.remove("hidden");
    userInput.value = "";
    userInput.style.height = "auto";
    removeImage();
    sendBtn.disabled = true;
  }

  /* ── Sidebar Toggle (mobile) ── */
  menuBtn.addEventListener("click", () => {
    sidebar.classList.toggle("visible");
  });
  chatContainer.addEventListener("click", () => {
    if (sidebar.classList.contains("visible")) {
      sidebar.classList.remove("visible");
    }
  });

  /* ── Markdown → HTML Rendering ── */
  function escapeHtml(text) {
    const d = document.createElement("div");
    d.textContent = text;
    return d.innerHTML;
  }

  function renderMarkdown(raw) {
    const codeBlocks = [];
    let text = raw.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "", code: code.replace(/\n$/, "") });
      return `\x00CODEBLOCK_${idx}\x00`;
    });
    text = escapeHtml(text);
    text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    text = text.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
      const block = codeBlocks[parseInt(idx)];
      const langLabel = block.lang || "code";
      const escaped = escapeHtml(block.code);
      return `<pre><div class="code-header"><span class="lang-tag">${escapeHtml(langLabel)}</span><button class="copy-btn" onclick="copyCode(this)">复制</button></div><code>${escaped}</code></pre>`;
    });
    text = text.replace(/\n/g, "<br>");
    return text;
  }

  window.copyCode = function(btn) {
    const code = btn.closest("pre").querySelector("code").textContent;
    navigator.clipboard.writeText(code).then(() => {
      const orig = btn.textContent;
      btn.textContent = "已复制";
      setTimeout(() => { btn.textContent = orig; }, 1500);
    });
  };

  /* ── Append Message Bubble ── */
  function appendMessage(role, content, imageUrl) {
    const div = document.createElement("div");
    div.className = `msg ${role}`;

    const avatarLabel = role === "user" ? "你" : "M";
    const roleLabel   = role === "user" ? "你" : "MoXin";
    let rendered      = role === "user" ? escapeHtml(content) : renderMarkdown(content);

    let imageHtml = "";
    if (imageUrl && role === "user") {
      imageHtml = `<div class="msg-image"><img src="${imageUrl}" alt="uploaded"></div>`;
    }

    div.innerHTML = `
      <div class="msg-avatar">${avatarLabel}</div>
      <div class="msg-body">
        <div class="msg-role">${roleLabel}</div>
        ${imageHtml}
        <div class="msg-content">${rendered}</div>
      </div>
    `;
    messagesEl.appendChild(div);
    scrollToBottom();
    return div.querySelector(".msg-content");
  }

  function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }

  /* ── Send Message ── */
  async function sendMessage() {
    const text = userInput.value.trim();
    if (!text || isGenerating) return;

    isGenerating = true;
    sendBtn.disabled = true;
    userInput.value = "";
    userInput.style.height = "auto";

    welcomeScreen.classList.add("hidden");
    messagesEl.classList.remove("hidden");

    const sentImage = currentMode === "vlm" ? currentImageB64 : null;
    appendMessage("user", text, sentImage);

    if (sentImage) removeImage();

    const assistantDiv = document.createElement("div");
    assistantDiv.className = "msg assistant";
    assistantDiv.innerHTML = `
      <div class="msg-avatar">M</div>
      <div class="msg-body">
        <div class="msg-role">MoXin</div>
        <div class="msg-content">
          <div class="typing-indicator"><span></span><span></span><span></span></div>
        </div>
      </div>
    `;
    messagesEl.appendChild(assistantDiv);
    scrollToBottom();
    const contentEl = assistantDiv.querySelector(".msg-content");

    const body = {
      mode: currentMode,
      prompt: text,
      temperature: parseFloat(tempSlider.value),
      top_p: parseFloat(topPSlider.value),
      max_new_tokens: parseInt(maxTokenSlider.value, 10),
    };

    if (currentMode === "vlm") {
      body.image = sentImage || "";
    } else {
      body.messages = conversationMessages;
      body.history_rounds = parseInt(historySlider.value, 10);
    }

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let lastToken = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop();

        for (const line of lines) {
          const trimmed = line.replace(/^data:\s*/, "").trim();
          if (!trimmed) continue;
          try {
            const payload = JSON.parse(trimmed);
            if (payload.error) {
              contentEl.innerHTML = `<span style="color:#ef4444">${escapeHtml(payload.error)}</span>`;
              break;
            }
            if (payload.token !== undefined) {
              lastToken = payload.token;
              contentEl.innerHTML = renderMarkdown(lastToken);
              scrollToBottom();
            }
            if (payload.done && payload.messages) {
              conversationMessages = payload.messages;
            }
          } catch (_) {}
        }
      }

      if (!lastToken) {
        contentEl.innerHTML = '<span style="color:var(--text-dim)">（未生成回复）</span>';
      }
    } catch (err) {
      contentEl.innerHTML = `<span style="color:#ef4444">请求失败: ${escapeHtml(err.message)}</span>`;
    }

    isGenerating = false;
    updateSendBtn();
  }

  /* ── Drag & Drop for VLM ── */
  const mainArea = $(".main-area");
  mainArea.addEventListener("dragover", (e) => {
    if (currentMode !== "vlm") return;
    e.preventDefault();
    mainArea.classList.add("drag-over");
  });
  mainArea.addEventListener("dragleave", () => {
    mainArea.classList.remove("drag-over");
  });
  mainArea.addEventListener("drop", (e) => {
    mainArea.classList.remove("drag-over");
    if (currentMode !== "vlm") return;
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      const reader = new FileReader();
      reader.onload = (ev) => {
        currentImageB64 = ev.target.result;
        imagePreviewImg.src = currentImageB64;
        imagePreviewBar.classList.remove("hidden");
        updateSendBtn();
      };
      reader.readAsDataURL(file);
    }
  });
});
