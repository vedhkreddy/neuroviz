/* ============================================
   NeuroViz — AI Chat (WebLLM, fully client-side)
   ============================================ */

(function () {
    let engine = null;
    let loading = false;
    let ready = false;
    let chatOpen = false;
    let messages = [];

    const MODEL_ID = 'SmolLM2-1.7B-Instruct-q4f16_1-MLC';

    // ---- Build the UI ----
    function buildUI() {
        // Floating button
        const btn = document.createElement('button');
        btn.id = 'ai-chat-btn';
        btn.className = 'ai-chat-btn';
        btn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/></svg>`;
        btn.title = 'Ask AI about this visualization';
        btn.addEventListener('click', toggleChat);
        document.body.appendChild(btn);

        // Chat panel
        const panel = document.createElement('div');
        panel.id = 'ai-chat-panel';
        panel.className = 'ai-chat-panel';
        panel.innerHTML = `
            <div class="ai-chat-header">
                <div class="ai-chat-header-left">
                    <span class="ai-chat-title">Ask AI</span>
                    <span class="ai-chat-status" id="ai-chat-status">Click to load model</span>
                </div>
                <button class="ai-chat-close" id="ai-chat-close">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg>
                </button>
            </div>
            <div class="ai-chat-messages" id="ai-chat-messages">
                <div class="ai-chat-welcome">
                    <p>Ask questions about the current visualization. The AI runs entirely in your browser — no data leaves your machine.</p>
                    <p class="ai-chat-req">Requires WebGPU (Chrome 113+). First load downloads ~1 GB.</p>
                </div>
            </div>
            <div class="ai-chat-progress" id="ai-chat-progress" style="display:none;">
                <div class="ai-chat-progress-bar"><div class="ai-chat-progress-fill" id="ai-chat-progress-fill"></div></div>
                <span class="ai-chat-progress-text" id="ai-chat-progress-text">Loading model...</span>
            </div>
            <div class="ai-chat-input-area">
                <textarea id="ai-chat-input" class="ai-chat-input" placeholder="Ask about this algorithm..." rows="1"></textarea>
                <button id="ai-chat-send" class="ai-chat-send" disabled>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m22 2-7 20-4-9-9-4 20-7z"/><path d="m22 2-11 11"/></svg>
                </button>
            </div>
        `;
        document.body.appendChild(panel);

        // Event listeners
        document.getElementById('ai-chat-close').addEventListener('click', toggleChat);
        document.getElementById('ai-chat-send').addEventListener('click', sendMessage);
        const input = document.getElementById('ai-chat-input');
        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });
        input.addEventListener('input', () => {
            input.style.height = 'auto';
            input.style.height = Math.min(input.scrollHeight, 100) + 'px';
            document.getElementById('ai-chat-send').disabled = !input.value.trim();
        });
    }

    function toggleChat() {
        chatOpen = !chatOpen;
        const panel = document.getElementById('ai-chat-panel');
        const btn = document.getElementById('ai-chat-btn');
        panel.classList.toggle('open', chatOpen);
        btn.classList.toggle('active', chatOpen);

        if (chatOpen && !ready && !loading) {
            initModel();
        }
        if (chatOpen) {
            setTimeout(() => document.getElementById('ai-chat-input').focus(), 200);
        }
    }

    // ---- Model initialization ----
    async function initModel() {
        // Check WebGPU support
        if (!navigator.gpu) {
            setStatus('WebGPU not supported in this browser', true);
            return;
        }

        loading = true;
        setStatus('Loading model...');
        showProgress(true);

        try {
            const { CreateMLCEngine } = await import('https://esm.run/@mlc-ai/web-llm');

            engine = await CreateMLCEngine(MODEL_ID, {
                initProgressCallback: (info) => {
                    const pct = Math.round((info.progress || 0) * 100);
                    setProgressBar(pct);
                    if (info.text) {
                        setProgressText(info.text.length > 60 ? info.text.slice(0, 57) + '...' : info.text);
                    }
                }
            });

            ready = true;
            loading = false;
            showProgress(false);
            setStatus('Ready');
            document.getElementById('ai-chat-send').disabled = !document.getElementById('ai-chat-input').value.trim();
        } catch (err) {
            loading = false;
            showProgress(false);
            console.error('WebLLM init failed:', err);
            if (err.message && err.message.includes('WebGPU')) {
                setStatus('WebGPU not available', true);
            } else {
                setStatus('Failed to load model', true);
            }
        }
    }

    // ---- Send message ----
    async function sendMessage() {
        const input = document.getElementById('ai-chat-input');
        const text = input.value.trim();
        if (!text || !ready) return;

        input.value = '';
        input.style.height = 'auto';
        document.getElementById('ai-chat-send').disabled = true;

        // Add user message
        addMessage('user', text);

        // Build context from current visualization
        const context = getVizContext();

        // Build messages for the model
        const systemPrompt = `You are a concise AI tutor embedded in NeuroViz, an interactive ML/AI algorithm visualizer. The user is currently viewing: ${context.name} (${context.category}).

${context.description}

Answer questions about this algorithm clearly and concisely. Use simple language. Reference what they can see in the visualization when relevant. Keep answers under 150 words unless the question demands more. You can use basic markdown.`;

        const chatMessages = [
            { role: 'system', content: systemPrompt },
            ...messages.slice(-6).map(m => ({ role: m.role, content: m.content }))
        ];

        // Stream the response
        const responseDiv = addMessage('assistant', '');
        const contentEl = responseDiv.querySelector('.ai-msg-content');
        setStatus('Thinking...');

        try {
            let fullResponse = '';
            const completion = await engine.chat.completions.create({
                messages: chatMessages,
                stream: true,
                max_tokens: 400,
                temperature: 0.7,
            });

            for await (const chunk of completion) {
                const delta = chunk.choices[0]?.delta?.content || '';
                fullResponse += delta;
                contentEl.textContent = fullResponse;
                scrollToBottom();
            }

            messages.push({ role: 'assistant', content: fullResponse });
            setStatus('Ready');
        } catch (err) {
            contentEl.textContent = 'Sorry, something went wrong. Try again.';
            setStatus('Ready');
            console.error('Chat error:', err);
        }

        document.getElementById('ai-chat-send').disabled = false;
        input.focus();
    }

    function addMessage(role, content) {
        if (role === 'user') {
            messages.push({ role, content });
            if (messages.length > 30) messages.splice(0, messages.length - 20);
        }

        // Remove welcome message
        const welcome = document.querySelector('.ai-chat-welcome');
        if (welcome) welcome.remove();

        const container = document.getElementById('ai-chat-messages');
        const msg = document.createElement('div');
        msg.className = `ai-msg ai-msg-${role}`;
        msg.innerHTML = `<div class="ai-msg-content">${content}</div>`;
        container.appendChild(msg);
        scrollToBottom();
        return msg;
    }

    function scrollToBottom() {
        const container = document.getElementById('ai-chat-messages');
        container.scrollTop = container.scrollHeight;
    }

    // ---- Get context from current visualization ----
    function getVizContext() {
        const title = document.getElementById('viz-title')?.textContent || 'Home';
        const category = document.getElementById('viz-category')?.textContent || '';
        const infoPanel = document.getElementById('panel-info');
        let description = '';
        if (infoPanel) {
            description = infoPanel.innerText?.slice(0, 500) || '';
        }
        return { name: title, category, description };
    }

    // ---- UI helpers ----
    function setStatus(text, isError = false) {
        const el = document.getElementById('ai-chat-status');
        if (el) {
            el.textContent = text;
            el.style.color = isError ? '#ff5252' : '';
        }
    }

    function showProgress(show) {
        const el = document.getElementById('ai-chat-progress');
        if (el) el.style.display = show ? 'block' : 'none';
    }

    function setProgressBar(pct) {
        const el = document.getElementById('ai-chat-progress-fill');
        if (el) el.style.width = pct + '%';
    }

    function setProgressText(text) {
        const el = document.getElementById('ai-chat-progress-text');
        if (el) el.textContent = text;
    }

    // ---- Init ----
    function init() {
        buildUI();
    }

    // Hook into NeuroViz init
    const originalInit = NeuroViz.init;
    NeuroViz.init = function () {
        originalInit.call(NeuroViz);
        init();
    };
})();
