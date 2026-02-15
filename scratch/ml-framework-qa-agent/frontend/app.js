// ML Framework Q&A Agent - Frontend JavaScript

const API_BASE_URL = window.location.origin;
let currentFramework = '';

// DOM Elements
const chatContainer = document.getElementById('chat-container');
const questionInput = document.getElementById('question-input');
const sendBtn = document.getElementById('send-btn');
const docCount = document.getElementById('doc-count');
const modelName = document.getElementById('model-name');
const frameworkPills = document.querySelectorAll('.pill');
const exampleBtns = document.querySelectorAll('.example-btn');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadStats();
    setupEventListeners();
    autoResizeTextarea();
});

// Setup Event Listeners
function setupEventListeners() {
    sendBtn.addEventListener('click', sendMessage);

    questionInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    questionInput.addEventListener('input', autoResizeTextarea);

    frameworkPills.forEach(pill => {
        pill.addEventListener('click', () => selectFramework(pill));
    });

    exampleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            questionInput.value = btn.dataset.question;
            autoResizeTextarea();
            sendMessage();
        });
    });
}

// Auto-resize textarea
function autoResizeTextarea() {
    questionInput.style.height = 'auto';
    questionInput.style.height = questionInput.scrollHeight + 'px';
}

// Select framework
function selectFramework(pill) {
    frameworkPills.forEach(p => p.classList.remove('active'));
    pill.classList.add('active');
    currentFramework = pill.dataset.framework;
}

// Load stats from API
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/stats`);
        const data = await response.json();

        docCount.textContent = data.total_documents || 0;

        if (data.model) {
            modelName.textContent = data.model.split(':')[0] || 'Qwen2.5-Coder';
        }
    } catch (error) {
        console.error('Error loading stats:', error);
        docCount.textContent = 'N/A';
    }
}

// Send message
async function sendMessage() {
    const question = questionInput.value.trim();

    if (!question) return;

    // Clear input and hide welcome
    questionInput.value = '';
    autoResizeTextarea();
    hideWelcomeMessage();

    // Add user message
    addUserMessage(question);

    // Show loading
    const loadingId = showLoading();

    // Disable input
    setInputState(false);

    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 300000); // 5 minute timeout

        // Call API
        const response = await fetch(`${API_BASE_URL}/api/ask`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                question: question,
                framework: currentFramework || null
            }),
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        if (!response.ok) {
            throw new Error(`API error: ${response.status}`);
        }

        const data = await response.json();

        // Remove loading
        removeLoading(loadingId);

        // Add assistant message
        addAssistantMessage(data.answer, data.sources);

    } catch (error) {
        console.error('Error sending message:', error);
        removeLoading(loadingId);

        let errorMessage = 'Sorry, I encountered an error processing your question. Please make sure the backend server is running and Ollama is available.';

        if (error.name === 'AbortError') {
            errorMessage = 'The request timed out. The local model might be taking too long to generate a response. Please try again or ask a simpler question.';
        }

        addAssistantMessage(errorMessage, []);
    } finally {
        setInputState(true);
        questionInput.focus();
    }
}

// Hide welcome message
function hideWelcomeMessage() {
    const welcome = chatContainer.querySelector('.welcome-message');
    if (welcome) {
        welcome.style.transition = 'opacity 300ms ease';
        welcome.style.opacity = '0';
        setTimeout(() => welcome.remove(), 300);
    }
}

// Add user message
function addUserMessage(text) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message message-user';
    messageDiv.innerHTML = `
        <div class="message-bubble">
            <div class="message-content">${escapeHtml(text)}</div>
        </div>
    `;
    chatContainer.appendChild(messageDiv);
    scrollToBottom();
}

// Add assistant message
function addAssistantMessage(text, sources = []) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message message-assistant';

    const formattedText = formatMarkdown(text);
    const sourcesHtml = sources.length > 0 ? formatSources(sources) : '';

    messageDiv.innerHTML = `
        <div class="message-bubble">
            <div class="message-content">${formattedText}</div>
            ${sourcesHtml}
        </div>
    `;
    chatContainer.appendChild(messageDiv);
    scrollToBottom();
}

// Show loading indicator
function showLoading() {
    const loadingId = 'loading-' + Date.now();
    const loadingDiv = document.createElement('div');
    loadingDiv.id = loadingId;
    loadingDiv.className = 'message message-assistant';
    loadingDiv.innerHTML = `
        <div class="message-bubble">
            <div class="loading-indicator">
                <div class="loading-dot"></div>
                <div class="loading-dot"></div>
                <div class="loading-dot"></div>
            </div>
        </div>
    `;
    chatContainer.appendChild(loadingDiv);
    scrollToBottom();
    return loadingId;
}

// Remove loading indicator
function removeLoading(loadingId) {
    const loadingDiv = document.getElementById(loadingId);
    if (loadingDiv) {
        loadingDiv.remove();
    }
}

// Set input state
function setInputState(enabled) {
    questionInput.disabled = !enabled;
    sendBtn.disabled = !enabled;
}

// Scroll to bottom
function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// Format markdown (basic implementation)
function formatMarkdown(text) {
    // Escape HTML first
    let formatted = escapeHtml(text);

    // Code blocks
    formatted = formatted.replace(/```(\w+)?\n([\s\S]*?)```/g, (match, lang, code) => {
        return `<pre><code>${code.trim()}</code></pre>`;
    });

    // Inline code
    formatted = formatted.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Bold
    formatted = formatted.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    // Italic
    formatted = formatted.replace(/\*(.+?)\*/g, '<em>$1</em>');

    // Line breaks
    formatted = formatted.replace(/\n/g, '<br>');

    return formatted;
}

// Format sources
function formatSources(sources) {
    if (!sources || sources.length === 0) return '';

    const sourceItems = sources.map(source => {
        const badge = `<span class="source-badge badge-${source.framework}">${source.framework}</span>`;
        const link = `<a href="${source.url}" target="_blank" rel="noopener noreferrer">${source.title}</a>`;
        return `<div class="source-item">${badge}${link}</div>`;
    }).join('');

    return `
        <div class="sources">
            <div class="sources-title">Sources</div>
            ${sourceItems}
        </div>
    `;
}

// Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
