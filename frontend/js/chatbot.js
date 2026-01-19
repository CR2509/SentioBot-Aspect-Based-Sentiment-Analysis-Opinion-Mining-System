// Premium Chatbot Interface JavaScript

// Use relative API path for production deployment
const API_BASE_URL = '/api';
let messageCount = 0;

// DOM Elements
const chatContainer = document.getElementById('chatContainer');
const messageInput = document.getElementById('messageInput');
const sendButton = document.getElementById('sendButton');
const inputWrapper = document.querySelector('.input-wrapper');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    showWelcomeMessage();
    setupEventListeners();
    checkAPIHealth();
});

// Event Listeners
function setupEventListeners() {
    sendButton.addEventListener('click', handleSendMessage);
    
    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    });
    
    // Auto-resize textarea
    messageInput.addEventListener('input', () => {
        messageInput.style.height = 'auto';
        messageInput.style.height = `${Math.min(messageInput.scrollHeight, 150)}px`;
    });
}

// Check API Health
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        if (!data.engine_loaded) {
            showError('Opinion mining engine is not loaded. Please ensure models are trained.');
        }
    } catch (error) {
        console.error('API health check failed:', error);
        // Don't show error on initial load, only if user tries to send
    }
}

// Show Welcome Message
function showWelcomeMessage() {
    const welcomeHTML = `
        <div class="welcome-message fade-in">
            <h2>Welcome to SentioBot</h2>
            <p>Example: "The battery is amazing but the camera is disappointing."</p>
        </div>
    `;
    chatContainer.innerHTML = welcomeHTML;
}

// Conversation history for context
let conversationHistory = [];

// Handle Send Message
async function handleSendMessage() {
    const userMessage = messageInput.value.trim();
    
    if (!userMessage) {
        return;
    }
    
    // Add user message
    addUserMessage(userMessage);
    
    // Add to conversation history
    conversationHistory.push({
        role: "user",
        content: userMessage
    });
    
    // Clear input
    messageInput.value = '';
    messageInput.style.height = 'auto';
    
    // Disable input
    setInputDisabled(true);
    
    // Show typing indicator
    const typingId = showTypingIndicator();
    
    try {
        // Check if this looks like a product review (simple heuristic)
        const isReview = userMessage.length > 50 && (
            userMessage.toLowerCase().includes('product') ||
            userMessage.toLowerCase().includes('review') ||
            userMessage.toLowerCase().includes('battery') ||
            userMessage.toLowerCase().includes('camera') ||
            userMessage.toLowerCase().includes('quality') ||
            userMessage.toLowerCase().includes('price') ||
            userMessage.toLowerCase().includes('display') ||
            userMessage.toLowerCase().includes('performance')
        );
        
        let response;
        
        if (isReview) {
            // Try sentiment analysis for reviews
            try {
                response = await analyzeReview(userMessage);
                removeTypingIndicator(typingId);
                addAIResponse(response);
                return;
            } catch (error) {
                console.warn('Sentiment analysis failed, falling back to Groq:', error);
                // Fallback to Groq if sentiment analysis fails
            }
        }
        
        // Use Groq for general chat or as fallback
        response = await chatWithAI(userMessage, conversationHistory.slice(0, -1));
        removeTypingIndicator(typingId);
        addGroqResponse(response);
        
        // Add AI response to history
        if (response.reply) {
            conversationHistory.push({
                role: "assistant",
                content: response.reply
            });
        }
        
    } catch (error) {
        console.error('Error:', error);
        removeTypingIndicator(typingId);
        const errorMsg = error.message || 'Sorry, I encountered an error. Please try again.';
        addErrorMessage(errorMsg);
    } finally {
        // Re-enable input
        setInputDisabled(false);
        messageInput.focus();
    }
}

// Chat with AI via Groq API
async function chatWithAI(message, history = []) {
    const response = await fetch(`${API_BASE_URL}/chat/message`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            message: message,
            history: history
        })
    });
    
    if (!response.ok) {
        const error = await response.json();
        const errorMessage = error.detail?.message || error.detail || error.error || 'Failed to get AI response';
        throw new Error(errorMessage);
    }
    
    return await response.json();
}

// Analyze Review via API (sentiment analysis)
async function analyzeReview(reviewText) {
    const response = await fetch(`${API_BASE_URL}/chat/analyze`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            review_text: reviewText
        })
    });
    
    if (!response.ok) {
        const error = await response.json();
        const errorMessage = error.detail?.message || error.detail || error.error || 'Failed to analyze review';
        throw new Error(errorMessage);
    }
    
    return await response.json();
}

// Add User Message
function addUserMessage(text) {
    const messageHTML = `
        <div class="message user fade-in">
            <div class="message-content">
                <div class="message-header">
                    <span>You</span>
                </div>
                <div>${escapeHtml(text)}</div>
                <div class="message-timestamp">${getCurrentTimestamp()}</div>
            </div>
        </div>
    `;
    
    appendMessage(messageHTML);
    scrollToBottom();
}

// Add Groq AI Response
function addGroqResponse(data) {
    const reply = data.reply || data.message || 'No response received';
    
    const messageHTML = `
        <div class="message ai fade-in">
            <div class="message-content">
                <div class="message-header">
                    <span>🤖 AI Assistant</span>
                </div>
                <div class="ai-response">
                    <div style="white-space: pre-wrap; line-height: 1.6;">${formatMarkdownToHtml(reply)}</div>
                    ${data.model ? `
                        <div class="message-timestamp" style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-muted);">
                            Powered by ${data.model} via CHIRU
                        </div>
                    ` : ''}
                </div>
                <div class="message-timestamp">${getCurrentTimestamp()}</div>
            </div>
        </div>
    `;
    
    appendMessage(messageHTML);
    scrollToBottom();
}

// Add AI Response (for sentiment analysis)
function addAIResponse(data) {
    const sentimentClass = getSentimentClass(data.overall_sentiment);
    const sentimentLabel = formatSentiment(data.overall_sentiment);
    
    // Calculate sentiment percentages from aspects
    const totalAspects = data.aspects ? data.aspects.length : 0;
    let positiveCount = 0;
    let negativeCount = 0;
    let neutralCount = 0;
    
    if (data.aspects && totalAspects > 0) {
        data.aspects.forEach(aspect => {
            const sentiment = aspect.sentiment.toLowerCase();
            if (sentiment === 'positive') {
                positiveCount++;
            } else if (sentiment === 'negative') {
                negativeCount++;
            } else {
                neutralCount++;
            }
        });
    }
    
    const positivePercent = totalAspects > 0 ? Math.round((positiveCount / totalAspects) * 100) : 0;
    const negativePercent = totalAspects > 0 ? Math.round((negativeCount / totalAspects) * 100) : 0;
    const mixedPercent = totalAspects > 0 ? Math.round((neutralCount / totalAspects) * 100) : 0;
    const hasMixed = positiveCount > 0 && negativeCount > 0;
    
    const displaySentiment = hasMixed && totalAspects > 1 
        ? 'Mixed' 
        : sentimentLabel;
    
    const sentimentClassFinal = hasMixed ? 'badge-mixed' : sentimentClass;
    
    let aspectsHTML = '';
    if (data.aspects && data.aspects.length > 0) {
        aspectsHTML = `
            <div class="aspects-list">
                <h3>📊 Aspect-wise Analysis</h3>
                ${data.aspects.map(aspect => `
                    <div class="aspect-item">
                        <span class="aspect-name">${escapeHtml(aspect.aspect)}</span>
                        <div class="aspect-sentiment">
                            <span class="badge ${getSentimentClass(aspect.sentiment)}">
                                ${formatSentiment(aspect.sentiment)}
                            </span>
                            <span class="aspect-score">${(Math.abs(aspect.score) * 100).toFixed(0)}%</span>
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    }
    
    const messageHTML = `
        <div class="message ai fade-in">
            <div class="message-content">
                <div class="message-header">
                    <span>🤖 AI Assistant</span>
                </div>
                <div class="ai-response">
                    <div>
                        <span class="sentiment-badge ${sentimentClassFinal}">
                            Overall Sentiment: ${displaySentiment}
                        </span>
                        ${totalAspects > 0 ? `
                        <div class="sentiment-percentages" style="margin-top: 0.75rem; display: flex; gap: 1rem; flex-wrap: wrap;">
                            <span style="color: #10b981; font-size: 0.875rem;"><strong>Positive: ${positivePercent}%</strong></span>
                            <span style="color: #ef4444; font-size: 0.875rem;"><strong>Negative: ${negativePercent}%</strong></span>
                            ${hasMixed ? `<span style="color: #f59e0b; font-size: 0.875rem;"><strong>Mixed: ${mixedPercent}%</strong></span>` : ''}
                        </div>
                        ` : ''}
                        <div class="confidence-score" style="margin-top: 0.75rem;">
                            <span>Confidence:</span>
                            <div class="confidence-bar">
                                <div class="confidence-fill" style="width: ${data.confidence}%"></div>
                            </div>
                            <span>${data.confidence}%</span>
                        </div>
                    </div>
                    ${aspectsHTML}
                    <div class="explanation">
                        <div class="explanation-title">
                            <span>💡 Explanation</span>
                        </div>
                        <div>${escapeHtml(data.explanation)}</div>
                    </div>
                    ${data.opinion_words && data.opinion_words.length > 0 ? `
                        <div style="margin-top: 0.5rem; font-size: 0.875rem; color: var(--text-muted);">
                            <strong>Key Opinion Words:</strong> ${data.opinion_words.join(', ')}
                        </div>
                    ` : ''}
                </div>
                <div class="message-timestamp">${getCurrentTimestamp()}</div>
            </div>
        </div>
    `;
    
    appendMessage(messageHTML);
    scrollToBottom();
    
    // Animate confidence bar
    setTimeout(() => {
        const confidenceBars = document.querySelectorAll('.confidence-fill');
        confidenceBars.forEach(bar => {
            const width = bar.style.width;
            bar.style.width = '0%';
            setTimeout(() => {
                bar.style.width = width;
            }, 100);
        });
    }, 100);
}

// Add Error Message
function addErrorMessage(errorText) {
    const messageHTML = `
        <div class="message ai fade-in">
            <div class="message-content">
                <div class="error-message">
                    ⚠️ ${escapeHtml(errorText)}
                </div>
            </div>
        </div>
    `;
    
    appendMessage(messageHTML);
    scrollToBottom();
}

// Show Typing Indicator
function showTypingIndicator() {
    const typingId = `typing-${Date.now()}`;
    const typingHTML = `
        <div class="message ai" id="${typingId}">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;
    
    appendMessage(typingHTML);
    scrollToBottom();
    return typingId;
}

// Remove Typing Indicator
function removeTypingIndicator(typingId) {
    const typingElement = document.getElementById(typingId);
    if (typingElement) {
        typingElement.remove();
    }
}

// Append Message
function appendMessage(html) {
    // Remove welcome message if present
    const welcomeMessage = chatContainer.querySelector('.welcome-message');
    if (welcomeMessage) {
        welcomeMessage.remove();
    }
    
    chatContainer.insertAdjacentHTML('beforeend', html);
}

// Scroll to Bottom
function scrollToBottom() {
    setTimeout(() => {
        chatContainer.scrollTo({
            top: chatContainer.scrollHeight,
            behavior: 'smooth'
        });
    }, 100);
}

// Get Current Timestamp
function getCurrentTimestamp() {
    const now = new Date();
    return now.toLocaleTimeString('en-US', {
        hour: '2-digit',
        minute: '2-digit'
    });
}

// Get Sentiment Class
function getSentimentClass(sentiment) {
    const s = sentiment.toLowerCase();
    if (s.includes('positive')) return 'badge-positive';
    if (s.includes('negative')) return 'badge-negative';
    if (s.includes('neutral')) return 'badge-neutral';
    return 'badge-neutral';
}

// Format Sentiment
function formatSentiment(sentiment) {
    const s = sentiment.toLowerCase();
    if (s.includes('positive')) return 'Positive';
    if (s.includes('negative')) return 'Negative';
    if (s.includes('neutral')) return 'Neutral';
    return sentiment;
}

// Set Input Disabled
function setInputDisabled(disabled) {
    messageInput.disabled = disabled;
    sendButton.disabled = disabled;
    
    if (disabled) {
        inputWrapper.classList.add('loading');
    } else {
        inputWrapper.classList.remove('loading');
    }
}

// Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Convert markdown bold (**text**) to HTML bold (<strong>text</strong>)
function formatMarkdownToHtml(text) {
    // First escape HTML to prevent XSS
    let formatted = escapeHtml(text);
    
    // Convert **text** to <strong>text</strong>
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    // Also handle single * for emphasis if needed (optional)
    // formatted = formatted.replace(/\*([^*]+?)\*/g, '<em>$1</em>');
    
    return formatted;
}
