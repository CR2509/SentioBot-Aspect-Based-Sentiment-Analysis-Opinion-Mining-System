// Dashboard JavaScript

// Use relative API path for production deployment
const API_BASE_URL = '/api';

// Sample data (fallback if API unavailable)
const sampleData = {
    totalReviews: 1247,
    avgConfidence: 87,
    positivePercent: 68,
    aspectsCount: 12,
    sentimentDistribution: {
        positive: 68,
        negative: 18,
        neutral: 14
    },
    aspectSentiment: {
        'battery': { positive: 75, negative: 15, neutral: 10 },
        'camera': { positive: 82, negative: 10, neutral: 8 },
        'display': { positive: 70, negative: 20, neutral: 10 },
        'price': { positive: 45, negative: 40, neutral: 15 },
        'performance': { positive: 88, negative: 8, neutral: 4 }
    },
    confidenceDistribution: {
        '80-85%': 15,
        '85-90%': 45,
        '90-95%': 30,
        '95-100%': 10
    },
    topWords: [
        { word: 'amazing', count: 45 },
        { word: 'excellent', count: 38 },
        { word: 'good', count: 32 },
        { word: 'poor', count: 28 },
        { word: 'great', count: 25 },
        { word: 'disappointing', count: 22 },
        { word: 'fantastic', count: 20 },
        { word: 'terrible', count: 18 },
        { word: 'outstanding', count: 15 },
        { word: 'mediocre', count: 12 }
    ],
    recentAnalyses: [
        {
            text: "Battery life is extremely good. The camera takes amazing photos but the display quality is poor.",
            sentiment: "Mixed",
            confidence: 92,
            aspects: 3,
            timestamp: "2 minutes ago"
        },
        {
            text: "Great performance and design, but the price is too high for what you get.",
            sentiment: "Positive",
            confidence: 88,
            aspects: 3,
            timestamp: "15 minutes ago"
        },
        {
            text: "Excellent build quality and user-friendly interface. Highly recommended!",
            sentiment: "Positive",
            confidence: 95,
            aspects: 2,
            timestamp: "1 hour ago"
        }
    ]
};

// Global chart instances
let sentimentChartInstance = null;
let aspectChartInstance = null;
let confidenceChartInstance = null;

// Initialize dashboard
document.addEventListener('DOMContentLoaded', async () => {
    await refreshDashboard();
    
    // Auto-refresh every 5 seconds
    setInterval(refreshDashboard, 5000);
});

// Refresh dashboard data
async function refreshDashboard() {
    try {
        const stats = await fetchDashboardStats();
        if (stats) {
            updateStatsFromAPI(stats);
            initChartsFromAPI(stats);
            return;
        }
    } catch (error) {
        console.warn('API unavailable:', error);
    }
    
    // Fallback to sample data only if no API data and no real data exists
    if (!sentimentChartInstance) {
        updateStats();
        initSentimentChart();
        initAspectChart();
        initConfidenceChart();
        initWordCloud();
        loadRecentAnalyses();
    }
}

// Fetch dashboard stats from API
async function fetchDashboardStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/dashboard/stats`);
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        return await response.json();
    } catch (error) {
        console.error('Failed to fetch dashboard stats:', error);
        return null;
    }
}

// Update stats from API data
function updateStatsFromAPI(stats) {
    if (!stats) return;
    
    animateValue('totalAnalyses', 0, stats.total_analyses || 0, 1000);
    animateValue('avgConfidence', 0, stats.avg_confidence || 0, 1000);
    
    // Calculate positive percentage
    const total = Object.values(stats.sentiment_distribution || {}).reduce((a, b) => a + b, 0);
    const positivePercent = total > 0 ? Math.round((stats.sentiment_distribution.positive / total) * 100) : 0;
    animateValue('positivePercent', 0, positivePercent, 1000);
    
    animateValue('aspectsCount', 0, stats.top_aspects ? stats.top_aspects.length : 0, 1000);
}

// Initialize charts from API data
function initChartsFromAPI(stats) {
    // Update sentiment chart
    initSentimentChartFromData(stats.sentiment_distribution);
    
    // Update aspect chart
    initAspectChartFromData(stats.top_aspects);
    
    // Update word cloud
    initWordCloudFromData(stats.top_opinion_words);
    
    // Load recent analyses
    loadRecentAnalysesFromData(stats.recent_analyses);
}

// Update Stats
function updateStats() {
    animateValue('totalAnalyses', 0, sampleData.totalReviews, 1000);
    animateValue('avgConfidence', 0, sampleData.avgConfidence, 1000);
    animateValue('positivePercent', 0, sampleData.positivePercent, 1000);
    animateValue('aspectsCount', 0, sampleData.aspectsCount, 1000);
}

// Animate value
function animateValue(id, start, end, duration) {
    const element = document.getElementById(id);
    if (!element) return;
    
    const range = end - start;
    const increment = range / (duration / 16);
    let current = start;
    
    const timer = setInterval(() => {
        current += increment;
        if ((increment > 0 && current >= end) || (increment < 0 && current <= end)) {
            current = end;
            clearInterval(timer);
        }
        const suffix = (id === 'avgConfidence' || id === 'positivePercent') ? '%' : '';
        element.textContent = Math.floor(current) + suffix;
    }, 16);
}

// Sentiment Distribution Chart
function initSentimentChart() {
    const ctx = document.getElementById('sentimentChart').getContext('2d');
    
    // Destroy existing chart if it exists
    if (sentimentChartInstance) {
        sentimentChartInstance.destroy();
    }
    
    sentimentChartInstance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Positive', 'Negative', 'Neutral'],
            datasets: [{
                data: [
                    sampleData.sentimentDistribution.positive,
                    sampleData.sentimentDistribution.negative,
                    sampleData.sentimentDistribution.neutral
                ],
                backgroundColor: [
                    'rgba(34, 197, 94, 0.8)',
                    'rgba(239, 68, 68, 0.8)',
                    'rgba(148, 163, 184, 0.8)'
                ],
                borderColor: [
                    '#22c55e',
                    '#ef4444',
                    '#94a3b8'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#cbd5e1',
                        padding: 15,
                        font: {
                            size: 14
                        }
                    }
                }
            }
        }
    });
}

// Aspect-wise Sentiment Chart
function initAspectChart() {
    const ctx = document.getElementById('aspectChart').getContext('2d');
    
    // Destroy existing chart if it exists
    if (aspectChartInstance) {
        aspectChartInstance.destroy();
    }
    
    const aspects = Object.keys(sampleData.aspectSentiment);
    const positiveData = aspects.map(a => sampleData.aspectSentiment[a].positive);
    const negativeData = aspects.map(a => sampleData.aspectSentiment[a].negative);
    const neutralData = aspects.map(a => sampleData.aspectSentiment[a].neutral);
    
    aspectChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: aspects.map(a => a.charAt(0).toUpperCase() + a.slice(1)),
            datasets: [
                {
                    label: 'Positive',
                    data: positiveData,
                    backgroundColor: 'rgba(34, 197, 94, 0.8)',
                    borderColor: '#22c55e',
                    borderWidth: 1
                },
                {
                    label: 'Negative',
                    data: negativeData,
                    backgroundColor: 'rgba(239, 68, 68, 0.8)',
                    borderColor: '#ef4444',
                    borderWidth: 1
                },
                {
                    label: 'Neutral',
                    data: neutralData,
                    backgroundColor: 'rgba(148, 163, 184, 0.8)',
                    borderColor: '#94a3b8',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                },
                x: {
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        color: '#cbd5e1',
                        padding: 15,
                        font: {
                            size: 14
                        }
                    }
                }
            }
        }
    });
}

// Confidence Distribution Chart
function initConfidenceChart() {
    const ctx = document.getElementById('confidenceChart').getContext('2d');
    
    // Destroy existing chart if it exists
    if (confidenceChartInstance) {
        confidenceChartInstance.destroy();
    }
    
    confidenceChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: Object.keys(sampleData.confidenceDistribution),
            datasets: [{
                label: 'Reviews',
                data: Object.values(sampleData.confidenceDistribution),
                backgroundColor: 'rgba(59, 130, 246, 0.8)',
                borderColor: '#3b82f6',
                borderWidth: 2,
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                },
                x: {
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

// Word Cloud
function initWordCloud() {
    initWordCloudFromData(sampleData.topWords);
}

function initWordCloudFromData(words) {
    const wordCloud = document.getElementById('wordCloud');
    if (!wordCloud) return;
    
    wordCloud.innerHTML = ''; // Clear existing
    
    const maxCount = Math.max(...words.map(w => w.count || w.count));
    
    words.forEach(wordData => {
        const count = wordData.count || wordData.count;
        const word = wordData.word || wordData.word;
        const size = Math.floor((count / maxCount) * 4) + 1;
        const wordItem = document.createElement('span');
        wordItem.className = `word-item size-${size}`;
        wordItem.textContent = word;
        wordItem.title = `Used ${count} times`;
        wordCloud.appendChild(wordItem);
    });
}

// Initialize charts from data
function initSentimentChartFromData(distribution) {
    const ctx = document.getElementById('sentimentChart');
    if (!ctx) return;
    
    // Destroy existing chart if it exists
    if (sentimentChartInstance) {
        sentimentChartInstance.destroy();
    }
    
    sentimentChartInstance = new Chart(ctx.getContext('2d'), {
        type: 'doughnut',
        data: {
            labels: ['Positive', 'Negative', 'Neutral'],
            datasets: [{
                data: [
                    distribution.positive || 0,
                    distribution.negative || 0,
                    distribution.neutral || 0
                ],
                backgroundColor: [
                    'rgba(34, 197, 94, 0.8)',
                    'rgba(239, 68, 68, 0.8)',
                    'rgba(148, 163, 184, 0.8)'
                ],
                borderColor: ['#22c55e', '#ef4444', '#94a3b8'],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#cbd5e1', padding: 15, font: { size: 14 } }
                }
            }
        }
    });
}

function initAspectChartFromData(aspects) {
    const ctx = document.getElementById('aspectChart').getContext('2d');
    
    // Destroy existing chart if it exists
    if (aspectChartInstance) {
        aspectChartInstance.destroy();
    }
    
    if (!aspects || aspects.length === 0) {
        // Show empty state
        aspectChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: [],
                datasets: []
            },
            options: {
                responsive: true,
                maintainAspectRatio: true
            }
        });
        return;
    }
    
    const aspectNames = aspects.map(a => a.aspect.charAt(0).toUpperCase() + a.aspect.slice(1));
    const counts = aspects.map(a => a.count);
    
    aspectChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: aspectNames,
            datasets: [{
                label: 'Count',
                data: counts,
                backgroundColor: 'rgba(59, 130, 246, 0.8)',
                borderColor: '#3b82f6',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                },
                x: {
                    ticks: {
                        color: '#cbd5e1'
                    },
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    }
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: '#cbd5e1'
                    }
                }
            }
        }
    });
}
    // Implementation similar to initAspectChart but using API data
    // For now, use existing chart initialization
    initAspectChart();
}

function loadRecentAnalysesFromData(analyses) {
    const recentList = document.getElementById('recentList');
    if (!recentList) return;
    
    recentList.innerHTML = ''; // Clear existing
    
    analyses.forEach(analysis => {
        const item = document.createElement('div');
        item.className = 'recent-item fade-in';
        
        const sentimentClass = analysis.sentiment === 'Positive' ? 'badge-positive' : 
                              analysis.sentiment === 'Negative' ? 'badge-negative' : 'badge-mixed';
        
        item.innerHTML = `
            <div class="recent-item-header">
                <span class="badge ${sentimentClass}">${analysis.sentiment}</span>
                <span class="text-muted" style="font-size: 0.875rem;">${analysis.timestamp || 'Recently'}</span>
            </div>
            <div class="recent-item-text">${escapeHtml(analysis.text)}</div>
            <div class="recent-item-aspects">
                <span class="badge badge-neutral">${analysis.aspects_count || 0} aspects</span>
                <span class="badge badge-neutral">${analysis.confidence || 0}% confidence</span>
            </div>
        `;
        
        recentList.appendChild(item);
    });
}

// Load Recent Analyses
function loadRecentAnalyses() {
    const recentList = document.getElementById('recentList');
    
    sampleData.recentAnalyses.forEach(analysis => {
        const item = document.createElement('div');
        item.className = 'recent-item fade-in';
        
        const sentimentClass = analysis.sentiment === 'Positive' ? 'badge-positive' : 
                              analysis.sentiment === 'Negative' ? 'badge-negative' : 'badge-mixed';
        
        item.innerHTML = `
            <div class="recent-item-header">
                <span class="badge ${sentimentClass}">${analysis.sentiment}</span>
                <span class="text-muted" style="font-size: 0.875rem;">${analysis.timestamp}</span>
            </div>
            <div class="recent-item-text">${escapeHtml(analysis.text)}</div>
            <div class="recent-item-aspects">
                <span class="badge badge-neutral">${analysis.aspects} aspects</span>
                <span class="badge badge-neutral">${analysis.confidence}% confidence</span>
            </div>
        `;
        
        recentList.appendChild(item);
    });
}

// Escape HTML
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
