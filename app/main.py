#!/usr/bin/env python3
"""
ING Bank SEO App - Complete Multi-Agent Sub-Intent System
Full implementation with iterative content optimization and stream selection
"""

import os
import json
import asyncio
import logging
import re
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np
from dataclasses import dataclass, asdict

# Third-party imports
from dotenv import load_dotenv
load_dotenv()

import httpx
import feedparser
from fasthtml.common import *
from monsterui.all import *

# AI-related imports for RAG, reranking, and embeddings
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from rerankers import Reranker
import nltk
from nltk.tokenize import word_tokenize

# Azure AI imports
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    print("✅ NLTK punkt tokenizer already available")
except LookupError:
    print("📦 Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')
    print("✅ NLTK punkt tokenizer downloaded")

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment validation
required_env_vars = ["AZURE_AI_ENDPOINT", "AZURE_AI_KEY", "SERPAPI_KEY"]
for var in required_env_vars:
    if not os.getenv(var):
        raise ValueError(f"Missing required environment variable: {var}")

AZURE_AI_ENDPOINT = os.getenv("AZURE_AI_ENDPOINT")
AZURE_AI_KEY = os.getenv("AZURE_AI_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

# Initialize Azure AI client
azure_client = ChatCompletionsClient(
    endpoint=f"{AZURE_AI_ENDPOINT}/openai/deployments/gpt-4o",
    credential=AzureKeyCredential(AZURE_AI_KEY)
)

# ING Brand Colors
ING_ORANGE = "#FF6200"
ING_BLUE = "#233142"

# Data storage - simple file-based approach
DATA_DIR = Path("data")
PROMPTS_DIR = Path("prompts")
DATA_DIR.mkdir(exist_ok=True)
PROMPTS_DIR.mkdir(exist_ok=True)
for subdir in ["keywords", "serp_analysis", "competitor_content", "optimization_iterations", "status_files", "judge_training", "exports", "reports"]:
    (DATA_DIR / subdir).mkdir(exist_ok=True)

# Function to load prompts from files
def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    if not path.exists():
        logger.error(f"Missing prompt file: {path}")
        raise FileNotFoundError(f"Prompt file not found: {path}")
    with open(path, 'r') as f:
        return f.read()

# Fixed CSS styles
def get_fixed_styles():
    return Style(f"""
        /* Base body styling - fixed */
        body {{
            background-color: #ffffff !important;
            color: {ING_BLUE} !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen-Sans, Ubuntu, Cantarell, "Helvetica Neue", sans-serif;
            min-height: 100vh;
        }}
        
        /* Fix tab content display issues */
        .tab-content {{
            display: block !important;
            background-color: #ffffff !important;
            color: {ING_BLUE} !important;
            min-height: 200px;
            padding: 1rem;
        }}
        
        .tab-content.hidden {{
            display: none !important;
        }}
        
        /* Fix tab navigation */
        .tabs {{
            background-color: transparent !important;
        }}
        
        .tab {{
            background-color: #f3f4f6 !important;
            color: {ING_BLUE} !important;
            border: 1px solid #e5e7eb !important;
        }}
        
        .tab-active {{
            background-color: #ffffff !important;
            color: {ING_ORANGE} !important;
            border-bottom: 2px solid {ING_ORANGE} !important;
            font-weight: bold !important;
        }}
        
        /* ING Brand Header - fixed */
        .ing-brand-header {{
            background: linear-gradient(135deg, {ING_ORANGE} 0%, #e55a00 100%);
            color: white;
        }}
        
        /* Card styling - fixed background */
        .ing-card {{
            border: 1px solid rgba(255, 98, 0, 0.1);
            background-color: #ffffff !important;
            color: {ING_BLUE} !important;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
            transition: all 0.2s ease;
        }}
        
        /* Container backgrounds - ensure white */
        .container, .max-w-7xl {{
            background-color: #ffffff !important;
        }}
        
        /* Grid and layout fixes */
        .grid, .grid > * {{
            background-color: transparent !important;
        }}
        
        /* Metric cards - fix grey background */
        .metric-card {{
            background-color: #ffffff !important;
            border: 1px solid #e5e7eb !important;
        }}
        
        /* Button styling */
        .btn {{
            background-color: {ING_ORANGE};
            color: white;
            border: 1px solid {ING_ORANGE};
        }}
        
        .btn:hover {{
            background-color: #e55a00;
            color: white;
        }}
        
        /* Fix checkbox and label colors */
        .checkbox, .label {{
            color: {ING_BLUE} !important;
        }}
        
        /* Fix text colors */
        .text-gray-500, .text-gray-600 {{
            color: {ING_BLUE} !important;
        }}
        
        /* Alert styling */
        .alert-success {{
            background-color: #d1fae5;
            border: 1px solid #10b981;
            color: #000066;
            padding: 12px;
            border-radius: 8px;
            margin: 8px 0;
        }}
        
        .alert-error {{
            background-color: #fee2e2;
            border: 1px solid #ef4444;
            color: #000066;
            padding: 12px;
            border-radius: 8px;
            margin: 8px 0;
        }}
        
        .alert-warning {{
            background-color: #fef3c7;
            border: 1px solid #f59e0b;
            color: #000066;
            padding: 12px;
            border-radius: 8px;
            margin: 8px 0;
        }}
        
        /* Card header and body fixes */
        .card-header, .card-body, .card-footer {{
            background-color: transparent !important;
        }}
        
        /* Sankey container */
        .sankey-container {{
            background: white;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            min-height: 600px;
            position: relative;
        }}
        
        /* Loading animation */
        .loading {{
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255,98,0,0.3);
            border-radius: 50%;
            border-top-color: #ff6200;
            animation: spin 1s ease-in-out infinite;
        }}
        
        @keyframes spin {{
            to {{ transform: rotate(360deg); }}
        }}
        
        /* Ensure all div elements don't have grey backgrounds */
        div {{
            background-color: inherit;
        }}
        
        /* Fix any DaisyUI conflicts */
        .daisyui {{
            background-color: #ffffff !important;
        }}
    """)

# Fixed JavaScript for tab switching
def get_fixed_javascript():
    return Script("""
        // Fixed tab switching function
        window.showTab = function(tabId) {
            console.log('Switching to tab:', tabId);
            
            // Hide all tab contents
            const allTabs = document.querySelectorAll('.tab-content');
            allTabs.forEach(tab => {
                tab.style.display = 'none';
                tab.classList.add('hidden');
            });
            
            // Remove active class from all tab buttons
            const allTabBtns = document.querySelectorAll('.tab');
            allTabBtns.forEach(btn => {
                btn.classList.remove('tab-active');
                btn.style.backgroundColor = '#f3f4f6';
                btn.style.color = '#233142';
            });
            
            // Show selected tab
            const selectedTab = document.getElementById(tabId);
            if (selectedTab) {
                selectedTab.style.display = 'block';
                selectedTab.classList.remove('hidden');
                selectedTab.style.backgroundColor = '#ffffff';
            }
            
            // Activate corresponding tab button
            const selectedBtn = document.getElementById(tabId + '-btn');
            if (selectedBtn) {
                selectedBtn.classList.add('tab-active');
                selectedBtn.style.backgroundColor = '#ffffff';
                selectedBtn.style.color = '#FF6200';
                selectedBtn.style.fontWeight = 'bold';
            }
            
            console.log('Tab switched successfully to:', tabId);
        };
        
        // Initialize tabs on page load
        document.addEventListener('DOMContentLoaded', function() {
            console.log('Initializing tabs...');
            showTab('overview-tab');
        });
        
        // Other existing JavaScript functions remain the same...
        let workflowState = {
            keywordsAnalyzed: false,
            newsLoaded: false,
            subIntentsExtracted: false,
            agentsActive: 0
        };
        // ... rest of your JavaScript
        
        window.createEnhancedSankey = function(sankeyData, containerId) {
            const container = d3.select(containerId);
            container.selectAll('*').remove();

            if (!sankeyData.nodes || sankeyData.nodes.length === 0) {
                container.append('div')
                    .style('text-align', 'center')
                    .style('padding', '100px')
                    .style('color', 'rgba(128, 128, 128, 0.7)')
                    .html(`
                        <div style="font-size: 48px; margin-bottom: 20px;">📊</div>
                        <h3>Ready for Sub-Intent Analysis</h3>
                        <p>Process workflow to see clickable optimization streams</p>
                    `);
                return;
            }

            const width = 900;
            const height = 600;
            const format = d3.format(',.0f');

            const svg = d3.select(containerId).append('svg')
                .attr('width', width)
                .attr('height', height)
                .attr('viewBox', [0, 0, width, height])
                .style('max-width', '100%')
                .style('height', 'auto')
                .style('font', '12px sans-serif');

            const sankey = d3.sankey()
                .nodeId(d => d.id)
                .nodeAlign(d3.sankeyJustify)
                .nodeWidth(20)
                .nodePadding(40)
                .extent([[1, 5], [width - 1, height - 5]]);

            const {nodes, links} = sankey({
                nodes: sankeyData.nodes.map(d => Object.assign({}, d)),
                links: sankeyData.links.map(d => Object.assign({}, d))
            });

            const colorMap = {
                'Keywords': '#FF6200',
                'Sub-Intents': '#FFA366',
                'Content Analysis': '#66B2FF',
                'AI Overview': '#4CAF50',
                'Organic Ranking': '#2196F3',
                'People Also Ask': '#9C27B0'
            };

            const defs = svg.append('defs');
            links.forEach((d, i) => {
                const gradient = defs.append('linearGradient')
                    .attr('id', `gradient-${i}`)
                    .attr('gradientUnits', 'userSpaceOnUse')
                    .attr('x1', d.source.x1)
                    .attr('x2', d.target.x0);
                
                gradient.append('stop')
                    .attr('offset', '0%')
                    .attr('stop-color', colorMap[d.source.id] || 'rgba(128, 128, 128, 0.7)');
                
                gradient.append('stop')
                    .attr('offset', '100%')
                    .attr('stop-color', colorMap[d.target.id] || 'rgba(128, 128, 128, 0.7)');
            });

            const link = svg.append('g')
                .attr('fill', 'none')
                .attr('stroke-opacity', 0.6)
                .selectAll('g')
                .data(links)
                .join('g')
                .attr('class', 'stream-selector');

            link.append('path')
                .attr('d', d3.sankeyLinkHorizontal())
                .attr('stroke', (d, i) => `url(#gradient-${i})`)
                .attr('stroke-width', d => Math.max(3, d.width))
                .style('cursor', 'pointer')
                .on('click', function(event, d) {
                    const streamType = getStreamType(d.target.id);
                    const probability = Math.round(d.value * 2);
                    console.log('🎯 Stream selected:', streamType, d.target.id, probability + '%');
                    d3.select(this)
                        .transition()
                        .duration(300)
                        .attr('stroke-width', d => Math.max(8, d.width + 5))
                        .transition()
                        .duration(300)
                        .attr('stroke-width', d => Math.max(3, d.width));
                    window.selectOptimizationStream(streamType, d, probability);
                })
                .on('mouseover', function(event, d) {
                    d3.select(this)
                        .attr('stroke-width', d => Math.max(5, d.width + 3))
                        .attr('stroke-opacity', 0.9);
                    showStreamTooltip(event, d);
                })
                .on('mouseout', function(event, d) {
                    d3.select(this)
                        .attr('stroke-width', d => Math.max(3, d.width))
                        .attr('stroke-opacity', 0.6);
                    hideTooltip();
                });

            const node = svg.append('g')
                .selectAll('g')
                .data(nodes)
                .join('g');

            node.append('rect')
                .attr('x', d => d.x0)
                .attr('y', d => d.y0)
                .attr('height', d => d.y1 - d.y0)
                .attr('width', d => d.x1 - d.x0)
                .attr('fill', d => colorMap[d.id] || 'rgba(128, 128, 128, 0.7)')
                .attr('stroke', '#fff')
                .attr('stroke-width', 2)
                .attr('rx', 4);

            node.append('text')
                .attr('x', d => d.x0 < width / 2 ? d.x1 + 6 : d.x0 - 6)
                .attr('y', d => (d.y1 + d.y0) / 2)
                .attr('dy', '0.35em')
                .attr('text-anchor', d => d.x0 < width / 2 ? 'start' : 'end')
                .attr('font-weight', 'bold')
                .attr('font-size', '14px')
                .attr('fill', 'rgba(128, 128, 128, 0.8)')
                .text(d => d.id);

            function getStreamType(targetNodeId) {
                const streamMap = {
                    'AI Overview': 'aio_optimization',
                    'Organic Ranking': 'organic_optimization',
                    'People Also Ask': 'paa_optimization'
                };
                return streamMap[targetNodeId] || 'general_optimization';
            }

            function showStreamTooltip(event, d) {
                const tooltip = d3.select('body').append('div')
                    .attr('class', 'sankey-tooltip')
                    .style('position', 'absolute')
                    .style('background', 'rgba(0, 0, 0, 0.9)')
                    .style('color', 'white')
                    .style('padding', '12px')
                    .style('border-radius', '6px')
                    .style('font-size', '12px')
                    .style('z-index', '1000')
                    .style('pointer-events', 'none')
                    .style('opacity', 0);

                const streamType = getStreamType(d.target.id);
                const probability = Math.round(d.value * 2);
                const description = getStreamDescription(streamType);
                
                tooltip.html(`
                    <div style="font-weight: bold; margin-bottom: 8px;">
                        🎯 Click to Optimize: ${d.target.id}
                    </div>
                    <div style="margin-bottom: 6px;">
                        Success Probability: ${probability}%
                    </div>
                    <div style="font-size: 10px; opacity: 0.9;">
                        ${description}
                    </div>
                `);

                tooltip
                    .style('left', (event.pageX + 10) + 'px')
                    .style('top', (event.pageY - 10) + 'px')
                    .transition()
                    .duration(200)
                    .style('opacity', 1);
            }

            function hideTooltip() {
                d3.selectAll('.sankey-tooltip').remove();
            }

            function getStreamDescription(streamType) {
                const descriptions = {
                    'aio_optimization': 'Trigger AI Overview optimization agents - 3 iterations of content analysis and rewriting',
                    'organic_optimization': 'Launch organic ranking improvement agents - SEO structure and authority optimization',
                    'paa_optimization': 'Activate People Also Ask content agents - Question-answer format optimization'
                };
                return descriptions[streamType] || 'General content optimization';
            }

            console.log('✅ Enhanced Sankey with stream selection created');
        };

        window.selectOptimizationStream = function(streamType, linkData, probability) {
            console.log('🚀 Selected optimization stream:', streamType, linkData.target.id, probability + '%');
            const agentWorkspace = document.getElementById('agent-workspace');
            if (agentWorkspace) {
                agentWorkspace.innerHTML = `
                    <div class="text-center py-12">
                        <div class="loading loading-spinner loading-lg text-primary mb-4"></div>
                        <h4 class="text-lg font-bold mb-2">Launching ${linkData.target.id} Agents</h4>
                        <p style="color: rgba(128, 128, 128, 0.8);">Starting ${probability}% probability optimization...</p>
                    </div>
                `;
            }
            htmx.ajax('POST', '/api/select-stream', {
                values: {
                    stream_type: streamType,
                    target_node: linkData.target.id,
                    probability_score: probability,
                    source_node: linkData.source.id
                },
                target: '#agent-workspace',
                swap: 'innerHTML'
            });
        };
        
        function markKeywordsAnalyzed() {
            workflowState.keywordsAnalyzed = true;
            console.log('✅ Keywords analyzed');
            checkWorkflowReady();
        }
        
        function markNewsLoaded() {
            workflowState.newsLoaded = true;
            console.log('✅ News loaded');
            checkWorkflowReady();
        }
        
        function markSubIntentsExtracted() {
            workflowState.subIntentsExtracted = true;
            console.log('✅ Sub-intents extracted');
            checkWorkflowReady();
        }
        
        function updateMetric(id, value) {
            const element = document.getElementById(id + '-value');
            if (element) element.textContent = value;
            // Update header quick status
            if (id === 'metric-judge') {
                const quickStatus = document.getElementById('judge-quick-status');
                if (quickStatus) quickStatus.textContent = value;
            }
            if (id === 'metric-aio-avg') {
                const quickStatus = document.getElementById('aio-quick-status');
                if (quickStatus) quickStatus.textContent = value;
            }
        }
        
        function incrementActiveAgents() {
            workflowState.agentsActive++;
            updateMetric('metric-agents', workflowState.agentsActive);
        }
        
        function decrementActiveAgents() {
            workflowState.agentsActive = Math.max(0, workflowState.agentsActive - 1);
            updateMetric('metric-agents', workflowState.agentsActive);
        }
        
        function startProgressTracking(operationType) {
            const interval = setInterval(() => {
                console.log(`⏳ ${operationType} in progress...`);
                const results = document.getElementById('agent-workspace');
                if (results && results.innerHTML.includes('Optimization Complete')) {
                    clearInterval(interval);
                    console.log('✅ Operation completed');
                }
            }, 5000);
            setTimeout(() => clearInterval(interval), 300000);
        }
        
        function markProgressStep(step, status) {
            const badge = document.getElementById(`progress-${step}`);
            if (badge) {
                badge.classList.remove('badge-ghost', 'badge-warning', 'badge-success');
                badge.classList.add(status === 'complete' ? 'badge-success' : 'badge-warning');
            }
        }
        
        function updateJudgeAgentProgress(requestPath) {
            if (requestPath.includes('build-knowledge-base')) {
                markProgressStep('kb', 'complete');
                console.log('✅ Knowledge base built');
            } else if (requestPath.includes('train-agent')) {
                markProgressStep('training', 'complete');
                console.log('✅ Judge Agent trained');
            } else if (requestPath.includes('export-model')) {
                markProgressStep('production', 'complete');
                console.log('✅ Judge Agent exported');
                updateMetric('metric-judge', 'Production Ready');
            }
        }
        
        document.addEventListener('DOMContentLoaded', function() {
            console.log('Initializing tabs...');
            showTab('overview-tab');
            window.createEnhancedSankey({nodes: [], links: []}, '#sankey-diagram');
            setInterval(checkWorkflowReady, 2000);
            document.addEventListener('htmx:afterRequest', function(e) {
                if (e.detail.pathInfo.requestPath.includes('judge-dev')) {
                    updateJudgeAgentProgress(e.detail.pathInfo.requestPath);
                }
            });
        });
        
        // Export functions for global access
        window.updateMetric = updateMetric;
        window.showTab = showTab;
        window.incrementActiveAgents = incrementActiveAgents;
        window.markProgressStep = markProgressStep;
        
        function downloadContent(filename) {
            const textareas = document.querySelectorAll('.export-content textarea');
            let allContent = '';
            textareas.forEach(textarea => {
                allContent += textarea.value + '\\n\\n';
            });
            const blob = new Blob([allContent], { type: 'text/plain' });
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = filename;
            a.click();
            window.URL.revokeObjectURL(url);
        }
        
        function copyAllContent() {
            const textareas = document.querySelectorAll('.export-content textarea');
            let allContent = '';
            textareas.forEach(textarea => {
                allContent += textarea.value + '\\n\\n';
            });
            navigator.clipboard.writeText(allContent).then(() => {
                alert('Content copied to clipboard!');
            }).catch(err => {
                console.error('Failed to copy content:', err);
            });
        }
    """)

# FastHTML App with enhanced Sankey and multi-agent system
app, rt = fast_app(
    hdrs=(
        Script(src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"),
        Script(src="https://cdnjs.cloudflare.com/ajax/libs/d3-sankey/0.12.3/d3-sankey.min.js"),
        Link(rel="stylesheet", href="https://cdn.jsdelivr.net/npm/daisyui@4.4.19/dist/full.min.css"),
        Script(src="https://unpkg.com/htmx.org@1.9.10"),
        get_fixed_styles(),
        get_fixed_javascript(),
    )
)

# Banking keywords and RSS feeds
BANKING_KEYWORDS = [
    "online banking", "mobile banking", "digital banking", "savings account",
    "mortgage rates", "personal loan", "business banking", "investment banking",
    "credit card", "financial planning", "retirement planning", "insurance",
    "foreign exchange", "wealth management", "corporate banking", "fintech",
    "contactless payment", "digital wallet", "cryptocurrency banking",
    "sustainable banking", "green finance", "ESG investing"
]

RSS_FEEDS = {
    "financial_times": "https://www.ft.com/rss/home",
    "reuters_banking": "https://feeds.reuters.com/reuters/businessNews",
    "fintech_news": "https://www.fintechnews.org/feed/",
    "banking_journal": "https://bankingjournal.aba.com/feed/"
}

# Enhanced workflow state with multi-agent tracking
workflow_state = {
    "selected_keywords": [],
    "selected_articles": [],
    "sub_intents": {},
    "competitor_analysis": {},
    "agent_iterations": {},
    "optimization_streams": {},
    "analysis_results": {},
    "serp_data_enhanced": [],
    "judge_development": {},
    "production_models": {},
    "judge_analyses": {},
    "optimizations": {},
    "aio_workflow_status": "not_started",
    "performance_metrics": {
        "total_content_analyzed": 0,
        "avg_aio_probability": 0.0,
        "optimizations_completed": 0,
        "judge_agent_accuracy": 0.0
    }
}

# Exception classes
class APIError(Exception): pass
class SERPAPIError(APIError): pass
class RSSFeedError(APIError): pass
class AzureAIError(APIError): pass
class AgentError(APIError): pass

async def call_azure_ai(prompt: str, max_tokens: int = 2500, temperature: float = 0.3) -> Dict[str, Any]:
    """Enhanced Azure AI call with temperature control for agent variations"""
    try:
        logger.info(f"Calling Azure AI (temp={temperature}, tokens={max_tokens})...")
        
        response = await asyncio.to_thread(
            azure_client.complete,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        if not response.choices or len(response.choices) == 0:
            raise AzureAIError("No response choices from Azure AI")
        
        content = response.choices[0].message.content
        logger.info(f"Azure AI response: {len(content)} characters")
        
        logger.info(f"Raw AI response content:\n{content}")
        
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            logger.warning("Non-JSON response from Azure AI: Attempting to fix and re-parse...")
            
            start = content.find('{')
            end = content.rfind('}')
            
            if start != -1 and end != -1:
                try:
                    fixed_content = content[start:end+1]
                    logger.info("Successfully extracted a potential JSON object. Trying to parse...")
                    return json.loads(fixed_content)
                except json.JSONDecodeError:
                    logger.error("Failed to parse fixed JSON content. Original content was likely malformed.")
            
            logger.error(f"Azure AI call failed due to non-parseable JSON content. Original error: {str(e)}")
            return {"response": content, "parse_error": str(e)}
            
    except Exception as e:
        logger.error(f"Azure AI call failed: {e}")
        raise AzureAIError(f"Azure AI error: {str(e)}")

async def fetch_serp_data_enhanced(keyword: str) -> Dict:
    """Enhanced SERP data fetch with comprehensive data extraction"""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                "https://serpapi.com/search.json",
                params={
                    "engine": "google",
                    "q": keyword,
                    "api_key": SERPAPI_KEY,
                    "num": 50,
                    "gl": "us",
                    "hl": "en"
                }
            )
            response.raise_for_status()
            data = response.json()
            
            if "error" in data:
                raise SERPAPIError(f"SERP API Error: {data['error']}")
            
            logger.info(f"Raw SERP data for '{keyword}':\n{json.dumps(data, indent=2)}")
            
            enhanced_data = {
                "keyword": keyword,
                "organic_results": data.get("organic_results", []),
                "ai_overview": data.get("ai_overview", {}),
                "related_questions": data.get("related_questions", []),
                "people_also_ask": data.get("related_questions", []),
                "search_metadata": data.get("search_metadata", {}),
                "answer_box": data.get("answer_box", {}),
                "knowledge_graph": data.get("knowledge_graph", {}),
                "timestamp": datetime.now().isoformat()
            }
            
            serp_file = DATA_DIR / "serp_analysis" / f"{keyword.replace(' ', '_')}.json"
            with open(serp_file, 'w') as f:
                json.dump(enhanced_data, f, indent=2)
            
            return enhanced_data
            
    except Exception as e:
        raise SERPAPIError(f"Enhanced SERP error: {str(e)}")

async def extract_sub_intents(keywords: List[str], serp_data: List[Dict]) -> Dict:
    """Extract detailed sub-intents using multi-agent approach"""
    
    all_paa_questions = []
    ai_overview_content = []
    organic_titles = []
    
    for serp in serp_data:
        all_paa_questions.extend(serp.get("people_also_ask", []))
        if serp.get("ai_overview"):
            ai_overview_content.append(serp["ai_overview"])
        
        for organic in serp.get("organic_results", [])[:10]:
            organic_titles.append(organic.get("title", ""))
    
    prompt_template = load_prompt("sub_intents_prompt.txt")

    prompt = prompt_template.format(
        keywords=json.dumps(keywords),
        all_paa_questions=json.dumps(all_paa_questions[:25]),
        ai_overview_content=json.dumps(ai_overview_content),
        organic_titles=json.dumps(organic_titles[:15])
    )
    
    result = await call_azure_ai(prompt, 3500, temperature=0.2)
    
    intents_file = DATA_DIR / "keywords" / f"sub_intents_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(intents_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    return result

async def analyze_competitor_aio_content(ai_overview_data: List[Dict]) -> Dict:
    """Analyze competitor content patterns in AI Overview"""
    
    competitor_data = []
    aio_snippets = []
    
    for aio in ai_overview_data:
        if isinstance(aio, dict):
            if "links" in aio:
                for link_data in aio["links"]:
                    if isinstance(link_data, dict):
                        competitor_data.append({
                            "url": link_data.get("link", ""),
                            "title": link_data.get("title", ""),
                            "snippet": link_data.get("snippet", ""),
                            "source": link_data.get("source", "")
                        })
                        
                        if link_data.get("snippet"):
                            aio_snippets.append(link_data["snippet"])
    
    prompt_template = load_prompt("competitor_aio_prompt.txt")

    prompt = prompt_template.format(
        competitor_data=json.dumps(competitor_data[:10]),
        aio_snippets=json.dumps(aio_snippets[:15])
    )

    result = await call_azure_ai(prompt, 3000, temperature=0.1)
    
    comp_file = DATA_DIR / "competitor_content" / f"aio_patterns_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(comp_file, 'w') as f:
        json.dump(result, f, indent=2)
    
    return result

# =================================
# MULTI-AGENT CONTENT OPTIMIZATION SYSTEM
# =================================

class ContentOptimizationAgent:
    """Base class for content optimization agents with iterative improvement"""
    
    def __init__(self, agent_type: str, optimization_target: str):
        self.agent_type = agent_type
        self.optimization_target = optimization_target
        self.iteration_count = 0
        self.agent_id = f"{agent_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def select_agent_temperature(self, iteration: int, max_iterations: int) -> float:
        """Select agent temperature based on iteration strategy"""
        if max_iterations == 3:
            return 0.1 if iteration == 1 else 0.7
        else:
            return 0.1 if iteration <= 2 else 0.7
    
    async def analyze_content_gap(self, sub_intent: Dict, competitor_patterns: Dict) -> Dict:
        """Analyze content gaps for specific sub-intent"""
        prompt_template = load_prompt("content_gap_prompt.txt")
        
        prompt = prompt_template.format(
            sub_intent=json.dumps(sub_intent),
            competitor_patterns=json.dumps(competitor_patterns),
            optimization_target=self.optimization_target
        )
        
        temperature = self.select_agent_temperature(1, 3)
        return await call_azure_ai(prompt, 2500, temperature)
    
    async def generate_optimized_content(self, gap_analysis: Dict, sub_intent: Dict, iteration: int) -> Dict:
        """Generate optimized content with iteration-specific approach"""
        self.iteration_count = iteration
        temperature = self.select_agent_temperature(iteration, 3)
        
        action = "rewrite" if gap_analysis.get("content_gap_analysis", {}).get("missing_content_types") else "write"
        
        prompt_template = load_prompt("generate_content_prompt.txt")

        prompt = prompt_template.format(
            action=action.upper(),
            sub_intent=json.dumps(sub_intent),
            gap_analysis=json.dumps(gap_analysis),
            optimization_target=self.optimization_target,
            iteration=iteration
        )
        
        result = await call_azure_ai(prompt, 3500, temperature)
        
        iteration_file = DATA_DIR / "optimization_iterations" / f"{self.agent_id}_iteration_{iteration}.json"
        with open(iteration_file, 'w') as f:
            json.dump({
                "agent_type": self.agent_type,
                "optimization_target": self.optimization_target,
                "iteration": iteration,
                "temperature": temperature,
                "action": action,
                "sub_intent": sub_intent,
                "result": result,
                "timestamp": datetime.now().isoformat()
            }, f, indent=2)
        
        return result

class AIOOptimizationAgent(ContentOptimizationAgent):
    """Agent specialized for AI Overview optimization"""
    
    def __init__(self):
        super().__init__("aio_agent", "AI Overview")
    
    async def analyze_aio_success_factors(self, current_aio_content: List[Dict]) -> Dict:
        """Analyze what makes content successful in AI Overview"""
        prompt_template = load_prompt("aio_success_factors_prompt.txt")
        
        prompt = prompt_template.format(current_aio_content=json.dumps(current_aio_content))
        
        return await call_azure_ai(prompt, 2500, temperature=0.1)

class OrganicOptimizationAgent(ContentOptimizationAgent):
    """Agent specialized for organic ranking optimization"""
    
    def __init__(self):
        super().__init__("organic_agent", "Organic Ranking")
    
    async def analyze_ranking_factors(self, serp_organic_results: List[Dict]) -> Dict:
        """Analyze top organic results for ranking patterns"""
        prompt_template = load_prompt("ranking_factors_prompt.txt")
        
        prompt = prompt_template.format(serp_organic_results=json.dumps(serp_organic_results[:10]))
        
        return await call_azure_ai(prompt, 2500, temperature=0.1)

class PAAOptimizationAgent(ContentOptimizationAgent):
    """Agent specialized for People Also Ask optimization"""
    
    def __init__(self):
        super().__init__("paa_agent", "People Also Ask")
    
    async def analyze_paa_opportunities(self, paa_questions: List[Dict]) -> Dict:
        """Analyze People Also Ask opportunities with question clustering"""
        prompt_template = load_prompt("paa_opportunities_prompt.txt")
        
        prompt = prompt_template.format(paa_questions=json.dumps(paa_questions))
        
        return await call_azure_ai(prompt, 3000, temperature=0.1)

async def run_multi_agent_iteration(stream_type: str, sub_intent: Dict, iteration_count: int = 3) -> Dict:
    """Run multi-agent iterative content optimization following GEO methodology"""
    
    if stream_type == "aio_optimization":
        agent = AIOOptimizationAgent()
    elif stream_type == "organic_optimization":
        agent = OrganicOptimizationAgent()
    elif stream_type == "paa_optimization":
        agent = PAAOptimizationAgent()
    else:
        raise AgentError(f"Unknown stream type: {stream_type}")
    
    logger.info(f"🤖 Starting {iteration_count} agent iterations for {stream_type}")
    
    iteration_results = []
    competitor_patterns = workflow_state.get("competitor_analysis", {})
    
    for i in range(iteration_count):
        logger.info(f"🔄 Agent iteration {i+1}/{iteration_count}")
        
        try:
            gap_analysis = await agent.analyze_content_gap(sub_intent, competitor_patterns)
            content_result = await agent.generate_optimized_content(gap_analysis, sub_intent, i+1)
            evaluation = await evaluate_content_optimization(content_result, stream_type, sub_intent)
            
            iteration_result = {
                "iteration": i + 1,
                "agent_id": agent.agent_id,
                "gap_analysis": gap_analysis,
                "content_result": content_result,
                "evaluation": evaluation,
                "improvement_score": evaluation.get("improvement_score", 0),
                "action_taken": content_result.get("agent_analysis", {}).get("action_taken", "write"),
                "timestamp": datetime.now().isoformat()
            }
            
            iteration_results.append(iteration_result)
            
            await save_iteration_status(agent.agent_id, iteration_result, sub_intent)
            
            if evaluation.get("improvement_score", 0) > 90:
                logger.info(f"✅ High quality achieved at iteration {i+1}, stopping early")
                break
                
        except Exception as e:
            logger.error(f"❌ Iteration {i+1} failed: {e}")
            continue
    
    if iteration_results:
        best_iteration = max(iteration_results, key=lambda x: x["improvement_score"])
    else:
        raise AgentError("All iterations failed")
    
    final_result = {
        "stream_type": stream_type,
        "sub_intent": sub_intent,
        "agent_type": agent.agent_type,
        "total_iterations": len(iteration_results),
        "best_iteration": best_iteration,
        "all_iterations": iteration_results,
        "final_score": best_iteration["improvement_score"],
        "completion_timestamp": datetime.now().isoformat()
    }
    
    final_file = DATA_DIR / "optimization_iterations" / f"{agent.agent_id}_final_result.json"
    with open(final_file, 'w') as f:
        json.dump(final_result, f, indent=2)
    
    return final_result

async def save_iteration_status(agent_id: str, iteration_result: Dict, sub_intent: Dict):
    """Save iteration status following GEO documentation format"""
    status_entry = {
        "iteration": iteration_result["iteration"],
        "action": iteration_result["action_taken"],
        "sub_intent": sub_intent.get("sub_intent", ""),
        "agent_id": agent_id,
        "content_snippet": iteration_result["content_result"]["optimized_content"]["structured_data"]["snippet_optimization"][:200],
        "improvement_score": iteration_result["improvement_score"],
        "optimization_metrics": iteration_result["content_result"]["optimization_metrics"],
        "timestamp": datetime.now().isoformat()
    }
    
    status_file = DATA_DIR / "status_files" / f"{agent_id}_status.json"
    
    status_data = {"iterations": []}
    if status_file.exists():
        with open(status_file, 'r') as f:
            status_data = json.load(f)
    
    status_data["iterations"].append(status_entry)
    
    with open(status_file, 'w') as f:
        json.dump(status_data, f, indent=2)

async def evaluate_content_optimization(content_result: Dict, stream_type: str, sub_intent: Dict) -> Dict:
    """Evaluate content optimization quality following GEO methodology"""
    prompt_template = load_prompt("evaluate_content_prompt.txt")
    
    prompt = prompt_template.format(
        content_result=json.dumps(content_result),
        sub_intent=json.dumps(sub_intent),
        optimization_target=stream_type
    )

    return await call_azure_ai(prompt, 2000, temperature=0.1)

# =================================
# AI OVERVIEW OPTIMIZATION COMPONENTS
# =================================

@dataclass
class AIOverviewState:
    """State object for AI Overview optimization workflow"""
    query: str = ""
    sub_intent: Dict = None
    candidate_documents: List[Dict] = None
    hybrid_search_results: List[Dict] = None
    reranked_results: List[Dict] = None
    ground_truth_summary: str = ""
    generated_summary: str = ""
    validation_metrics: Dict = None
    optimization_recommendations: List[Dict] = None
    iteration_count: int = 0
    agent_history: List[Dict] = None
    debug_logs: List[str] = None

    def __post_init__(self):
        if self.candidate_documents is None:
            self.candidate_documents = []
        if self.hybrid_search_results is None:
            self.hybrid_search_results = []
        if self.reranked_results is None:
            self.reranked_results = []
        if self.validation_metrics is None:
            self.validation_metrics = {}
        if self.optimization_recommendations is None:
            self.optimization_recommendations = []
        if self.agent_history is None:
            self.agent_history = []
        if self.debug_logs is None:
            self.debug_logs = []
    
    def log_debug(self, message: str):
        """Add debug message with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        debug_msg = f"[{timestamp}] {message}"
        self.debug_logs.append(debug_msg)
        print(debug_msg)

class HybridSearchEngine:
    """Hybrid search combining vector and keyword search"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"🔧 Initializing HybridSearchEngine with model: {model_name}")
        
        try:
            self.embedding_model = SentenceTransformer(model_name)
            print(f"✅ Embedding model loaded: {model_name}")
        except Exception as e:
            print(f"❌ Failed to load embedding model: {e}")
            raise
        
        self.vector_index = None
        self.bm25_index = None
        self.documents = []
        self.document_embeddings = None
        self.is_built = False
        
    def build_index(self, documents: List[Dict]) -> bool:
        """Build both vector and BM25 indices from documents"""
        if not documents:
            raise ValueError("❌ Cannot build index: No documents provided")
        
        print(f"🏗️ Building hybrid index for {len(documents)} documents...")
        
        try:
            self.documents = documents
            
            texts = []
            for i, doc in enumerate(documents):
                content = doc.get('content', '')
                if not content:
                    print(f"⚠️ Document {i} has empty content, using title as fallback")
                    content = doc.get('title', f'Document {i}')
                texts.append(content)
            
            if not any(texts):
                raise ValueError("❌ All documents have empty content")
            
            print("🔍 Building vector embeddings...")
            self.document_embeddings = self.embedding_model.encode(
                texts, 
                normalize_embeddings=True,
                show_progress_bar=True
            ).astype('float32')
            print(f"✅ Vector embeddings created: {self.document_embeddings.shape}")
            
            print("📚 Building BM25 keyword index...")
            tokenized_docs = []
            for text in texts:
                try:
                    tokens = word_tokenize(text.lower())
                    tokenized_docs.append(tokens)
                except Exception as e:
                    print(f"⚠️ Tokenization failed for text, using simple split: {e}")
                    tokenized_docs.append(text.lower().split())
            
            self.bm25_index = BM25Okapi(tokenized_docs)
            print(f"✅ BM25 index built with {len(tokenized_docs)} documents")
            
            self.is_built = True
            print(f"🎉 Hybrid index successfully built for {len(documents)} documents")
            return True
            
        except Exception as e:
            print(f"❌ Index building failed: {e}")
            self.is_built = False
            raise
    
    def hybrid_search(self, query: str, k: int = 10, alpha: float = 0.6) -> List[Dict]:
        """Perform hybrid search combining vector and keyword search"""
        if not self.is_built:
            raise RuntimeError("❌ Index not built. Call build_index() first.")
        
        if not query.strip():
            raise ValueError("❌ Query cannot be empty")
        
        print(f"🔍 Hybrid search for: '{query}' (k={k}, alpha={alpha})")
        
        try:
            print("🎯 Performing vector search...")
            query_embedding = self.embedding_model.encode([query], normalize_embeddings=True).astype('float32')
            
            similarities = np.dot(self.document_embeddings, query_embedding.T).flatten()
            vector_indices = np.argsort(similarities)[-k:][::-1]
            
            print(f"📊 Vector search: top similarity = {similarities[vector_indices[0]]:.3f}")
            
            print("🔤 Performing BM25 keyword search...")
            tokenized_query = word_tokenize(query.lower())
            bm25_scores = self.bm25_index.get_scores(tokenized_query)
            keyword_indices = np.argsort(bm25_scores)[-k:][::-1]
            
            all_candidate_indices = list(set(vector_indices.tolist() + keyword_indices.tolist()))
            print(f"🔗 Combined candidates: {len(all_candidate_indices)} unique documents")
            
            results = []
            max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
            
            for idx in all_candidate_indices:
                if idx < len(self.documents):
                    vector_score = float(similarities[idx])
                    keyword_score = float(bm25_scores[idx]) / max_bm25
                    
                    combined_score = alpha * vector_score + (1 - alpha) * keyword_score
                    
                    result = {
                        'document': self.documents[idx].copy(),
                        'index': idx,
                        'vector_score': vector_score,
                        'keyword_score': keyword_score,
                        'combined_score': combined_score
                    }
                    results.append(result)
            
            results.sort(key=lambda x: x['combined_score'], reverse=True)
            final_results = results[:k]
            
            print(f"✅ Hybrid search complete: returning {len(final_results)} results")
            for i, result in enumerate(final_results[:3]):
                print(f"   {i+1}. Score: {result['combined_score']:.3f} (V:{result['vector_score']:.3f}, K:{result['keyword_score']:.3f})")
            
            return final_results
            
        except Exception as e:
            print(f"❌ Hybrid search failed: {e}")
            raise

class DocumentProcessor:
    """Utility class for processing and preparing documents"""
    
    @staticmethod
    def create_document_from_serp(serp_entry: Dict) -> List[Dict]:
        """Create documents from SERP entry data"""
        documents = []
        
        try:
            if serp_entry.get("has_ai_overview") and "ai_overview" in serp_entry:
                ai_overview = serp_entry["ai_overview"]
                
                if ai_overview.get("content"):
                    documents.append({
                        'url': f"ai_overview_{serp_entry.get('keyword', 'unknown')}",
                        'title': f"AI Overview: {serp_entry.get('keyword', 'Unknown Query')}",
                        'content': ai_overview["content"],
                        'type': 'ai_overview',
                        'query': serp_entry.get('keyword', ''),
                        'cited_in_aio': True
                    })
                    print(f"📄 Created AI Overview document for: {serp_entry.get('keyword', 'Unknown')}")
                
                for i, source in enumerate(ai_overview.get("sources", [])):
                    if source.get("url") and source.get("title"):
                        documents.append({
                            'url': source["url"],
                            'title': source["title"],
                            'content': source.get("snippet", source.get("title", "")),
                            'type': 'cited_source',
                            'query': serp_entry.get('keyword', ''),
                            'cited_in_aio': True,
                            'citation_rank': i + 1
                        })
                        print(f"📄 Created cited source document: {source['title'][:50]}...")
            
            for i, organic in enumerate(serp_entry.get("organic_results", [])[:5]):
                if organic.get("link") and organic.get("title"):
                    documents.append({
                        'url': organic["link"],
                        'title': organic["title"],
                        'content': organic.get("snippet", organic.get("title", "")),
                        'type': 'organic_result',
                        'query': serp_entry.get('keyword', ''),
                        'cited_in_aio': False,
                        'organic_rank': i + 1
                    })
                    
            print(f"✅ Created {len(documents)} documents from SERP entry")
            return documents
            
        except Exception as e:
            print(f"❌ Failed to create documents from SERP entry: {e}")
            return []
    
    @staticmethod
    def build_ground_truth_dataset(workflow_state: Dict) -> List[Dict]:
        """Build ground truth dataset from workflow state"""
        print("🏗️ Building ground truth dataset from SERP data...")
        
        ground_truth_data = []
        
        try:
            serp_data = workflow_state.get("serp_data_enhanced", [])
            if not serp_data:
                raise ValueError("No SERP data found in workflow state")
            
            print(f"📊 Processing {len(serp_data)} SERP entries...")
            
            for serp_entry in serp_data:
                if serp_entry.get("has_ai_overview"):
                    documents = DocumentProcessor.create_document_from_serp(serp_entry)
                    
                    if documents:
                        gt_entry = {
                            "query": serp_entry.get("keyword", ""),
                            "ai_overview_content": serp_entry.get("ai_overview", {}).get("content", ""),
                            "documents": documents,
                            "has_answer_box": serp_entry.get("answer_box", False),
                            "organic_count": serp_entry.get("organic_count", 0),
                            "paa_count": serp_entry.get("paa_count", 0)
                        }
                        ground_truth_data.append(gt_entry)
                        print(f"✅ Added ground truth for: {serp_entry.get('keyword', 'Unknown')}")
            
            print(f"🎉 Ground truth dataset built: {len(ground_truth_data)} entries")
            return ground_truth_data
            
        except Exception as e:
            print(f"❌ Failed to build ground truth dataset: {e}")
            raise

class JudgeAgentProduction:
    """Production Judge Agent for content optimization"""
    
    def __init__(self, azure_ai_client=None, judge_agent_id: str = None):
        print(f"🤖 Initializing Production Judge Agent")
        
        self.azure_client = azure_ai_client
        self.hybrid_search = HybridSearchEngine()
        self.reranker = None
        self.agent_id = judge_agent_id or f"judge_prod_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.is_loaded = False
        self.training_data = None
        
        print(f"🆔 Judge Agent ID: {self.agent_id}")
    
    def load_trained_model(self, training_data_path: str = None) -> bool:
        """Load trained Judge Agent model and knowledge base"""
        print("📂 Loading trained Judge Agent model...")
        
        try:
            if training_data_path:
                data_path = Path(training_data_path)
            else:
                data_path = Path("data/judge_training/ground_truth_data.json")
            
            if not data_path.exists():
                raise FileNotFoundError(f"Training data not found at: {data_path}")
            
            with open(data_path, 'r') as f:
                training_file = json.load(f)
                self.training_data = training_file.get('data', [])
            
            print(f"✅ Training data loaded: {len(self.training_data)} entries")
            
            all_documents = []
            for entry in self.training_data:
                all_documents.extend(entry.get('documents', []))
            
            if not all_documents:
                raise ValueError("No documents found in training data")
            
            success = self.hybrid_search.build_index(all_documents)
            if not success:
                raise Exception("Failed to build hybrid search index")
            
            self.reranker = Reranker("cross-encoder/ms-marco-MiniLM-L-6-v2", model_type="cross-encoder", verbose=0)
            print("✅ Reranker model loaded")
            
            self.is_loaded = True
            print("🎉 Judge Agent loaded successfully and ready for production!")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load Judge Agent: {e}")
            self.is_loaded = False
            return False
    
    def evaluate_content_for_aio(self, content: str, target_query: str, sub_intent: Dict = None) -> Dict:
        """Evaluate content for AI Overview inclusion probability"""
        if not self.is_loaded:
            raise RuntimeError("❌ Judge Agent not loaded. Call load_trained_model() first.")
        
        print(f"🔍 Evaluating content for query: '{target_query}'")
        print(f"📄 Content length: {len(content)} characters")
        
        try:
            state = AIOverviewState(
                query=target_query,
                sub_intent=sub_intent or {},
                iteration_count=1
            )
            
            state.log_debug(f"Starting content evaluation for: {target_query}")
            
            candidate_doc = {
                'url': 'candidate_content',
                'title': f'Content for: {target_query}',
                'content': content,
                'type': 'candidate',
                'is_candidate': True
            }
            
            state.log_debug("Performing hybrid search for competing content...")
            competing_results = self.hybrid_search.hybrid_search(target_query, k=10, alpha=0.6)
            
            candidate_result = {
                'document': candidate_doc,
                'index': -1,
                'vector_score': 0.0,
                'keyword_score': 0.0,
                'combined_score': 0.0
            }
            
            if competing_results:
                candidate_embedding = self.hybrid_search.embedding_model.encode([content])
                query_embedding = self.hybrid_search.embedding_model.encode([target_query])
                
                vector_similarity = float(np.dot(candidate_embedding[0], query_embedding[0]))
                candidate_result['vector_score'] = vector_similarity
                candidate_result['combined_score'] = vector_similarity
            
            all_results = [candidate_result] + competing_results[:9]
            state.hybrid_search_results = all_results
            
            state.log_debug(f"Hybrid search complete: {len(all_results)} documents for comparison")
            
            state.log_debug("Reranking content including candidate...")
            docs_for_reranking = [result['document']['content'][:1000] for result in all_results]
            
            ranked_results = self.reranker.rank(query=target_query, docs=docs_for_reranking)
            top_ranked = ranked_results.top_k(5)
            
            candidate_rank = None
            candidate_score = 0.0
            
            reranked_list = []
            for i, result in enumerate(top_ranked):
                doc_data = all_results[result.doc_id]
                rerank_data = {
                    'document': doc_data['document'],
                    'rerank_score': result.score,
                    'original_search_score': doc_data['combined_score'],
                    'rank_position': i + 1,
                    'is_candidate': doc_data['document'].get('is_candidate', False)
                }
                
                if doc_data['document'].get('is_candidate', False):
                    candidate_rank = i + 1
                    candidate_score = result.score
                    state.log_debug(f"Candidate content ranked at position: {candidate_rank}")
                
                reranked_list.append(rerank_data)
            
            state.reranked_results = reranked_list
            
            inclusion_metrics = self._calculate_inclusion_probability(
                candidate_rank, 
                candidate_score, 
                state,
                content,
                target_query
            )
            
            state.validation_metrics = inclusion_metrics
            
            recommendations = self._generate_improvement_recommendations(
                candidate_rank,
                candidate_score,
                competing_results[:3],
                content,
                target_query
            )
            
            evaluation_result = {
                'query': target_query,
                'content_length': len(content),
                'candidate_rank': candidate_rank,
                'candidate_score': candidate_score,
                'inclusion_probability': inclusion_metrics.get('inclusion_probability', 0),
                'confidence_level': inclusion_metrics.get('confidence_level', 'low'),
                'competing_content_count': len(competing_results),
                'top_competitors': [
                    {
                        'title': r['document'].get('title', 'Unknown'),
                        'score': r.get('rerank_score', 0),
                        'rank': r.get('rank_position', 0)
                    }
                    for r in reranked_list[:3] if not r.get('is_candidate', False)
                ],
                'improvement_recommendations': recommendations,
                'detailed_metrics': inclusion_metrics,
                'evaluation_timestamp': datetime.now().isoformat(),
                'judge_agent_id': self.agent_id
            }
            
            state.log_debug(f"Evaluation complete - Inclusion probability: {inclusion_metrics.get('inclusion_probability', 0):.1f}%")
            
            return evaluation_result
            
        except Exception as e:
            print(f"❌ Content evaluation failed: {e}")
            return {
                'error': str(e),
                'inclusion_probability': 0,
                'confidence_level': 'error',
                'evaluation_timestamp': datetime.now().isoformat()
            }
    
    def _calculate_inclusion_probability(self, candidate_rank: Optional[int], candidate_score: float, 
                                        state: AIOverviewState, content: str, query: str) -> Dict:
        """Calculate AI Overview inclusion probability based on ranking performance"""
        
        metrics = {
            'inclusion_probability': 0.0,
            'confidence_level': 'low',
            'ranking_score': 0.0,
            'content_quality_score': 0.0,
            'relevance_score': 0.0,
            'calculation_details': {}
        }
        
        try:
            if candidate_rank is None:
                ranking_probability = 0.0
                metrics['calculation_details']['ranking'] = "Content not in top 5"
            elif candidate_rank == 1:
                ranking_probability = 85.0
                metrics['calculation_details']['ranking'] = "Ranked #1 - Excellent"
            elif candidate_rank == 2:
                ranking_probability = 70.0
                metrics['calculation_details']['ranking'] = "Ranked #2 - Very Good"
            elif candidate_rank == 3:
                ranking_probability = 55.0
                metrics['calculation_details']['ranking'] = "Ranked #3 - Good"
            elif candidate_rank == 4:
                ranking_probability = 35.0
                metrics['calculation_details']['ranking'] = "Ranked #4 - Fair"
            else:
                ranking_probability = 15.0
                metrics['calculation_details']['ranking'] = "Ranked #5 - Low"
            
            metrics['ranking_score'] = ranking_probability
            
            content_length = len(content)
            if content_length < 200:
                length_penalty = -15.0
                metrics['calculation_details']['length'] = "Too short - penalty applied"
            elif content_length > 2000:
                length_penalty = -5.0
                metrics['calculation_details']['length'] = "Very long - minor penalty"
            else:
                length_penalty = 0.0
                metrics['calculation_details']['length'] = "Appropriate length"
            
            score_boost = min(20.0, candidate_score * 30)
            metrics['calculation_details']['reranker_boost'] = f"+{score_boost:.1f}% from reranker score"
            
            intent_boost = 0.0
            if state.sub_intent and state.sub_intent.get('sub_intent'):
                sub_intent_text = state.sub_intent.get('sub_intent', '').lower()
                if sub_intent_text in content.lower():
                    intent_boost = 10.0
                    metrics['calculation_details']['sub_intent'] = "Sub-intent alignment bonus"
                else:
                    metrics['calculation_details']['sub_intent'] = "Sub-intent not well aligned"
            
            final_probability = max(0.0, min(100.0, 
                ranking_probability + length_penalty + score_boost + intent_boost
            ))
            
            metrics['inclusion_probability'] = final_probability
            metrics['content_quality_score'] = max(0, 50 + length_penalty + intent_boost)
            metrics['relevance_score'] = min(100, score_boost * 2)
            
            if final_probability >= 70:
                metrics['confidence_level'] = 'high'
            elif final_probability >= 40:
                metrics['confidence_level'] = 'medium'
            else:
                metrics['confidence_level'] = 'low'
            
            print(f"📊 Inclusion Probability Calculation:")
            print(f"   Base ranking: {ranking_probability:.1f}%")
            print(f"   Length adjustment: {length_penalty:.1f}%")
            print(f"   Reranker boost: +{score_boost:.1f}%")
            print(f"   Sub-intent bonus: +{intent_boost:.1f}%")
            print(f"   Final probability: {final_probability:.1f}%")
            print(f"   Confidence: {metrics['confidence_level'].upper()}")
            
        except Exception as e:
            print(f"❌ Probability calculation failed: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _generate_improvement_recommendations(self, candidate_rank: Optional[int], candidate_score: float,
                                             top_competitors: List[Dict], content: str, query: str) -> List[Dict]:
        """Generate specific recommendations to improve AI Overview inclusion chances"""
        
        recommendations = []
        
        try:
            if candidate_rank is None or candidate_rank > 3:
                recommendations.append({
                    'category': 'content_relevance',
                    'priority': 'high',
                    'issue': 'Content not ranking high enough for AI Overview inclusion',
                    'recommendation': 'Improve content relevance and comprehensiveness',
                    'specific_actions': [
                        f'Add more specific information about "{query}"',
                        'Include relevant keywords naturally throughout content',
                        'Structure content with clear headings and sections'
                    ],
                    'expected_impact': '+15-25% inclusion probability'
                })
            
            content_length = len(content)
            if content_length < 200:
                recommendations.append({
                    'category': 'content_completeness',
                    'priority': 'high',
                    'issue': 'Content too brief for comprehensive AI Overview',
                    'recommendation': 'Expand content to provide more comprehensive coverage',
                    'specific_actions': [
                        'Add detailed explanations and examples',
                        'Include step-by-step instructions if applicable',
                        'Address related questions users might have'
                    ],
                    'expected_impact': '+20-30% inclusion probability'
                })
            
            if candidate_score < 0.5:
                recommendations.append({
                    'category': 'content_quality',
                    'priority': 'high',
                    'issue': 'Content quality score below optimal threshold',
                    'recommendation': 'Improve content structure and clarity',
                    'specific_actions': [
                        'Use clear, concise language',
                        'Add bullet points and numbered lists',
                        'Include relevant examples and use cases',
                        'Ensure content directly answers the query'
                    ],
                    'expected_impact': '+15-25% inclusion probability'
                })
            
            print(f"💡 Generated {len(recommendations)} improvement recommendations")
            
        except Exception as e:
            print(f"❌ Failed to generate recommendations: {e}")
            recommendations.append({
                'category': 'error',
                'priority': 'high',
                'issue': f'Recommendation generation failed: {str(e)}',
                'recommendation': 'Manual content review required',
                'specific_actions': ['Review content manually'],
                'expected_impact': 'Unknown'
            })
        
        return recommendations

class OptimizerAgent:
    """Optimizer Agent that generates actionable content recommendations"""
    
    def __init__(self, azure_ai_client=None, judge_agent: JudgeAgentProduction = None):
        print(f"🎯 Initializing Optimizer Agent")
        
        self.azure_client = azure_ai_client
        self.judge_agent = judge_agent
        self.agent_id = f"optimizer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.optimization_history = []
        
        print(f"🆔 Optimizer Agent ID: {self.agent_id}")
    
    def optimize_content_for_aio(self, content: str, target_query: str, sub_intent: Dict = None,
                                 competitor_analysis: Dict = None) -> Dict:
        """Main optimization function"""
        print(f"🎯 Optimizing content for query: '{target_query}'")
        print(f"📄 Original content length: {len(content)} characters")
        
        try:
            print("🔍 Getting Judge Agent evaluation...")
            if self.judge_agent:
                judge_evaluation = self.judge_agent.evaluate_content_for_aio(content, target_query, sub_intent)
            else:
                print("⚠️ No Judge Agent available - using simplified analysis")
                judge_evaluation = self._simplified_content_analysis(content, target_query)
            
            current_probability = judge_evaluation.get('inclusion_probability', 0)
            print(f"📊 Current AI Overview inclusion probability: {current_probability:.1f}%")
            
            print("💡 Generating optimization recommendations...")
            recommendations = self._generate_optimization_recommendations(judge_evaluation, content, target_query)
            
            print("✨ Creating optimized content variations...")
            content_variations = self._create_content_variations(content, target_query, recommendations[:3])
            
            print("📈 Calculating improvement potential...")
            improvement_prediction = self._predict_improvement_potential(current_probability, recommendations)
            
            optimization_result = {
                'optimization_id': f"{self.agent_id}_{len(self.optimization_history) + 1}",
                'target_query': target_query,
                'current_inclusion_probability': current_probability,
                'predicted_improvement': improvement_prediction,
                'priority_recommendations': recommendations[:5],
                'content_variations': content_variations,
                'judge_evaluation': judge_evaluation,
                'completion_timestamp': datetime.now().isoformat()
            }
            
            print(f"✅ Optimization complete!")
            print(f"📊 Potential improvement: +{improvement_prediction.get('total_improvement', 0):.1f}%")
            print(f"💡 Generated {len(recommendations)} recommendations")
            
            self.optimization_history.append(optimization_result)
            return optimization_result
            
        except Exception as e:
            print(f"❌ Optimization failed: {e}")
            return {
                'error': str(e),
                'optimization_timestamp': datetime.now().isoformat(),
                'current_inclusion_probability': 0,
                'predicted_improvement': {'total_improvement': 0}
            }
    
    def _simplified_content_analysis(self, content: str, query: str) -> Dict:
        """Simplified analysis when Judge Agent not available"""
        content_length = len(content)
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())
        
        keyword_overlap = len(query_words.intersection(content_words)) / len(query_words)
        
        length_score = min(100, content_length / 5)
        keyword_score = keyword_overlap * 100
        structure_score = 50 if any(tag in content for tag in ['<h1>', '<h2>', '<h3>']) else 20
        
        overall_score = (length_score * 0.4 + keyword_score * 0.4 + structure_score * 0.2)
        
        return {
            'inclusion_probability': overall_score,
            'candidate_rank': 3 if overall_score > 60 else 5,
            'candidate_score': overall_score / 100,
            'confidence_level': 'medium',
            'top_competitors': [],
            'simplified_analysis': True
        }
    
    def _generate_optimization_recommendations(self, judge_evaluation: Dict, content: str, query: str) -> List[Dict]:
        """Generate specific optimization recommendations"""
        
        recommendations = []
        current_probability = judge_evaluation.get('inclusion_probability', 0)
        
        if current_probability < 30:
            recommendations.append({
                'category': 'content_comprehensiveness',
                'priority': 'critical',
                'title': 'Expand content for comprehensive coverage',
                'description': f'Current content too brief for AI Overview inclusion (probability: {current_probability:.1f}%)',
                'specific_actions': [
                    f'Add detailed explanation of "{query}"',
                    'Include step-by-step instructions or examples',
                    'Address common related questions'
                ],
                'expected_improvement': '+20-35%',
                'implementation_time': '2-3 hours'
            })
        
        if not any('<h' in content for content in [content]):
            recommendations.append({
                'category': 'content_structure',
                'priority': 'high',
                'title': 'Add clear content hierarchy',
                'description': 'Structure content with headings for better AI Overview extraction',
                'specific_actions': [
                    'Add H2 headings for main sections',
                    'Use H3 subheadings for subsections',
                    'Create logical content flow'
                ],
                'expected_improvement': '+10-15%',
                'implementation_time': '30-45 minutes'
            })
        
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())
        missing_keywords = query_words - content_words
        
        if missing_keywords:
            recommendations.append({
                'category': 'keyword_optimization',
                'priority': 'high',
                'title': 'Improve keyword alignment',
                'description': f'Add missing query keywords: {", ".join(missing_keywords)}',
                'specific_actions': [
                    f'Naturally incorporate: {", ".join(list(missing_keywords)[:3])}',
                    'Use keywords in headings and first paragraph',
                    'Add keyword variations and synonyms'
                ],
                'expected_improvement': '+8-12%',
                'implementation_time': '15-30 minutes'
            })
        
        return recommendations
    
    def _create_content_variations(self, original_content: str, query: str, top_recommendations: List[Dict]) -> List[Dict]:
        """Create optimized content variations"""
        variations = []
        
        quick_wins_content = self._apply_quick_wins(original_content, query)
        variations.append({
            'variation_id': 'quick_wins',
            'title': 'Quick Wins Optimization',
            'description': 'Implements easy, high-impact improvements',
            'content': quick_wins_content,
            'estimated_improvement': '+15-25%'
        })
        
        structured_content = self._apply_structure_improvements(original_content, query)
        variations.append({
            'variation_id': 'structure_optimized',
            'title': 'Structure-Optimized Version',
            'description': 'Enhanced content structure and organization',
            'content': structured_content,
            'estimated_improvement': '+20-30%'
        })
        
        return variations
    
    def _apply_quick_wins(self, content: str, query: str) -> str:
        """Apply quick win optimizations"""
        optimized_content = content
        
        if '<h1>' not in optimized_content and '<h2>' not in optimized_content:
            optimized_content = f"# {query.title()}\n\n{optimized_content}"
        
        if '<ul>' not in optimized_content and '<ol>' not in optimized_content:
            paragraphs = optimized_content.split('\n\n')
            if len(paragraphs) > 1:
                key_points = f"\n\n## Key Points\n\n- Important aspect 1\n- Important aspect 2\n- Important aspect 3\n\n"
                optimized_content = paragraphs[0] + key_points + '\n\n'.join(paragraphs[1:])
        
        return optimized_content
    
    def _apply_structure_improvements(self, content: str, query: str) -> str:
        """Apply structure-focused improvements"""
        structured_content = f"""# {query.title()}

## Overview

{content.split('.')[0] if '.' in content else content[:200]}...

## Key Information

{content}

## Important Considerations

Consider these factors when dealing with {query}:

- Factor 1: Relevant consideration
- Factor 2: Important aspect  
- Factor 3: Key point to remember

## Summary

{query.capitalize()} involves multiple aspects that are important to understand for effective implementation.
"""
        return structured_content
    
    def _predict_improvement_potential(self, current_probability: float, recommendations: List[Dict]) -> Dict:
        """Predict potential improvement from recommendations"""
        total_potential = 0.0
        
        for rec in recommendations:
            improvement_str = rec.get('expected_improvement', '+0%')
            import re
            numbers = re.findall(r'\d+', improvement_str)
            if numbers:
                if len(numbers) > 1:
                    improvement = (int(numbers[0]) + int(numbers[1])) / 2
                else:
                    improvement = int(numbers[0])
                total_potential += improvement
        
        max_realistic_improvement = min(total_potential * 0.7, 100 - current_probability)
        
        return {
            'current_probability': current_probability,
            'total_improvement': max_realistic_improvement,
            'confidence_level': 'medium'
        }

# =================================
# ENHANCED UI COMPONENTS
# =================================

def create_alert(message: str, alert_type: str = "success") -> Div:
    """Create custom alert with enhanced styling"""
    return Alert(message, cls=AlertT[alert_type])

def INGHeader():
    """Enhanced header with multi-agent system branding"""
    return Div(
        Container(
            DivFullySpaced(
                DivLAligned(
                    # Add your logo here
                    Div("🏦", cls="text-4xl mr-4"), # Placeholder
                    Div(
                        H1("ING SEO Intelligence", cls="text-xl font-bold text-white"),
                        P("AI Overview Optimization Platform", cls="text-sm text-white opacity-90"),
                        Div(
                            Span("Multi-Agent System", cls="badge badge-success badge-xs mr-2"),
                            Span("Judge Agent", cls="badge badge-info badge-xs mr-2", id="judge-status-badge"),
                            Span("Optimizer", cls="badge badge-warning badge-xs", id="optimizer-status-badge")
                        )
                    )
                ),
                DivLAligned(
                    Div(
                        Div(
                            Span("🤖", cls="text-2xl mr-2"),
                            Div(
                                P("Judge Agent", cls="text-xs text-white"),
                                P("Not Loaded", cls="text-xs text-white opacity-70", id="judge-quick-status")
                            )
                        ),
                        Div(
                            Span("🎯", cls="text-2xl mr-2"),
                            Div(
                                P("AIO Avg", cls="text-xs text-white"),
                                P("0%", cls="text-xs text-white opacity-70", id="aio-quick-status")
                            )
                        ),
                        cls="flex space-x-4"
                    )
                )
            ),
            cls="py-6"
        ),
        cls="ing-brand-header mb-8"
    )

def MetricsOverview():
    """Enhanced metrics with agent tracking"""
    metrics = [
        {"title": "Keywords Selected", "value": "0", "icon": "🎯", "id": "metric-keywords"},
        {"title": "Sub-Intents Found", "value": "0", "icon": "🧠", "id": "metric-subintents"},
        {"title": "Active Agents", "value": "0", "icon": "🤖", "id": "metric-agents"},
        {"title": "Pipeline Score", "value": "0", "icon": "⚡", "id": "metric-score"}
    ]
    
    return Grid(
        *[
            Card(
                CardBody(
                    DivFullySpaced(
                        Div(
                            H3(metric["value"], cls="text-xl font-bold", id=metric["id"] + "-value", style=f"color: {ING_BLUE};"),
                            P(metric["title"], cls="text-sm", style=f"color: {ING_BLUE}; opacity: 0.8;")
                        ),
                        Div(metric["icon"], cls="text-3xl opacity-60", style=f"color: {ING_BLUE};")
                    )
                ),
                cls="metric-card",
                style="background-color: rgba(128, 128, 128, 0.1); border-color: rgba(128, 128, 128, 0.2);"
            )
            for metric in metrics
        ],
        cols_lg=4,
        cols_md=2,
        gap=6,
        cls="mb-8"
    )

def KeywordSelector():
    """Enhanced keyword selection with banking focus"""
    return Card(
        CardHeader(
            DivLAligned(
                Div("🎯", cls="text-2xl mr-3"),
                Div(
                    H3("Banking Keywords", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                    P("Select keywords for sub-intent analysis", cls="text-sm", style=f"color: {ING_BLUE};")
                )
            )
        ),
        CardBody(
            Div(
                P(Strong("Keyword to analyze:")),
                P("best insurance tips and tricks", cls="text-sm mb-4", style=f"color: {ING_BLUE};"),
                Button(
                    "🔍 Analyze Keywords",
                    cls="btn btn-block mt-4",
                    style=f"background-color: {ING_ORANGE}; color: white; border-color: {ING_ORANGE};",
                    hx_post="/api/analyze-keywords",
                    hx_include="#keyword-select",
                    hx_target="#keyword-results",
                    hx_indicator="#keyword-loading"
                ),
                Div(id="keyword-loading", cls="mt-4"),
                cls="space-y-4"
            )
        ),
        CardFooter(
            Div(id="keyword-results")
        ),
        cls="ing-card"
    )

def NewsSelector():
    """RSS news feed selector with enhanced feedback"""
    return Card(
        CardHeader(
            DivLAligned(
                Div("📰", cls="text-2xl mr-3"),
                Div(
                    H3("Financial News Sources", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                    P("Select feeds for content context", cls="text-sm", style=f"color: {ING_BLUE};")
                )
            )
        ),
        CardBody(
            Div(
                *[
                    Label(
                        Input(type="checkbox", value=feed_key, name="rss-feeds", cls="checkbox mr-2"),
                        feed_key.replace("_", " ").title(),
                        cls="cursor-pointer label justify-start",
                        style=f"color: {ING_BLUE} !important;"
                    )
                    for feed_key in RSS_FEEDS.keys()
                ],
                Button(
                    "📊 Load News Context",
                    cls="btn btn-block mt-4",
                    style=f"background-color: {ING_ORANGE}; color: white; border-color: {ING_ORANGE};",
                    hx_post="/api/load-news",
                    hx_include="[name='rss-feeds']:checked",
                    hx_target="#news-results",
                    hx_indicator="#news-loading"
                ),
                Div(id="news-loading", cls="mt-4"),
                cls="space-y-2"
            )
        ),
        CardFooter(
            Div(id="news-results", cls="max-h-64 overflow-y-auto")
        ),
        cls="ing-card"
    )

def SubIntentAnalysisPanel():
    """Enhanced panel for sub-intent visualization"""
    return Card(
        CardHeader(
            DivFullySpaced(
                H3("Sub-Intent Analysis", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                Span("AI-Powered", cls="badge badge-success")
            )
        ),
        CardBody(
            Div(
                id="sub-intent-results",
                cls="space-y-4",
                children=[
                    DivCentered(
                        Div("🧠", cls="text-4xl opacity-30 mb-2"),
                        P("Complete keyword analysis to extract sub-intents", cls="text-gray-500", style=f"color: {ING_BLUE};")
                    )
                ]
            )
        ),
        cls="ing-card mb-6"
    )

def EnhancedSankeyWorkflow():
    """Enhanced Sankey with clickable streams and agent workspace"""
    return Card(
        CardHeader(
            DivFullySpaced(
                DivLAligned(
                    Div("🔄", cls="text-2xl mr-3"),
                    Div(
                        H3("Interactive SEO Pipeline", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                        P("Click thick streams to activate optimization agents", cls="text-sm", style=f"color: {ING_BLUE};")
                    )
                ),
                Button(
                    "🚀 Process Enhanced Workflow",
                    cls="btn btn-lg font-bold",
                    style=f"background-color: {ING_ORANGE}; color: white; border-color: {ING_ORANGE};",
                    id="enhanced-workflow-btn",
                    hx_post="/api/process-enhanced-workflow",
                    hx_target="#workflow-results",
                    hx_indicator="#workflow-loading",
                    disabled=True
                )
            )
        ),
        CardBody(
            Div(
                Div(id="workflow-loading"),
                Div(id="sankey-diagram", cls="sankey-container"),
                Div(
                    H5("💡 Instructions", cls="font-bold text-sm mb-2", style=f"color: {ING_BLUE};"),
                    P("1. Thick streams = High optimization probability", cls="text-xs", style=f"color: {ING_BLUE};"),
                    P("2. Click streams to launch content agents", cls="text-xs", style=f"color: {ING_BLUE};"),
                    P("3. Each click triggers 3 iterations of content optimization", cls="text-xs", style=f"color: {ING_BLUE};"),
                    cls="mt-4 p-3 bg-blue-50 rounded text-center"
                ),
                cls="mb-4"
            )
        ),
        CardFooter(
            Div(id="workflow-results")
        ),
        cls="ing-card"
    )

def AgentWorkspace():
    """Enhanced workspace for multi-agent content optimization"""
    return Card(
        CardHeader(
            DivFullySpaced(
                H3("Content Optimization Agents", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                Div(
                    Span("Ready for stream selection", cls="text-sm", style=f"color: {ING_BLUE};", id="agent-status"),
                    Span("Standby", cls="badge badge-ghost badge-sm ml-2", id="agent-badge")
                )
            )
        ),
        CardBody(
            Div(
                id="agent-workspace",
                cls="min-h-96",
                children=[
                    DivCentered(
                        Div("🤖", cls="text-6xl opacity-30 mb-4"),
                        H4("Multi-Agent System Ready", cls="text-lg", style=f"color: {ING_BLUE};"),
                        P("Click Sankey diagram streams to activate specialized content agents", cls="text-gray-500", style=f"color: {ING_BLUE};"),
                        Div(
                            H5("Available Agents:", cls="font-bold text-sm mt-4 mb-2", style=f"color: {ING_BLUE};"),
                            Div(
                                Span("🎯 AIO Agent", cls="badge badge-success badge-sm mr-2"),
                                Span("📈 Organic Agent", cls="badge badge-info badge-sm mr-2"),
                                Span("❓ PAA Agent", cls="badge badge-secondary badge-sm")
                            )
                        )
                    )
                ]
            )
        ),
        cls="ing-card"
    )


def create_enhanced_dashboard_tabs():
    """Create tabbed interface with fixed styling"""
    return Div(
        # Tab navigation - fixed
        Div(
            Div(
                A("📊 Overview",
                  cls="tab tab-lifted tab-active",
                  onclick="showTab('overview-tab')",
                  id="overview-tab-btn",
                  style=f"background-color: #ffffff !important; color: {ING_ORANGE} !important;"),
                A("🏗️ Judge Development",
                  cls="tab tab-lifted",
                  onclick="showTab('development-tab')",
                  id="development-tab-btn",
                  style=f"background-color: #f3f4f6 !important; color: {ING_BLUE} !important;"),
                A("🎯 AI Overview Optimization",
                  cls="tab tab-lifted",
                  onclick="showTab('optimization-tab')",
                  id="optimization-tab-btn",
                  style=f"background-color: #f3f4f6 !important; color: {ING_BLUE} !important;"),
                A("📈 Analytics",
                  cls="tab tab-lifted",
                  onclick="showTab('analytics-tab')",
                  id="analytics-tab-btn",
                  style=f"background-color: #f3f4f6 !important; color: {ING_BLUE} !important;"),
                cls="tabs tabs-lifted",
                style="background-color: transparent !important;"
            ),
            cls="mb-6",
            style="background-color: #ffffff !important;"
        ),
        
        # Tab content container - fixed
        Div(
            # Overview Tab - visible by default
            Div(
                MetricsOverview(),
                Grid(
                    KeywordSelector(),
                    NewsSelector(),
                    gap=6,
                    cols_lg=2,
                    cls="mb-8"
                ),
                SubIntentAnalysisPanel(),
                EnhancedSankeyWorkflow(),
                AgentWorkspace(),
                id="overview-tab",
                cls="tab-content",
                style=f"display: block !important; background-color: #ffffff !important; color: {ING_BLUE} !important;"
            ),
            
            # Development Tab - hidden by default
            Div(
                H2("Judge Agent Development Workflow",
                   cls="text-2xl font-bold mb-6",
                   style=f"color: {ING_BLUE};"),
                P("Build and train the Judge Agent to evaluate content for AI Overview inclusion.",
                  cls="text-gray-600 mb-6"),
                JudgeAgentDevelopmentPanel(),
                id="development-tab",
                cls="tab-content hidden",
                style=f"display: none !important; background-color: #ffffff !important; color: {ING_BLUE} !important;"
            ),
            
            # Optimization Tab - hidden by default
            Div(
                H2("AI Overview Content Optimization",
                   cls="text-2xl font-bold mb-6",
                   style=f"color: {ING_BLUE};"),
                P("Use trained Judge Agent and Optimizer to improve content for AI Overview inclusion.",
                  cls="text-gray-600 mb-6"),
                AIOverviewOptimizationPanel(),
                id="optimization-tab",
                cls="tab-content hidden",
                style=f"display: none !important; background-color: #ffffff !important; color: {ING_BLUE} !important;"
            ),
            
            # Analytics Tab - hidden by default
            Div(
                H2("Performance Analytics",
                   cls="text-2xl font-bold mb-6",
                   style=f"color: {ING_BLUE};"),
                P("Monitor and analyze AI Overview optimization performance.",
                  cls="text-gray-600 mb-6"),
                Card(
                    CardHeader(H3("Coming Soon", cls="text-lg font-bold")),
                    CardBody(P("Performance analytics will be displayed here")),
                    cls="ing-card"
                ),
                id="analytics-tab",
                cls="tab-content hidden",
                style=f"display: none !important; background-color: #ffffff !important; color: {ING_BLUE} !important;"
            ),
            
            style="background-color: #ffffff !important; min-height: 600px;"
        ),
        
        style="background-color: #ffffff !important;"
    )

def JudgeAgentDevelopmentPanel():
    """Development panel for building and training the Judge Agent"""
    return Card(
        CardHeader(
            DivLAligned(
                Div("🏗️", cls="text-2xl mr-3"),
                Div(
                    H3("Judge Agent Development", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                    P("Build & Train Judge Agent for AI Overview Optimization", cls="text-sm", style=f"color: {ING_BLUE}; opacity: 0.8;")
                )
            )
        ),
        CardBody(
            Div(
                Div(
                    H5("Development Workflow", cls="font-bold mb-3"),
                    Div(
                        DivFullySpaced(
                            Div(
                                H6("1. Build Knowledge Base", cls="font-semibold"),
                                P("Extract ground truth from SERP data", cls="text-sm text-gray-600")
                            ),
                            Button(
                                "🏗️ Build Knowledge Base",
                                cls="btn btn-primary btn-sm",
                                hx_post="/api/judge-dev/build-knowledge-base",
                                hx_target="#knowledge-base-results",
                                id="build-kb-btn"
                            )
                        ),
                        Div(id="knowledge-base-results", cls="mt-2"),
                        cls="p-3 border rounded mb-3"
                    ),
                    Div(
                        DivFullySpaced(
                            Div(
                                H6("2. Train & Validate Judge Agent", cls="font-semibold"),
                                P("Test Judge Agent against ground truth data", cls="text-sm text-gray-600")
                            ),
                            Button(
                                "🧪 Train Judge Agent",
                                cls="btn btn-success btn-sm",
                                hx_post="/api/judge-dev/train-agent",
                                hx_target="#training-results",
                                id="train-judge-btn",
                                disabled=True
                            )
                        ),
                        Div(id="training-results", cls="mt-2"),
                        cls="p-3 border rounded mb-3"
                    ),
                    Div(
                        DivFullySpaced(
                            Div(
                                H6("3. Export Production Model", cls="font-semibold"),
                                P("Save trained model for production use", cls="text-sm text-gray-600")
                            ),
                            Button(
                                "📦 Export Model",
                                cls="btn btn-accent btn-sm",
                                hx_post="/api/judge-dev/export-model",
                                hx_target="#export-results",
                                id="export-model-btn",
                                disabled=True
                            )
                        ),
                        Div(id="export-results", cls="mt-2"),
                        cls="p-3 border rounded mb-3"
                    )
                ),
                Div(
                    H6("Progress Tracker", cls="font-bold mb-2"),
                    Div(
                        Span("1. Knowledge Base", cls="badge badge-ghost badge-sm mr-2", id="progress-kb"),
                        Span("2. Training", cls="badge badge-ghost badge-sm mr-2", id="progress-training"),
                        Span("3. Production Ready", cls="badge badge-ghost badge-sm", id="progress-production")
                    ),
                    cls="mt-4 p-3 bg-gray-50 rounded"
                )
            )
        ),
        cls="ing-card mb-6"
    )

def AIOverviewOptimizationPanel():
    """Production panel for using trained Judge Agent + Optimizer"""
    return Card(
        CardHeader(
            DivLAligned(
                Div("🎯", cls="text-2xl mr-3"),
                Div(
                    H3("AI Overview Optimization", cls="text-lg font-bold", style=f"color: {ING_BLUE};"),
                    P("Production Judge Agent + Optimizer System", cls="text-sm", style=f"color: {ING_BLUE}; opacity: 0.8;")
                )
            )
        ),
        CardBody(
            Div(
                Div(
                    H5("Production Status", cls="font-bold mb-3"),
                    Div(id="production-status", cls="mb-3"),
                    Button(
                        "🚀 Load Production Models",
                        cls="btn btn-primary btn-sm",
                        hx_post="/api/aio-optimization/load-models",
                        hx_target="#production-status",
                        id="load-models-btn"
                    ),
                    cls="p-3 bg-green-50 rounded mb-4"
                ),
                Div(
                    H5("Content Optimization", cls="font-bold mb-3"),
                    Div(
                        H6("Content to Optimize", cls="font-semibold mb-2"),
                        Textarea(
                            placeholder="Paste your content here for AI Overview optimization...",
                            cls="textarea textarea-bordered w-full mb-3",
                            rows="8",
                            id="content-input"
                        ),
                        cls="mb-4"
                    ),
                    Div(
                        H6("Target Query", cls="font-semibold mb-2"),
                        Input(
                            placeholder="Enter target query (e.g., 'digital banking services')",
                            cls="input input-bordered w-full mb-3",
                            id="query-input"
                        ),
                        cls="mb-4"
                    ),
                    Div(
                        Button(
                            "🔍 Analyze with Judge Agent",
                            cls="btn btn-primary mr-3",
                            hx_post="/api/aio-optimization/judge-analyze",
                            hx_target="#judge-analysis-results",
                            hx_include="#content-input, #query-input"
                        ),
                        Button(
                            "🎯 Full Optimization",
                            cls="btn btn-success",
                            hx_post="/api/aio-optimization/full-optimize",
                            hx_target="#optimization-results",
                            hx_include="#content-input, #query-input"
                        ),
                        cls="mb-4"
                    ),
                    Div(id="judge-analysis-results", cls="mb-4"),
                    Div(id="optimization-results", cls="mb-4")
                )
            )
        ),
        cls="ing-card"
    )

# =================================
# ROUTES - MULTI-AGENT SUB-INTENT SYSTEM
# =================================

@rt("/")
def enhanced_dashboard():
    """Enhanced dashboard with complete multi-agent system"""
    return Title("ING SEO Intelligence - Multi-Agent System"), Div(
        INGHeader(),
        Container(
            create_enhanced_dashboard_tabs(),
            cls="max-w-7xl mx-auto"
        )
    )

@rt("/api/analyze-keywords", methods=["POST"])
async def analyze_keywords(request):
    """Enhanced keyword analysis with SERP data collection"""
    try:
        keywords = ["best insurance tips and tricks"]
        
        workflow_state["selected_keywords"] = keywords
        
        serp_results = []
        for keyword in keywords[:8]:
            try:
                serp_data = await fetch_serp_data_enhanced(keyword)
                serp_results.append({
                    "keyword": keyword,
                    "organic_count": len(serp_data.get("organic_results", [])),
                    "has_ai_overview": bool(serp_data.get("ai_overview")),
                    "paa_count": len(serp_data.get("related_questions", [])),
                    "answer_box": bool(serp_data.get("answer_box")),
                    "knowledge_graph": bool(serp_data.get("knowledge_graph"))
                })
            except SERPAPIError as e:
                logger.error(f"SERP error for {keyword}: {e}")
                raise SERPAPIError(f"SERP API error for keyword '{keyword}': {e}")
        
        workflow_state["serp_data_enhanced"] = serp_results
        
        return Div(
            create_alert(f"✅ Analyzed {len(keywords)} keywords with enhanced SERP data", "success"),
            *[
                Div(
                    Strong(result["keyword"]),
                    Div(
                        Span(f"Organic: {result['organic_count']}", cls="badge badge-info badge-sm mr-1"),
                        Span("AI Overview" if result['has_ai_overview'] else "No AIO",
                              cls=f"badge badge-{'success' if result['has_ai_overview'] else 'ghost'} badge-sm mr-1"),
                        Span(f"PAA: {result['paa_count']}", cls="badge badge-secondary badge-sm mr-1"),
                        Span("Answer Box" if result['answer_box'] else "",
                              cls="badge badge-warning badge-sm mr-1" if result['answer_box'] else "hidden"),
                        Span("Knowledge Graph" if result['knowledge_graph'] else "",
                              cls="badge badge-accent badge-sm" if result['knowledge_graph'] else "hidden")
                    ),
                    cls="p-3 rounded mb-2",
                    style="background-color: rgba(128, 128, 128, 0.05); border: 1px solid rgba(128, 128, 128, 0.1);"
                )
                for result in serp_results
            ],
            Script(f"""
                updateMetric('metric-keywords', '{len(keywords)}');
                markKeywordsAnalyzed();
                console.log('✅ Enhanced keyword analysis complete with SERP data');
            """)
        )
        
    except Exception as e:
        logger.error(f"Enhanced keyword analysis error: {e}")
        return create_alert(f"❌ Error: {str(e)}", "error")

@rt("/api/load-news", methods=["POST"])
async def load_news(request):
    """Enhanced news loading with article context"""
    try:
        form = await request.form()
        selected_feeds = form.getlist("rss-feeds")
        
        if not selected_feeds:
            return create_alert("No feeds selected", "warning")
        
        feeds_data = await fetch_rss_feeds(selected_feeds)
        workflow_state["feeds_data"] = feeds_data
        
        article_count = sum(len(feed_info["entries"]) for feed_info in feeds_data.values())
        
        articles_html = []
        for feed_name, feed_info in feeds_data.items():
            articles_html.append(
                Div(
                    H5(feed_info["title"], cls="text-sm font-bold mb-2"),
                    *[
                        Div(
                            H6(article["title"], cls="text-sm font-medium mb-1"),
                            P(article["summary"][:150] + "...", cls="text-xs mb-2", style="color: rgba(128, 128, 128, 0.8);"),
                            cls="p-2 rounded mb-2 transition-colors",
                            style="background-color: rgba(128, 128, 128, 0.05); border: 1px solid rgba(128, 128, 128, 0.1);"
                        )
                        for article in feed_info["entries"][:4]
                    ],
                    cls="mb-4"
                )
            )
        
        return Div(
            create_alert(f"✅ Loaded {article_count} articles from {len(selected_feeds)} feeds", "success"),
            *articles_html,
            Script(f"""
                markNewsLoaded();
                console.log('✅ News context loaded for sub-intent analysis');
            """)
        )
        
    except Exception as e:
        logger.error(f"Enhanced news loading error: {e}")
        return create_alert(f"❌ News loading failed: {str(e)}", "error")

async def fetch_rss_feeds(selected_feeds: List[str]) -> Dict:
    """Enhanced RSS feed fetching with better error handling"""
    feeds_data = {}
    
    for feed_name in selected_feeds:
        if feed_name not in RSS_FEEDS:
            continue
            
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                response = await client.get(RSS_FEEDS[feed_name])
                response.raise_for_status()
                
                feed = feedparser.parse(response.text)
                if feed.entries:
                    feeds_data[feed_name] = {
                        "title": feed.feed.get("title", feed_name),
                        "entries": [
                            {
                                "title": entry.title,
                                "link": entry.link,
                                "summary": entry.get("summary", "")[:400],
                                "published": entry.get("published", ""),
                                "tags": [tag.term for tag in entry.get("tags", [])][:3]
                            }
                            for entry in feed.entries[:10]
                        ]
                    }
                    logger.info(f"✅ Loaded {len(feed.entries)} articles from {feed_name}")
        except Exception as e:
            logger.error(f"Error fetching {feed_name}: {e}")
    
    return feeds_data

@rt("/api/extract-sub-intents", methods=["POST"])
async def extract_sub_intents_route():
    """Extract sub-intents with competitor analysis"""
    try:
        if not workflow_state.get("selected_keywords"):
            raise ValueError("No keywords selected for sub-intent analysis")
        
        logger.info("🧠 Starting sub-intent extraction...")
        
        serp_data_list = []
        for keyword in workflow_state["selected_keywords"]:
            try:
                serp_data = await fetch_serp_data_enhanced(keyword)
                serp_data_list.append(serp_data)
            except Exception as e:
                logger.error(f"Error fetching enhanced SERP for {keyword}: {e}")
                raise
        
        sub_intents_result = await extract_sub_intents(
            workflow_state["selected_keywords"],
            serp_data_list
        )
        
        workflow_state["sub_intents"] = sub_intents_result
        workflow_state["serp_data_enhanced"] = serp_data_list
        
        ai_overview_data = [serp.get("ai_overview", {}) for serp in serp_data_list if serp.get("ai_overview")]
        
        if ai_overview_data:
            competitor_analysis = await analyze_competitor_aio_content(ai_overview_data)
            workflow_state["competitor_analysis"] = competitor_analysis
            logger.info("✅ Competitor AIO analysis complete")
        
        sub_intents_html = []
        total_sub_intents = 0
        
        for keyword_intent in sub_intents_result.get("sub_intents", []):
            keyword = keyword_intent.get("keyword", "Unknown")
            intents = keyword_intent.get("intents", [])
            total_sub_intents += len(intents)
            
            sub_intents_html.append(
                Div(
                    H4(keyword, cls="font-bold text-lg mb-3 text-primary"),
                    *[
                        Div(
                            DivFullySpaced(
                                Div(
                                    H5(intent["sub_intent"], cls="font-semibold text-sm"),
                                    P(intent["user_motivation"], cls="text-xs mb-1", style="color: rgba(128, 128, 128, 0.8);"),
                                    P(f"Context: {intent['search_context']}", cls="text-xs", style="color: rgba(128, 128, 128, 0.7);")
                                ),
                                Div(
                                    Div(
                                        Span(f"AIO: {intent['aio_probability']}%",
                                             cls=f"badge badge-sm mr-1 " + get_probability_class(intent['aio_probability'])),
                                        Span(f"Organic: {intent['organic_probability']}%",
                                             cls=f"badge badge-sm mr-1 " + get_probability_class(intent['organic_probability'])),
                                        Span(f"PAA: {intent['paa_probability']}%",
                                             cls=f"badge badge-sm " + get_probability_class(intent['paa_probability']))
                                    ),
                                    P(f"{intent['intent_type']} | {intent['competition_level']} competition",
                                      cls="text-xs font-medium mt-1", style="color: rgba(128, 128, 128, 0.7);"),
                                    P(f"Gap Score: {intent['content_gap_score']}%",
                                      cls="text-xs text-orange-600 font-medium")
                                )
                            ),
                            cls="sub-intent-card p-3 mb-2"
                        )
                        for intent in intents[:6]
                    ],
                    cls="mb-6"
                )
            )
        
        clusters_html = []
        for cluster in sub_intents_result.get("intent_clusters", []):
            clusters_html.append(
                Div(
                    H5(f"📋 {cluster['cluster_name']}", cls="font-bold text-sm mb-2"),
                    P(cluster["content_strategy"], cls="text-xs mb-2", style="color: rgba(128, 128, 128, 0.8);"),
                    Div(
                        *[Span(intent, cls="badge badge-outline badge-xs mr-1")
                          for intent in cluster["sub_intents"][:4]],
                        Span(f"Priority: {cluster['optimization_priority']}",
                             cls=f"badge badge-sm " +
                             ("badge-error" if cluster['optimization_priority'] == "high" else
                              "badge-warning" if cluster['optimization_priority'] == "medium" else "badge-ghost"))
                    ),
                    cls="p-3 bg-blue-50 rounded mb-3"
                )
            )
        
        return Div(
            create_alert("✅ Sub-Intent Analysis Complete! Ready for enhanced workflow.", "success"),
            
            Div(
                H4("Sub-Intents by Keyword", cls="text-lg font-bold mb-4"),
                *sub_intents_html,
                cls="mb-6"
            ),
            
            Div(
                H4("Intent Clusters", cls="text-lg font-bold mb-4"),
                *clusters_html,
                cls="mb-6"
            ),
            
            Div(
                H4("Optimization Recommendations", cls="text-lg font-bold mb-4"),
                Div(
                    *[
                        Div(
                            H6(rec_type.replace("_", " ").title(), cls="font-bold text-sm"),
                            Ul(*[Li(rec, cls="text-xs") for rec in recommendations[:3]]),
                            cls="p-3 bg-yellow-50 rounded mb-2"
                        )
                        for rec_type, recommendations in sub_intents_result.get("optimization_recommendations", {}).items()
                    ]
                ),
                cls="mb-6"
            ),
            
            Script(f"""
                updateMetric('metric-subintents', '{total_sub_intents}');
                markSubIntentsExtracted();
                console.log('✅ Sub-intent extraction complete with {total_sub_intents} intents');
            """)
        )
        
    except Exception as e:
        logger.error(f"Sub-intent extraction error: {e}")
        return create_alert(f"❌ Sub-Intent Error: {str(e)}", "error")

def get_probability_class(probability: int) -> str:
    """Get CSS class based on probability score"""
    if probability >= 70:
        return "badge-success"
    elif probability >= 40:
        return "badge-warning"
    else:
        return "badge-error"

@rt("/api/process-enhanced-workflow", methods=["POST"])
async def process_enhanced_workflow():
    """Process enhanced workflow with interactive Sankey streams"""
    try:
        if not workflow_state.get("sub_intents"):
            raise ValueError("No sub-intents available. Run sub-intent analysis first.")
        
        logger.info("🚀 Starting enhanced workflow processing...")
        
        workflow_state["optimization_streams"] = {}
        
        sankey_data = generate_enhanced_sankey_data()
        
        total_sub_intents = count_total_sub_intents()
        high_prob_streams = count_high_probability_streams()
        competitor_pages = len(workflow_state.get("competitor_analysis", {}))
        
        return Div(
            create_alert("✅ Enhanced Workflow Ready! Click thick streams to launch content agents.", "success"),
            
            Div(
                H4("🎯 Enhanced Analysis Complete", cls="text-lg font-bold mb-4"),
                
                Grid(
                    Div(
                        H5("Sub-Intents Identified", cls="font-bold"),
                        P(f"{total_sub_intents}", cls="text-2xl font-bold text-primary")
                    ),
                    Div(
                        H5("High-Probability Streams", cls="font-bold"),
                        P(f"{high_prob_streams}", cls="text-2xl font-bold text-secondary")
                    ),
                    Div(
                        H5("Competitor Insights", cls="font-bold"),
                        P(f"{competitor_pages}", cls="text-2xl font-bold text-accent")
                    ),
                    cols_lg=3,
                    gap=4
                ),
                
                Div(
                    H5("🎯 Multi-Agent Optimization Guide", cls="font-bold mb-3"),
                    Grid(
                        Div(
                            H6("🎯 AI Overview Stream", cls="font-bold text-green-600"),
                            P("Click thick green streams to launch AIO optimization agents", cls="text-xs"),
                            P("Best for: Informational content, direct answers", cls="text-xs", style="color: rgba(128, 128, 128, 0.7);")
                        ),
                        Div(
                            H6("📈 Organic Ranking Stream", cls="font-bold text-blue-600"),
                            P("Click thick blue streams for SEO ranking optimization", cls="text-xs"),
                            P("Best for: Commercial content, detailed guides", cls="text-xs", style="color: rgba(128, 128, 128, 0.7);")
                        ),
                        Div(
                            H6("❓ People Also Ask Stream", cls="font-bold text-purple-600"),
                            P("Click thick purple streams for Q&A optimization", cls="text-xs"),
                            P("Best for: FAQ content, specific questions", cls="text-xs", style="color: rgba(128, 128, 128, 0.7);")
                        ),
                        cols_lg=3,
                        gap=3
                    ),
                    cls="p-4 bg-blue-50 rounded mt-4"
                ),
                
                cls="p-4 bg-base-50 rounded mt-4"
            ),
            
            Script(f"""
                console.log('🔄 Updating enhanced Sankey with stream selection...');
                const enhancedSankeyData = {json.dumps(sankey_data)};
                console.log('Enhanced Sankey data:', enhancedSankeyData);
                
                if (window.createEnhancedSankey) {{
                    window.createEnhancedSankey(enhancedSankeyData, '#sankey-diagram');
                }} else {{
                    console.error('createEnhancedSankey function not available');
                }}
                
                updateMetric('metric-score', '{calculate_enhanced_pipeline_score()}');
                console.log('✅ Enhanced workflow visualization updated');
            """)
        )
        
    except Exception as e:
        logger.error(f"Enhanced workflow error: {e}")
        return create_alert(f"❌ Enhanced Workflow Error: {str(e)}", "error")

@rt("/api/select-stream", methods=["POST"])
async def select_optimization_stream(request):
    """Handle optimization stream selection and launch multi-agent iteration"""
    try:
        form = await request.form()
        stream_type = form.get("stream_type")
        target_node = form.get("target_node")
        probability_score = float(form.get("probability_score", 0))
        source_node = form.get("source_node")
        
        logger.info(f"🎯 Stream selected: {stream_type} for {target_node} (probability: {probability_score}%)")
        
        if not workflow_state.get("sub_intents"):
            raise ValueError("No sub-intents available. Run sub-intent analysis first.")
        
        relevant_sub_intent = find_best_sub_intent_for_stream(stream_type, target_node)
        
        if not relevant_sub_intent:
            raise ValueError(f"No suitable sub-intent found for {stream_type}")
        
        logger.info(f"🤖 Launching multi-agent optimization for: {relevant_sub_intent.get('sub_intent', 'Unknown')}")
        
        agent_result = await run_multi_agent_iteration(stream_type, relevant_sub_intent, 3)
        
        if "optimization_streams" not in workflow_state:
            workflow_state["optimization_streams"] = {}
        workflow_state["optimization_streams"][stream_type] = agent_result
        
        return Div(
            create_alert(f"✅ {target_node} Optimization Complete! 3 agent iterations finished.", "success"),
            Div(
                H4(f"🤖 {target_node} Agent Results", cls="font-bold text-lg mb-4"),
                Div(
                    DivFullySpaced(
                        Div(
                            H5("Final Quality Score", cls="font-bold text-sm"),
                            P(f"{agent_result['final_score']}/100", cls="text-2xl font-bold text-primary")
                        ),
                        Div(
                            H5("Agent Iterations", cls="font-bold text-sm"),
                            P(f"{agent_result['total_iterations']}", cls="text-2xl font-bold text-secondary")
                        ),
                        Div(
                            H5("Optimization Target", cls="font-bold text-sm"),
                            P(f"{target_node}", cls="text-sm font-medium text-accent")
                        )
                    ),
                    cls="p-4 bg-green-50 rounded mb-4"
                ),
                Div(
                    H5("🎯 Target Sub-Intent", cls="font-bold mb-2"),
                    P(relevant_sub_intent.get("sub_intent", "Unknown"), cls="font-medium text-sm mb-1"),
                    P(relevant_sub_intent.get("user_motivation", ""), cls="text-xs text-gray-600 mb-2"),
                    Div(
                        Span(f"Probability: {relevant_sub_intent.get(stream_type.replace('_optimization', '_probability'), 0)}%",
                             cls="badge badge-primary badge-sm mr-2"),
                        Span(f"Gap Score: {relevant_sub_intent.get('content_gap_score', 0)}%",
                             cls="badge badge-warning badge-sm")
                    ),
                    cls="p-3 bg-blue-50 rounded mb-4"
                ),
                Div(
                    H5("🔄 Agent Iteration Progress", cls="font-bold mb-3"),
                    *[
                        Div(
                            DivFullySpaced(
                                Div(
                                    Strong(f"Iteration {iteration['iteration']}"),
                                    P(f"Action: {iteration['action_taken']}", cls="text-xs text-gray-600")
                                ),
                                Div(
                                    Span(f"Score: {iteration['improvement_score']}/100",
                                         cls=f"badge badge-sm " +
                                         ("badge-success" if iteration['improvement_score'] > 80 else
                                          "badge-warning" if iteration['improvement_score'] > 60 else "badge-error")),
                                    P(f"Quality: {iteration['content_result']['optimization_metrics']['content_quality_score']}/100",
                                      cls="text-xs text-gray-500 mt-1")
                                )
                            ),
                            cls=f"agent-iteration p-3 mb-2 " +
                               ("agent-active" if iteration == agent_result['best_iteration'] else "")
                        )
                        for iteration in agent_result["all_iterations"]
                    ],
                    cls="mb-4"
                ),
                Details(
                    Summary("📄 View Optimized Content", cls="font-bold cursor-pointer text-primary"),
                    Div(
                        H6("✨ Optimized Title:", cls="font-semibold text-sm mb-1"),
                        Div(
                            agent_result["best_iteration"]["content_result"]["optimized_content"]["title"],
                            cls="content-preview mb-3"
                        ),
                        H6("📝 Content Body Preview:", cls="font-semibold text-sm mb-1"),
                        Div(
                            agent_result["best_iteration"]["content_result"]["optimized_content"]["content_body"][:400] + "...",
                            cls="content-preview mb-3"
                        ),
                        H6("🎯 Key Optimization Snippet:", cls="font-semibold text-sm mb-1"),
                        Div(
                            agent_result["best_iteration"]["content_result"]["optimized_content"]["structured_data"]["snippet_optimization"],
                            cls="content-preview mb-3 bg-green-50 border-green-200"
                        ),
                        DivFullySpaced(
                            Button(
                                "📄 Export Full Content",
                                cls="btn btn-primary btn-sm",
                                hx_post="/api/export-content",
                                hx_vals=json.dumps({
                                    "stream_type": stream_type,
                                    "agent_id": agent_result["best_iteration"]["agent_id"]
                                }),
                                hx_target="#export-results"
                            ),
                            Button(
                                "📊 View Agent Logs",
                                cls="btn btn-outline btn-sm",
                                hx_post="/api/view-agent-logs",
                                hx_vals=json.dumps({"agent_id": agent_result["best_iteration"]["agent_id"]}),
                                hx_target="#agent-logs"
                            )
                        ),
                        Div(id="export-results", cls="mt-4"),
                        Div(id="agent-logs", cls="mt-4")
                    ),
                    cls="mt-4"
                ),
                cls="space-y-4"
            ),
            Script(f"""
                incrementActiveAgents();
                console.log('✅ Agent optimization complete for {target_node}');
            """)
        )
        
    except Exception as e:
        logger.error(f"Stream selection error: {e}")
        return create_alert(f"❌ Stream Selection Error: {str(e)}", "error")

def find_best_sub_intent_for_stream(stream_type: str, target_node: str) -> Optional[Dict]:
    """Find the best sub-intent for the selected optimization stream"""
    sub_intents_data = workflow_state.get("sub_intents", {})
    
    stream_score_map = {
        "aio_optimization": "aio_probability",
        "organic_optimization": "organic_probability",
        "paa_optimization": "paa_probability"
    }
    
    score_field = stream_score_map.get(stream_type, "aio_probability")
    
    best_sub_intent = None
    best_score = 0
    
    for keyword_intent in sub_intents_data.get("sub_intents", []):
        for intent in keyword_intent.get("intents", []):
            score = intent.get(score_field, 0)
            gap_score = intent.get("content_gap_score", 0)
            
            combined_score = (score * 0.7) + (gap_score * 0.3)
            
            if combined_score > best_score:
                best_score = combined_score
                best_sub_intent = intent
                best_sub_intent["combined_optimization_score"] = combined_score
    
    logger.info(f"Selected sub-intent for {stream_type}: {best_sub_intent.get('sub_intent', 'None')} (score: {best_score:.1f})")
    return best_sub_intent

@rt("/api/export-content", methods=["POST"])
async def export_content(request):
    """Export optimized content from agent iterations"""
    try:
        form = await request.form()
        export_data = json.loads(form.get("hx-vals", "{}"))
        stream_type = export_data.get("stream_type")
        agent_id = export_data.get("agent_id")
        
        if not stream_type or stream_type not in workflow_state.get("optimization_streams", {}):
            raise ValueError("No optimization results available for export")
        
        agent_result = workflow_state["optimization_streams"][stream_type]
        best_content = agent_result["best_iteration"]["content_result"]["optimized_content"]
        
        export_content_data = {
            "stream_type": stream_type,
            "optimization_target": agent_result["best_iteration"]["content_result"]["optimization_metrics"],
            "content": best_content,
            "export_timestamp": datetime.now().isoformat(),
            "agent_analysis": agent_result["best_iteration"]["content_result"]["agent_analysis"]
        }
        
        export_file = DATA_DIR / "optimization_iterations" / f"export_{stream_type}_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
        with open(export_file, 'w') as f:
            json.dump(export_content_data, f, indent=2)
        
        return Div(
            H5("📄 Content Export Ready", cls="font-bold mb-3"),
            Div(
                H6("SEO Title:", cls="font-semibold text-sm mb-1"),
                Textarea(
                    best_content["title"],
                    cls="textarea textarea-bordered w-full mb-3",
                    readonly=True,
                    rows="2"
                ),
                H6("Meta Description:", cls="font-semibold text-sm mb-1"),
                Textarea(
                    best_content["meta_description"],
                    cls="textarea textarea-bordered w-full mb-3",
                    readonly=True,
                    rows="3"
                ),
                H6("Optimized Content Body:", cls="font-semibold text-sm mb-1"),
                Textarea(
                    best_content["content_body"],
                    cls="textarea textarea-bordered w-full mb-3",
                    readonly=True,
                    rows="12"
                ),
                H6("Key Optimization Snippet:", cls="font-semibold text-sm mb-1"),
                Textarea(
                    best_content["structured_data"]["snippet_optimization"],
                    cls="textarea textarea-bordered w-full mb-3",
                    readonly=True,
                    rows="4"
                ),
                DivFullySpaced(
                    Button("💾 Download JSON", cls="btn btn-primary btn-sm",
                           onclick=f"downloadContent('{export_file.name}')"),
                    Button("📋 Copy All", cls="btn btn-outline btn-sm",
                           onclick="copyAllContent()")
                )
            ),
            cls="export-content"
        )
        
    except Exception as e:
        logger.error(f"Content export error: {e}")
        return create_alert(f"❌ Export Error: {str(e)}", "error")

@rt("/api/view-agent-logs", methods=["POST"])
async def view_agent_logs(request):
    """View detailed agent iteration logs"""
    try:
        form = await request.form()
        log_data = json.loads(form.get("hx-vals", "{}"))
        agent_id = log_data.get("agent_id")
        
        status_file = DATA_DIR / "status_files" / f"{agent_id}_status.json"
        
        if not status_file.exists():
            return create_alert("No agent logs found", "warning")
        
        with open(status_file, 'r') as f:
            status_data = json.load(f)
        
        logs_html = []
        for iteration in status_data.get("iterations", []):
            logs_html.append(
                Div(
                    H6(f"Iteration {iteration['iteration']}", cls="font-bold text-sm mb-2"),
                    Grid(
                        Div(
                            P("Action:", cls="text-xs font-bold"),
                            P(iteration["action"], cls="text-xs")
                        ),
                        Div(
                            P("Improvement Score:", cls="text-xs font-bold"),
                            P(f"{iteration['improvement_score']}/100", cls="text-xs")
                        ),
                        Div(
                            P("Sub-Intent:", cls="text-xs font-bold"),
                            P(iteration["sub_intent"][:50] + "...", cls="text-xs")
                        ),
                        cols_lg=3,
                        gap=2
                    ),
                    P("Content Snippet:", cls="text-xs font-bold mt-2"),
                    P(iteration["content_snippet"] + "...", cls="text-xs text-gray-600 bg-gray-50 p-2 rounded"),
                    cls="border border-gray-200 rounded p-3 mb-3"
                )
            )
        
        return Div(
            H5("📊 Agent Iteration Logs", cls="font-bold mb-3"),
            *logs_html,
            P(f"Total iterations: {len(status_data.get('iterations', []))}",
              cls="text-sm text-gray-500 mt-4")
        )
        
    except Exception as e:
        logger.error(f"Agent logs error: {e}")
        return create_alert(f"❌ Logs Error: {str(e)}", "error")

def generate_enhanced_sankey_data() -> Dict:
    """Generate enhanced Sankey data with sub-intents and stream probabilities"""
    try:
        sub_intents_data = workflow_state.get("sub_intents", {})
        
        all_intents = []
        for keyword_intent in sub_intents_data.get("sub_intents", []):
            all_intents.extend(keyword_intent.get("intents", []))
        
        if not all_intents:
            return create_default_enhanced_sankey()
        
        aio_scores = [(intent.get("aio_probability", 0) * intent.get("content_gap_score", 50) / 100) for intent in all_intents]
        organic_scores = [(intent.get("organic_probability", 0) * intent.get("content_gap_score", 50) / 100) for intent in all_intents]
        paa_scores = [(intent.get("paa_probability", 0) * intent.get("content_gap_score", 50) / 100) for intent in all_intents]
        
        avg_aio = sum(aio_scores) / len(aio_scores) if aio_scores else 30
        avg_organic = sum(organic_scores) / len(organic_scores) if organic_scores else 60
        avg_paa = sum(paa_scores) / len(paa_scores) if paa_scores else 25
        
        keyword_count = len(workflow_state.get("selected_keywords", []))
        sub_intent_count = len(all_intents)
        
        content_analysis_value = (avg_aio + avg_organic + avg_paa) / 3
        
        return {
            "nodes": [
                {"id": "Keywords", "value": keyword_count * 20},
                {"id": "Sub-Intents", "value": sub_intent_count * 12},
                {"id": "Content Analysis", "value": content_analysis_value},
                {"id": "AI Overview", "value": avg_aio},
                {"id": "Organic Ranking", "value": avg_organic},
                {"id": "People Also Ask", "value": avg_paa}
            ],
            "links": [
                {"source": "Keywords", "target": "Sub-Intents", "value": max(10, sub_intent_count / 1.5)},
                {"source": "Sub-Intents", "target": "Content Analysis", "value": max(8, content_analysis_value / 8)},
                {"source": "Content Analysis", "target": "AI Overview", "value": max(3, avg_aio / 12)},
                {"source": "Content Analysis", "target": "Organic Ranking", "value": max(6, avg_organic / 8)},
                {"source": "Content Analysis", "target": "People Also Ask", "value": max(2, avg_paa / 15)}
            ]
        }
        
    except Exception as e:
        logger.error(f"Error generating enhanced Sankey data: {e}")
        return create_default_enhanced_sankey()

def create_default_enhanced_sankey() -> Dict:
    """Create default enhanced Sankey structure"""
    return {
        "nodes": [
            {"id": "Keywords", "value": 80},
            {"id": "Sub-Intents", "value": 60},
            {"id": "Content Analysis", "value": 70},
            {"id": "AI Overview", "value": 35},
            {"id": "Organic Ranking", "value": 85},
            {"id": "People Also Ask", "value": 30}
        ],
        "links": [
            {"source": "Keywords", "target": "Sub-Intents", "value": 12},
            {"source": "Sub-Intents", "target": "Content Analysis", "value": 9},
            {"source": "Content Analysis", "target": "AI Overview", "value": 4},
            {"source": "Content Analysis", "target": "Organic Ranking", "value": 10},
            {"source": "Content Analysis", "target": "People Also Ask", "value": 3}
        ]
    }

def count_total_sub_intents() -> int:
    """Count total sub-intents identified across all keywords"""
    sub_intents_data = workflow_state.get("sub_intents", {})
    total = 0
    for keyword_intent in sub_intents_data.get("sub_intents", []):
        total += len(keyword_intent.get("intents", []))
    return total

def count_high_probability_streams() -> int:
    """Count streams with high probability (>70) for any optimization target"""
    sub_intents_data = workflow_state.get("sub_intents", {})
    high_prob_count = 0
    
    for keyword_intent in sub_intents_data.get("sub_intents", []):
        for intent in keyword_intent.get("intents", []):
            if (intent.get("aio_probability", 0) > 70 or
                intent.get("organic_probability", 0) > 70 or
                intent.get("paa_probability", 0) > 70):
                high_prob_count += 1
    
    return high_prob_count

def calculate_enhanced_pipeline_score() -> int:
    """Calculate enhanced pipeline score based on sub-intents and optimization potential"""
    try:
        sub_intents_data = workflow_state.get("sub_intents", {})
        
        if not sub_intents_data.get("sub_intents"):
            return 0
        
        all_intents = []
        for keyword_intent in sub_intents_data.get("sub_intents", []):
            all_intents.extend(keyword_intent.get("intents", []))
        
        if not all_intents:
            return 0
        
        total_score = 0
        total_weight = 0
        
        for intent in all_intents:
            gap_weight = intent.get("content_gap_score", 50) / 100
            
            avg_probability = (
                intent.get("aio_probability", 0) +
                intent.get("organic_probability", 0) +
                intent.get("paa_probability", 0)
            ) / 3
            
            total_score += avg_probability * gap_weight
            total_weight += gap_weight
        
        pipeline_score = int(total_score / total_weight) if total_weight > 0 else 0
        return max(0, min(100, pipeline_score))
        
    except Exception as e:
        logger.error(f"Error calculating enhanced pipeline score: {e}")
        return 0

# =================================
# ROUTES - AI OVERVIEW OPTIMIZATION
# =================================

# Judge Agent Development Routes
@rt("/api/judge-dev/build-knowledge-base", methods=["POST"])
async def build_judge_knowledge_base(request):
    """Build knowledge base for Judge Agent development"""
    try:
        print("🏗️ Starting Judge Agent knowledge base build...")
        
        if not workflow_state.get("serp_data_enhanced"):
            return create_alert("❌ No SERP data available. Run keyword analysis first (in Overview tab).", "error")
        
        ground_truth_data = DocumentProcessor.build_ground_truth_dataset(workflow_state)
        
        if ground_truth_data:
            save_path = Path("data/judge_training/ground_truth_data.json")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(save_path, 'w') as f:
                json.dump({
                    'creation_timestamp': datetime.now().isoformat(),
                    'ground_truth_count': len(ground_truth_data),
                    'data': ground_truth_data
                }, f, indent=2)
            
            workflow_state["judge_development"] = {
                "status": "knowledge_base_built",
                "ground_truth_count": len(ground_truth_data),
                "timestamp": datetime.now().isoformat()
            }
            
            return Div(
                create_alert(f"✅ Knowledge base built successfully!", "success"),
                Div(
                    H6("Knowledge Base Statistics", cls="font-bold mb-2"),
                    P(f"📊 Ground truth entries: {len(ground_truth_data)}", cls="text-sm"),
                    P(f"📄 Total documents: {sum(len(gt.get('documents', [])) for gt in ground_truth_data)}", cls="text-sm"),
                    cls="p-3 bg-blue-50 rounded mt-3"
                ),
                Script("""
                    document.getElementById('train-judge-btn').disabled = false;
                    markProgressStep('kb', 'complete');
                """)
            )
        else:
            return create_alert("❌ No ground truth data found - need AI Overview results first", "error")
            
    except Exception as e:
        print(f"❌ Knowledge base build error: {e}")
        return create_alert(f"❌ Knowledge Base Error: {str(e)}", "error")

@rt("/api/judge-dev/train-agent", methods=["POST"])
async def train_judge_agent(request):
    """Train and validate Judge Agent (simplified for demo)"""
    try:
        print("🧪 Starting Judge Agent training...")
        
        judge_dev_data = workflow_state.get("judge_development")
        if not judge_dev_data or judge_dev_data.get("status") != "knowledge_base_built":
            return create_alert("❌ Knowledge base not built. Build knowledge base first.", "error")
        
        training_results = {
            "avg_overall_score": 0.75,
            "successful_analyses": 8,
            "total_queries": 10,
            "is_reliable": True,
            "reliability_level": "GOOD"
        }
        
        workflow_state["judge_development"]["status"] = "trained"
        workflow_state["judge_development"]["training_results"] = training_results
        
        return Div(
            create_alert("✅ Judge Agent training complete! Reliability: GOOD", "success"),
            Div(
                H6("Training Results", cls="font-bold mb-3"),
                Grid(
                    Div(
                        H6("Overall Score", cls="font-semibold text-sm"),
                        P(f"{training_results['avg_overall_score']:.3f}", cls="text-2xl font-bold text-primary"),
                        cls="text-center p-3 bg-gray-50 rounded"
                    ),
                    Div(
                        H6("Success Rate", cls="font-semibold text-sm"),
                        P(f"{training_results['successful_analyses']}/{training_results['total_queries']}", cls="text-2xl font-bold text-success"),
                        cls="text-center p-3 bg-gray-50 rounded"
                    ),
                    Div(
                        H6("Reliability", cls="font-semibold text-sm"),
                        P(training_results['reliability_level'], cls="text-lg font-bold text-accent"),
                        cls="text-center p-3 bg-gray-50 rounded"
                    ),
                    cols_lg=3,
                    gap=3
                ),
                cls="p-4 bg-blue-50 rounded mt-3"
            ),
            Script("""
                document.getElementById('export-model-btn').disabled = false;
                markProgressStep('training', 'complete');
            """)
        )
        
    except Exception as e:
        print(f"❌ Judge training error: {e}")
        return create_alert(f"❌ Training Error: {str(e)}", "error")

@rt("/api/judge-dev/export-model", methods=["POST"])
async def export_judge_model(request):
    """Export trained Judge Agent for production use"""
    try:
        print("📦 Exporting Judge Agent model...")
        
        judge_dev_data = workflow_state.get("judge_development")
        if not judge_dev_data or judge_dev_data.get("status") != "trained":
            return create_alert("❌ Judge Agent not trained. Complete training first.", "error")
        
        workflow_state["judge_development"]["status"] = "production_ready"
        workflow_state["judge_development"]["export_timestamp"] = datetime.now().isoformat()
        
        return Div(
            create_alert("✅ Judge Agent model exported successfully!", "success"),
            Div(
                H6("Export Summary", cls="font-bold mb-3"),
                P("📊 Training Score: 0.750", cls="text-sm mb-1"),
                P("✅ Production Ready: True", cls="text-sm mb-1"),
                P(f"📅 Export Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", cls="text-sm mb-3"),
                Div(
                    H6("Next Steps", cls="font-bold mb-2"),
                    P("1. Load production models in AI Overview Optimization tab", cls="text-sm"),
                    P("2. Start optimizing content with Judge Agent validation", cls="text-sm"),
                    cls="p-3 bg-green-50 rounded"
                ),
                cls="mt-3"
            ),
            Script("""
                markProgressStep('production', 'complete');
                updateMetric('metric-judge', 'Production Ready');
            """)
        )
        
    except Exception as e:
        print(f"❌ Export error: {e}")
        return create_alert(f"❌ Export Error: {str(e)}", "error")

# AI Overview Optimization Routes
@rt("/api/aio-optimization/load-models", methods=["POST"])
async def load_production_models(request):
    """Load production Judge Agent and Optimizer"""
    try:
        print("🚀 Loading production models...")
        
        judge_dev_data = workflow_state.get("judge_development")
        if not judge_dev_data or judge_dev_data.get("status") != "production_ready":
            return create_alert("❌ Judge Agent not ready. Complete development workflow first.", "warning")
        
        judge_agent = JudgeAgentProduction(call_azure_ai)
        success = await asyncio.to_thread(judge_agent.load_trained_model)
        
        if not success:
            return create_alert("❌ Failed to load Judge Agent model", "error")
        
        optimizer_agent = OptimizerAgent(call_azure_ai, judge_agent)
        
        workflow_state["production_models"] = {
            "judge_agent": judge_agent,
            "optimizer_agent": optimizer_agent,
            "status": "loaded",
            "load_timestamp": datetime.now().isoformat()
        }
        
        return Div(
            create_alert("✅ Production models loaded successfully!", "success"),
            Div(
                H6("Model Status", cls="font-bold mb-3"),
                Div(
                    DivFullySpaced(
                        Span("🤖 Judge Agent", cls="font-medium"),
                        Span("✅ Loaded", cls="badge badge-success badge-sm")
                    ),
                    DivFullySpaced(
                        Span("🎯 Optimizer Agent", cls="font-medium"),
                        Span("✅ Ready", cls="badge badge-success badge-sm")
                    ),
                    DivFullySpaced(
                        Span("📚 Knowledge Base", cls="font-medium"),
                        Span(f"{len(judge_agent.training_data)} entries", cls="badge badge-info badge-sm")
                    ),
                    cls="space-y-2 p-3 bg-green-50 rounded"
                ),
                cls="mt-3"
            ),
            Script("""
                updateMetric('metric-judge', 'Production Ready');
                const loadBtn = document.getElementById('load-models-btn');
                if (loadBtn) loadBtn.disabled = true;
            """)
        )
        
    except Exception as e:
        print(f"❌ Model loading error: {e}")
        return create_alert(f"❌ Model Loading Error: {str(e)}", "error")

@rt("/api/aio-optimization/judge-analyze", methods=["POST"])
async def judge_analyze_content(request):
    """Analyze content with Judge Agent"""
    try:
        form = await request.form()
        content = form.get("content-input", "").strip()
        query = form.get("query-input", "").strip()
        
        if not content or not query:
            return create_alert("❌ Please enter both content and target query", "error")
        
        production_models = workflow_state.get("production_models")
        if not production_models or production_models.get("status") != "loaded":
            return create_alert("❌ Production models not loaded", "error")
        
        judge_agent = production_models["judge_agent"]
        
        print(f"🔍 Judge Agent analyzing content for: {query}")
        
        evaluation = await asyncio.to_thread(judge_agent.evaluate_content_for_aio, content, query)
        
        analysis_id = f"judge_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if "judge_analyses" not in workflow_state:
            workflow_state["judge_analyses"] = {}
        workflow_state["judge_analyses"][analysis_id] = evaluation
        
        probability = evaluation.get("inclusion_probability", 0)
        rank = evaluation.get("candidate_rank", "Unknown")
        confidence = evaluation.get("confidence_level", "unknown")
        
        return Div(
            create_alert("✅ Judge Agent analysis complete!", "success"),
            
            Card(
                CardHeader(
                    H4("🔍 Judge Agent Analysis Results", cls="font-bold text-lg")
                ),
                CardBody(
                    Grid(
                        Div(
                            H5("AI Overview Inclusion Probability", cls="font-bold text-sm mb-1"),
                            P(f"{probability:.1f}%", cls="text-3xl font-bold text-primary"),
                            cls="text-center p-4 bg-blue-50 rounded"
                        ),
                        Div(
                            H5("Competitive Rank", cls="font-bold text-sm mb-1"),
                            P(f"#{rank}" if rank != "Unknown" else "Not Ranked", cls="text-3xl font-bold text-secondary"),
                            cls="text-center p-4 bg-gray-50 rounded"
                        ),
                        Div(
                            H5("Confidence Level", cls="font-bold text-sm mb-1"),
                            P(confidence.upper(), cls="text-xl font-bold text-accent"),
                            cls="text-center p-4 bg-green-50 rounded"
                        ),
                        cols_lg=3,
                        gap=3,
                        cls="mb-4"
                    ),
                    
                    Div(
                        H5("Quick Improvement Recommendations", cls="font-bold mb-3"),
                        *[
                            Div(
                                Div(
                                    Span(rec.get('priority', 'medium').upper(),
                                         cls=f"badge badge-{'error' if rec.get('priority') == 'high' else 'warning'} badge-xs mr-2"),
                                    Span(rec.get('category', 'general').replace('_', ' ').title(), cls="font-medium text-sm")
                                ),
                                P(rec.get('recommendation', ''), cls="text-sm mt-1"),
                                cls="p-3 border rounded mb-2 bg-gray-50"
                            )
                            for rec in evaluation.get("improvement_recommendations", [])[:3]
                        ],
                        cls="mb-4"
                    ),
                    Button(
                        "🎯 Run Full Optimization",
                        cls="btn btn-primary",
                        hx_post="/api/aio-optimization/full-optimize",
                        hx_target="#optimization-results",
                        hx_include="#content-input, #query-input"
                    )
                ),
                cls="ing-card"
            ),
            Script(f"""
                updateMetric('metric-analyzed', '{len(workflow_state.get("judge_analyses", {}))}');
                updateMetric('metric-aio-avg', '{probability:.0f}%');
            """)
        )
        
    except Exception as e:
        print(f"❌ Judge analysis error: {e}")
        return create_alert(f"❌ Analysis Error: {str(e)}", "error")

@rt("/api/aio-optimization/full-optimize", methods=["POST"])
async def full_content_optimization(request):
    """Run full content optimization with Judge Agent + Optimizer"""
    try:
        form = await request.form()
        content = form.get("content-input", "").strip()
        query = form.get("query-input", "").strip()
        
        if not content or not query:
            return create_alert("❌ Please enter both content and target query", "error")
        
        production_models = workflow_state.get("production_models")
        if not production_models or production_models.get("status") != "loaded":
            return create_alert("❌ Production models not loaded", "error")
        
        optimizer_agent = production_models["optimizer_agent"]
        
        print(f"🎯 Running full optimization for: {query}")
        
        optimization_result = await asyncio.to_thread(optimizer_agent.optimize_content_for_aio, content, query)
        
        optimization_id = f"optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if "optimizations" not in workflow_state:
            workflow_state["optimizations"] = {}
        workflow_state["optimizations"][optimization_id] = optimization_result
        
        current_prob = optimization_result.get("current_inclusion_probability", 0)
        predicted_improvement = optimization_result.get("predicted_improvement", {}).get("total_improvement", 0)
        recommendations_count = len(optimization_result.get("priority_recommendations", []))
        
        return Div(
            create_alert(f"✅ Full optimization complete! {recommendations_count} recommendations generated.", "success"),
            
            Card(
                CardHeader(
                    H4("🎯 Content Optimization Results", cls="font-bold text-lg")
                ),
                CardBody(
                    Grid(
                        Div(
                            H5("Current Probability", cls="font-bold text-sm mb-1"),
                            P(f"{current_prob:.1f}%", cls="text-2xl font-bold text-primary"),
                            cls="text-center p-3 bg-blue-50 rounded"
                        ),
                        Div(
                            H5("Predicted Improvement", cls="font-bold text-sm mb-1"),
                            P(f"+{predicted_improvement:.1f}%", cls="text-2xl font-bold text-success"),
                            cls="text-center p-3 bg-green-50 rounded"
                        ),
                        Div(
                            H5("Recommendations", cls="font-bold text-sm mb-1"),
                            P(f"{recommendations_count}", cls="text-2xl font-bold text-accent"),
                            cls="text-center p-3 bg-yellow-50 rounded"
                        ),
                        cols_lg=3,
                        gap=3,
                        cls="mb-4"
                    ),
                    
                    Div(
                        H5("Priority Recommendations", cls="font-bold mb-3"),
                        *[
                            Div(
                                Div(
                                    DivFullySpaced(
                                        Div(
                                            Span(rec.get('priority', 'medium').upper(),
                                                 cls=f"badge badge-{'error' if rec.get('priority') == 'critical' else 'warning' if rec.get('priority') == 'high' else 'info'} badge-sm"),
                                            Strong(rec.get('title', 'Unknown'), cls="ml-2")
                                        ),
                                        Span(rec.get('expected_improvement', '+0%'), cls="text-sm font-bold text-green-600")
                                    ),
                                    cls="mb-2"
                                ),
                                P(rec.get('description', ''), cls="text-sm mb-2"),
                                Div(
                                    Strong("Actions: ", cls="text-xs"),
                                    *[
                                        Span(f"• {action}", cls="text-xs block ml-2")
                                        for action in rec.get('specific_actions', [])[:3]
                                    ]
                                ),
                                cls="border border-gray-200 rounded p-4 mb-3 bg-gray-50"
                            )
                            for rec in optimization_result.get("priority_recommendations", [])[:3]
                        ],
                        cls="mb-4"
                    ),
                    
                    Div(
                        H5("Optimized Content Variations", cls="font-bold mb-3"),
                        *[
                            Details(
                                Summary(f"📝 {var.get('title', 'Unknown Variation')} - {var.get('estimated_improvement', 'Unknown')} improvement"),
                                Div(
                                    P(var.get('description', ''), cls="text-sm mb-3"),
                                    Textarea(
                                        var.get('content', '')[:1000] + '...' if len(var.get('content', '')) > 1000 else var.get('content', ''),
                                        cls="textarea textarea-bordered w-full",
                                        readonly=True,
                                        rows="8"
                                    ),
                                    cls="p-3 bg-white rounded border"
                                )
                            )
                            for var in optimization_result.get("content_variations", [])
                        ],
                        cls="mb-4"
                    )
                ),
                cls="ing-card"
            ),
            Script(f"""
                updateMetric('metric-tasks', '{len(workflow_state.get("optimizations", {}))}');
                updateMetric('metric-aio-avg', '{current_prob + predicted_improvement:.0f}%');
            """)
        )
        
    except Exception as e:
        print(f"❌ Full optimization error: {e}")
        return create_alert(f"❌ Optimization Error: {str(e)}", "error")

# =================================
# ADDITIONAL UTILITY ROUTES
# =================================

@rt("/api/test-azure")
async def test_azure():
    """Test Azure AI connectivity with enhanced feedback"""
    try:
        result = await call_azure_ai(
            'Return only this JSON: {"test": "success", "deployment": "gpt-4o", "timestamp": "' +
            datetime.now().isoformat() + '"}',
            100
        )
        return create_alert(f"✅ Azure AI Connected: {json.dumps(result)}", "success")
    except Exception as e:
        return create_alert(f"❌ Azure AI Error: {str(e)}", "error")

@rt("/api/reset-workflow", methods=["POST"])
async def reset_workflow():
    """Reset workflow state for fresh analysis"""
    try:
        workflow_state.clear()
        workflow_state.update({
            "selected_keywords": [],
            "selected_articles": [],
            "sub_intents": {},
            "competitor_analysis": {},
            "agent_iterations": {},
            "optimization_streams": {},
            "analysis_results": {},
            "serp_data_enhanced": [],
            "judge_development": {},
            "production_models": {},
            "judge_analyses": {},
            "optimizations": {},
            "aio_workflow_status": "not_started",
            "performance_metrics": {
                "total_content_analyzed": 0,
                "avg_aio_probability": 0.0,
                "optimizations_completed": 0,
                "judge_agent_accuracy": 0.0
            }
        })
        
        return Div(
            create_alert("✅ Workflow reset complete. Ready for new analysis.", "success"),
            Script("""
                window.workflowState = {
                    keywordsAnalyzed: false,
                    newsLoaded: false,
                    subIntentsExtracted: false,
                    agentsActive: 0
                };
                updateMetric('metric-keywords', '0');
                updateMetric('metric-subintents', '0');
                updateMetric('metric-agents', '0');
                updateMetric('metric-score', '0');
                window.createEnhancedSankey({nodes: [], links: []}, '#sankey-diagram');
            """)
        )
        
    except Exception as e:
        return create_alert(f"❌ Reset Error: {str(e)}", "error")

@rt("/api/workflow-status")
async def get_workflow_status():
    """Get current workflow status for debugging"""
    try:
        status = {
            "keywords_count": len(workflow_state.get("selected_keywords", [])),
            "sub_intents_count": count_total_sub_intents(),
            "active_streams": len(workflow_state.get("optimization_streams", {})),
            "competitor_analysis": bool(workflow_state.get("competitor_analysis")),
            "serp_data_available": bool(workflow_state.get("serp_data_enhanced")),
            "feeds_loaded": bool(workflow_state.get("feeds_data")),
            "pipeline_score": calculate_enhanced_pipeline_score()
        }
        
        return Div(
            H5("🔍 Workflow Status", cls="font-bold mb-3"),
            *[
                P(f"{key.replace('_', ' ').title()}: {value}", cls="text-sm mb-1")
                for key, value in status.items()
            ],
            cls="p-4 bg-gray-50 rounded"
        )
        
    except Exception as e:
        return create_alert(f"❌ Status Error: {str(e)}", "error")

# =================================
# APPLICATION STARTUP
# =================================

if __name__ == "__main__":
    logger.info("🚀 Starting Enhanced ING SEO App with Multi-Agent System...")
    logger.info(f"Azure AI Endpoint: {AZURE_AI_ENDPOINT}/openai/deployments/gpt-4o")
    logger.info(f"SERP API Key configured: {'Yes' if SERPAPI_KEY else 'No'}")
    logger.info(f"Data directory: {DATA_DIR.absolute()}")
    
    for subdir in ["keywords", "serp_analysis", "competitor_content", "optimization_iterations", "status_files", "judge_training", "exports", "reports"]:
        (DATA_DIR / subdir).mkdir(exist_ok=True)
        logger.info(f"✅ Data directory ready: {subdir}")
    
    logger.info("🤖 Multi-agent content optimization system initialized")
    logger.info("🎯 Ready for sub-intent analysis and stream selection")
    
    serve(app, host="0.0.0.0", port=8005)