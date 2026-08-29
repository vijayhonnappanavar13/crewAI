document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const pdfDropzone = document.getElementById('pdfDropzone');
    const pdfFileInput = document.getElementById('pdfFileInput');
    const uploadProgress = document.getElementById('uploadProgress');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    const documentList = document.getElementById('documentList');
    const docCountBadge = document.getElementById('docCountBadge');

    const vectorModeText = document.getElementById('vectorModeText');
    const statIndexName = document.getElementById('statIndexName');
    const statTotalVectors = document.getElementById('statTotalVectors');

    const queryForm = document.getElementById('queryForm');
    const queryInput = document.getElementById('queryInput');
    const sendBtn = document.getElementById('sendBtn');
    const chatContainer = document.getElementById('chatContainer');
    const workflowStepper = document.getElementById('workflowStepper');

    const agentResearch = document.getElementById('agentResearch');
    const agentAnalysis = document.getElementById('agentAnalysis');
    const agentReview = document.getElementById('agentReview');

    const openSettingsBtn = document.getElementById('openSettingsBtn');
    const closeSettingsBtn = document.getElementById('closeSettingsBtn');
    const cancelSettingsBtn = document.getElementById('cancelSettingsBtn');
    const settingsModal = document.getElementById('settingsModal');
    const settingsForm = document.getElementById('settingsForm');

    // Load initial data
    loadConfig();
    loadDocuments();

    // ----------------------------------------------------
    // File Upload Handlers
    // ----------------------------------------------------
    pdfDropzone.addEventListener('click', () => pdfFileInput.click());

    pdfDropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        pdfDropzone.classList.add('dragover');
    });

    pdfDropzone.addEventListener('dragleave', () => {
        pdfDropzone.classList.remove('dragover');
    });

    pdfDropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        pdfDropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    pdfFileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    async function handleFileUpload(file) {
        if (!file.name.toLowerCase().endsWith('.pdf')) {
            alert('Please upload a valid PDF document.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        uploadProgress.style.display = 'block';
        progressFill.style.width = '30%';
        progressText.innerText = `Extracting text & generating embeddings for '${file.name}'...`;

        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            progressFill.style.width = '80%';
            const data = await res.json();

            if (res.ok) {
                progressFill.style.width = '100%';
                progressText.innerText = 'Upload complete! Vector embeddings stored.';
                setTimeout(() => {
                    uploadProgress.style.display = 'none';
                    progressFill.style.width = '0%';
                }, 2000);
                loadDocuments();
            } else {
                alert(`Upload failed: ${data.error || 'Unknown error'}`);
                uploadProgress.style.display = 'none';
            }
        } catch (err) {
            console.error(err);
            alert('Error uploading document.');
            uploadProgress.style.display = 'none';
        }
    }

    // ----------------------------------------------------
    // Load Documents & System Stats
    // ----------------------------------------------------
    async function loadDocuments() {
        try {
            const res = await fetch('/api/documents');
            const data = await res.json();

            if (data.documents && data.documents.length > 0) {
                docCountBadge.innerText = `${data.documents.length} files`;
                documentList.innerHTML = data.documents.map(doc => `
                    <div class="doc-item">
                        <i class="fa-solid fa-file-pdf doc-icon"></i>
                        <div class="doc-details">
                            <div class="doc-name" title="${doc.filename}">${doc.filename}</div>
                            <div class="doc-meta">${doc.chunk_count} chunks • ${doc.status}</div>
                        </div>
                    </div>
                `).join('');
            } else {
                docCountBadge.innerText = '0 files';
                documentList.innerHTML = `
                    <div class="empty-state">
                        <i class="fa-regular fa-folder-open"></i>
                        <p>No study documents uploaded yet.</p>
                    </div>
                `;
            }

            if (data.stats) {
                updateStatsUI(data.stats);
            }
        } catch (err) {
            console.error('Failed to load documents:', err);
        }
    }

    function updateStatsUI(stats) {
        vectorModeText.innerText = stats.vector_store_mode || 'Pinecone Cloud';
        statIndexName.innerText = stats.index_name || 'study-assistant-index';
        statTotalVectors.innerText = `${stats.total_vector_count || 0} chunks`;
    }

    // ----------------------------------------------------
    // Query & Crew Agent Execution
    // ----------------------------------------------------
    queryForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const userQuery = queryInput.value.trim();
        if (!userQuery) return;
        submitQuery(userQuery);
    });

    document.addEventListener('click', (e) => {
        if (e.target.classList.contains('chip-btn')) {
            const q = e.target.getAttribute('data-query');
            if (q) submitQuery(q);
        }
    });

    async function submitQuery(queryText) {
        queryInput.value = '';
        
        // Remove welcome screen if present
        const welcomeCard = document.querySelector('.welcome-card');
        if (welcomeCard) welcomeCard.remove();

        // Render User Message
        appendUserMessage(queryText);

        // Reset & Show Stepper & Agent States
        setAgentStates('idle');
        workflowStepper.style.display = 'flex';
        setStepperStage('search');

        // Create Assistant Placeholder Bubble
        const assistantMsgElem = createAssistantBubble();
        chatContainer.appendChild(assistantMsgElem);
        chatContainer.scrollTop = chatContainer.scrollHeight;

        try {
            setStepperStage('research');
            setAgentStates('research');

            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: queryText, top_k: 5 })
            });

            setStepperStage('analysis');
            setAgentStates('analysis');

            const data = await response.json();

            setStepperStage('review');
            setAgentStates('review');

            setTimeout(() => {
                setStepperStage('done');
                setAgentStates('done');
                workflowStepper.style.display = 'none';

                if (response.ok) {
                    renderAssistantResponse(assistantMsgElem, data);
                } else {
                    assistantMsgElem.querySelector('.assistant-card').innerHTML = `
                        <div style="color: var(--accent-red);"><i class="fa-solid fa-triangle-exclamation"></i> Error: ${data.error || 'Failed to generate answer'}</div>
                    `;
                }
            }, 600);

        } catch (err) {
            console.error(err);
            workflowStepper.style.display = 'none';
            setAgentStates('idle');
            assistantMsgElem.querySelector('.assistant-card').innerHTML = `
                <div style="color: var(--accent-red);"><i class="fa-solid fa-triangle-exclamation"></i> Communication error with server.</div>
            `;
        }
    }

    function appendUserMessage(text) {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-message user';
        msgDiv.innerHTML = `<div class="message-bubble">${escapeHtml(text)}</div>`;
        chatContainer.appendChild(msgDiv);
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function createAssistantBubble() {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'chat-message assistant';
        msgDiv.innerHTML = `
            <div class="assistant-card">
                <div class="answer-header">
                    <i class="fa-solid fa-spinner fa-spin"></i> CrewAI Agents Working...
                </div>
                <div class="answer-content">
                    <em>Agents are searching Pinecone vector store, analyzing text, and reviewing answer accuracy...</em>
                </div>
            </div>
        `;
        return msgDiv;
    }

    function renderAssistantResponse(msgElem, data) {
        const card = msgElem.querySelector('.assistant-card');
        const formattedAnswer = typeof marked !== 'undefined' ? marked.parse(data.answer) : data.answer;

        const sourcesHtml = data.sources && data.sources.length > 0 ? `
            <div class="sources-box">
                <h5><i class="fa-solid fa-bookmark"></i> Source Document Evidence (${data.sources.length}):</h5>
                ${data.sources.map(s => `<span class="source-tag"><i class="fa-solid fa-file-pdf"></i> ${escapeHtml(s)}</span>`).join('')}
            </div>
        ` : '';

        card.innerHTML = `
            <div class="answer-header" style="color: var(--accent-green);">
                <i class="fa-solid fa-circle-check"></i> Verified Answer by CrewAI
            </div>
            <div class="answer-content">${formattedAnswer}</div>
            ${sourcesHtml}
        `;
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function setAgentStates(activeStage) {
        [agentResearch, agentAnalysis, agentReview].forEach(a => a.classList.remove('active', 'completed'));

        if (activeStage === 'research') {
            agentResearch.classList.add('active');
        } else if (activeStage === 'analysis') {
            agentResearch.classList.add('completed');
            agentAnalysis.classList.add('active');
        } else if (activeStage === 'review') {
            agentResearch.classList.add('completed');
            agentAnalysis.classList.add('completed');
            agentReview.classList.add('active');
        } else if (activeStage === 'done') {
            agentResearch.classList.add('completed');
            agentAnalysis.classList.add('completed');
            agentReview.classList.add('completed');
        }
    }

    function setStepperStage(stage) {
        const sSearch = document.getElementById('stepSearch');
        const sResearch = document.getElementById('stepResearch');
        const sAnalysis = document.getElementById('stepAnalysis');
        const sReview = document.getElementById('stepReview');

        [sSearch, sResearch, sAnalysis, sReview].forEach(s => s.classList.remove('active', 'done'));

        if (stage === 'search') {
            sSearch.classList.add('active');
        } else if (stage === 'research') {
            sSearch.classList.add('done');
            sResearch.classList.add('active');
        } else if (stage === 'analysis') {
            sSearch.classList.add('done');
            sResearch.classList.add('done');
            sAnalysis.classList.add('active');
        } else if (stage === 'review') {
            sSearch.classList.add('done');
            sResearch.classList.add('done');
            sAnalysis.classList.add('done');
            sReview.classList.add('active');
        } else if (stage === 'done') {
            sSearch.classList.add('done');
            sResearch.classList.add('done');
            sAnalysis.classList.add('done');
            sReview.classList.add('done');
        }
    }

    // ----------------------------------------------------
    // Settings Modal Handlers
    // ----------------------------------------------------
    openSettingsBtn.addEventListener('click', () => {
        settingsModal.style.display = 'flex';
        loadConfig();
    });

    closeSettingsBtn.addEventListener('click', () => settingsModal.style.display = 'none');
    cancelSettingsBtn.addEventListener('click', () => settingsModal.style.display = 'none');

    async function loadConfig() {
        try {
            const res = await fetch('/api/config');
            const data = await res.json();

            document.getElementById('pineconeApiKey').value = data.pinecone_api_key || '';
            document.getElementById('pineconeIndexName').value = data.pinecone_index_name || 'study-assistant-index';
            document.getElementById('llmProvider').value = data.llm_provider || 'ollama';
            document.getElementById('ollamaModel').value = data.ollama_model || 'llama3';
            document.getElementById('ollamaBaseUrl').value = data.ollama_base_url || 'http://localhost:11434';

            if (data.stats) updateStatsUI(data.stats);
        } catch (err) {
            console.error('Failed to load config:', err);
        }
    }

    settingsForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const payload = {
            pinecone_api_key: document.getElementById('pineconeApiKey').value.trim(),
            pinecone_index_name: document.getElementById('pineconeIndexName').value.trim(),
            llm_provider: document.getElementById('llmProvider').value,
            ollama_model: document.getElementById('ollamaModel').value.trim(),
            ollama_base_url: document.getElementById('ollamaBaseUrl').value.trim()
        };

        try {
            const res = await fetch('/api/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (res.ok) {
                alert('Settings saved successfully!');
                settingsModal.style.display = 'none';
                if (data.stats) updateStatsUI(data.stats);
            }
        } catch (err) {
            console.error('Error saving settings:', err);
            alert('Failed to save settings.');
        }
    });

    function escapeHtml(str) {
        return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }
});
