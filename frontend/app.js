const API_BASE_URL = 'http://localhost:8000';

class API {
    static async request(endpoint, options = {}) {
        const url = `${API_BASE_URL}${endpoint}`;
        const defaultOptions = {
            headers: {
                'Content-Type': 'application/json',
            },
        };

        try {
            const response = await fetch(url, { ...defaultOptions, ...options });
            
            if (!response.ok) {
                const error = await response.json().catch(() => ({ detail: response.statusText }));
                throw new Error(error.detail || '请求失败');
            }

            return await response.json();
        } catch (error) {
            console.error('API请求错误:', error);
            throw error;
        }
    }

    static async getHealth() {
        return this.request('/health');
    }

    static async getStats() {
        return this.request('/stats');
    }

    static async ingestDocument(pdfPath) {
        return this.request('/ingest', {
            method: 'POST',
            body: JSON.stringify({ pdf_path: pdfPath }),
        });
    }

    static async query(question, chapterFilter = null, maxTokens = null) {
        const payload = { question };
        if (chapterFilter) payload.chapter_filter = chapterFilter;
        if (maxTokens) payload.max_tokens = maxTokens;

        return this.request('/query', {
            method: 'POST',
            body: JSON.stringify(payload),
        });
    }
}

class UIManager {
    static showToast(message, type = 'info') {
        const toast = document.getElementById('toast');
        toast.textContent = message;
        toast.className = `toast ${type}`;
        toast.style.display = 'block';

        setTimeout(() => {
            toast.style.display = 'none';
        }, 3000);
    }

    static updateSystemStatus(status, isOnline) {
        const statusBadge = document.getElementById('systemStatus');
        statusBadge.textContent = status;
        statusBadge.className = 'status-badge';
        
        if (isOnline === true) {
            statusBadge.classList.add('status-online');
        } else if (isOnline === false) {
            statusBadge.classList.add('status-offline');
        } else {
            statusBadge.classList.add('status-checking');
        }
    }

    static updateDocCount(count) {
        document.getElementById('docCount').textContent = `已索引: ${count} 篇文档`;
    }

    static showLoading(buttonId, loading = true) {
        const button = document.getElementById(buttonId);
        const btnText = button.querySelector('.btn-text');
        const btnLoading = button.querySelector('.btn-loading');

        if (loading) {
            btnText.style.display = 'none';
            btnLoading.style.display = 'inline';
            button.disabled = true;
        } else {
            btnText.style.display = 'inline';
            btnLoading.style.display = 'none';
            button.disabled = false;
        }
    }

    static displayAnswer(answer, sources) {
        const resultSection = document.getElementById('queryResult');
        const answerContent = document.getElementById('answerContent');
        const sourcesList = document.getElementById('sourcesList');

        answerContent.textContent = answer;
        resultSection.style.display = 'block';

        sourcesList.innerHTML = '';
        if (sources && sources.length > 0) {
            sources.forEach((source, index) => {
                const sourceItem = document.createElement('div');
                sourceItem.className = 'source-item';
                sourceItem.innerHTML = `
                    <div class="source-header">
                        <span class="source-chapter">来源 ${index + 1}${source.section_path ? ': 章节 ' + source.section_path : ''}</span>
                        <span class="source-score">类型: ${source.content_type || '未知'}</span>
                    </div>
                    <div class="source-content">来源ID: ${source.chunk_id} - 页码: ${source.page_num || '-'}</div>
                `;
                sourcesList.appendChild(sourceItem);
            });
        }
    }
}

class TabManager {
    static init() {
        const tabs = document.querySelectorAll('.nav-tab');
        const contents = document.querySelectorAll('.tab-content');

        tabs.forEach(tab => {
            tab.addEventListener('click', () => {
                const tabName = tab.dataset.tab;

                tabs.forEach(t => t.classList.remove('active'));
                contents.forEach(c => c.classList.remove('active'));

                tab.classList.add('active');
                document.getElementById(`${tabName}Section`).classList.add('active');

                if (tabName === 'documents') {
                    DocumentManager.loadDocuments();
                } else if (tabName === 'status') {
                    StatusManager.checkStatus();
                }
            });
        });
    }
}

class StatusManager {
    static async checkStatus() {
        try {
            const health = await API.getHealth();
            
            document.getElementById('healthStatus').textContent = '健康';
            document.getElementById('healthStatus').className = 'status-value status-online';
            document.getElementById('apiStatus').textContent = '正常';
            document.getElementById('apiStatus').className = 'status-value status-online';

            const stats = await API.getStats();
            document.getElementById('totalDocs').textContent = stats.total_indexed_documents;
            UIManager.updateDocCount(stats.total_indexed_documents);

            UIManager.updateSystemStatus('系统正常', true);

            const now = new Date();
            document.getElementById('lastUpdate').textContent = now.toLocaleTimeString('zh-CN');

        } catch (error) {
            console.error('状态检查失败:', error);
            
            document.getElementById('healthStatus').textContent = '离线';
            document.getElementById('healthStatus').className = 'status-value status-offline';
            document.getElementById('apiStatus').textContent = '异常';
            document.getElementById('apiStatus').className = 'status-value status-offline';
            
            UIManager.updateSystemStatus('系统异常', false);
            UIManager.showToast('无法连接到后端服务', 'error');
        }
    }

    static startAutoCheck() {
        this.checkStatus();
        setInterval(() => this.checkStatus(), 30000);
    }
}

class QueryManager {
    static init() {
        const queryBtn = document.getElementById('queryBtn');
        const clearResultBtn = document.getElementById('clearResultBtn');
        const queryInput = document.getElementById('queryInput');

        queryBtn.addEventListener('click', () => this.handleQuery());
        clearResultBtn.addEventListener('click', () => this.clearResult());

        queryInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.handleQuery();
            }
        });
    }

    static async handleQuery() {
        const queryInput = document.getElementById('queryInput');
        const question = queryInput.value.trim();

        if (!question) {
            UIManager.showToast('请输入问题', 'warning');
            return;
        }

        UIManager.showLoading('queryBtn', true);

        try {
            const response = await API.query(question);
            UIManager.displayAnswer(response.answer, response.sources);
            UIManager.showToast('查询成功', 'success');
        } catch (error) {
            console.error('查询失败:', error);
            UIManager.showToast('查询失败: ' + error.message, 'error');
        } finally {
            UIManager.showLoading('queryBtn', false);
        }
    }

    static clearResult() {
        document.getElementById('queryResult').style.display = 'none';
        document.getElementById('queryInput').value = '';
    }
}

class UploadManager {
    static init() {
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');

        uploadArea.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', (e) => this.handleFileSelect(e.target.files[0]));

        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.type === 'application/pdf') {
                this.handleFileSelect(file);
            } else {
                UIManager.showToast('请上传PDF文件', 'warning');
            }
        });
    }

    static async handleFileSelect(file) {
        if (!file) return;

        if (file.type !== 'application/pdf') {
            UIManager.showToast('请选择PDF文件', 'warning');
            return;
        }

        const uploadProgress = document.getElementById('uploadProgress');
        const progressBar = document.getElementById('progressBar');
        const progressText = document.getElementById('progressText');
        const uploadStatus = document.getElementById('uploadStatus');

        uploadProgress.style.display = 'block';
        progressBar.style.width = '0%';
        progressText.textContent = '0%';
        uploadStatus.textContent = '准备上传...';

        try {
            progressBar.style.width = '30%';
            progressText.textContent = '30%';
            uploadStatus.textContent = '正在上传文件...';

            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch(`${API_BASE_URL}/upload`, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                throw new Error('上传失败');
            }

            const data = await response.json();
            const filePath = data.file_path;

            progressBar.style.width = '60%';
            progressText.textContent = '60%';
            uploadStatus.textContent = '文件上传成功，正在处理...';

            await API.ingestDocument(filePath);

            progressBar.style.width = '100%';
            progressText.textContent = '100%';
            uploadStatus.textContent = '文档处理完成！';

            UIManager.showToast('文档上传成功', 'success');
            
            setTimeout(() => {
                uploadProgress.style.display = 'none';
                StatusManager.checkStatus();
            }, 2000);

        } catch (error) {
            console.error('上传失败:', error);
            uploadStatus.textContent = '上传失败: ' + error.message;
            UIManager.showToast('文档上传失败', 'error');
            
            setTimeout(() => {
                uploadProgress.style.display = 'none';
            }, 3000);
        }
    }
}

class DocumentManager {
    static async loadDocuments() {
        try {
            const stats = await API.getStats();
            const documentsList = document.getElementById('documentsList');
            
            if (stats.total_indexed_documents === 0) {
                documentsList.innerHTML = `
                    <div class="empty-state">
                        <p>暂无文档</p>
                        <small>请先上传文档</small>
                    </div>
                `;
                return;
            }

            documentsList.innerHTML = '';
            
            stats.indexed_document_ids.forEach((docId, index) => {
                const docItem = document.createElement('div');
                docItem.className = 'document-item';
                docItem.innerHTML = `
                    <div class="document-info">
                        <div class="document-name">文档 ${index + 1}</div>
                        <div class="document-meta">ID: ${docId}</div>
                    </div>
                `;
                documentsList.appendChild(docItem);
            });

        } catch (error) {
            console.error('加载文档列表失败:', error);
            UIManager.showToast('加载文档列表失败', 'error');
        }
    }

    static init() {
        const refreshBtn = document.getElementById('refreshDocsBtn');
        const deleteAllBtn = document.getElementById('deleteAllDocsBtn');

        refreshBtn.addEventListener('click', () => this.loadDocuments());
        
        deleteAllBtn.addEventListener('click', async () => {
            if (confirm('确定要删除所有文档吗？此操作不可恢复！')) {
                try {
                    UIManager.showToast('清空功能需要后端API支持', 'warning');
                } catch (error) {
                    UIManager.showToast('操作失败', 'error');
                }
            }
        });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    TabManager.init();
    StatusManager.startAutoCheck();
    QueryManager.init();
    UploadManager.init();
    DocumentManager.init();
});
