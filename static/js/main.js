// Global variables for tab, view, and charts management
let activeTab = 'compare';
let activeView = 'grid';
let latencyChartInstance = null;
let probabilityChartInstance = null;

// Initialize Dropzone event handlers on DOM load
document.addEventListener("DOMContentLoaded", () => {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("image-input");

    // Drag events
    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
        }, false);
    });

    // Handle dropped files
    dropzone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    // Handle select browse file
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
});

// Switch between Navbar tabs ('compare' or 'curves')
function switchTab(tabId) {
    activeTab = tabId;
    
    // Toggle active state of buttons
    document.querySelectorAll(".nav-btn").forEach(btn => {
        btn.classList.remove("active");
    });
    document.getElementById(`tab-${tabId}`).classList.add("active");
    
    // Toggle section visibility
    document.querySelectorAll(".tab-section").forEach(sec => {
        sec.classList.remove("active");
    });
    document.getElementById(`section-${tabId}`).classList.add("active");
}

// Toggle between Cards Grid and Analytics Charts
function setViewMode(viewMode) {
    activeView = viewMode;
    
    // Toggle buttons
    document.querySelectorAll(".toggle-btn").forEach(btn => {
        btn.classList.remove("active");
    });
    document.getElementById(`toggle-${viewMode === 'grid' ? 'grid' : 'charts'}`).classList.add("active");
    
    // Toggle views
    if (viewMode === 'grid') {
        document.getElementById("models-grid-view").classList.remove("hidden");
        document.getElementById("models-charts-view").classList.add("hidden");
    } else {
        document.getElementById("models-grid-view").classList.add("hidden");
        document.getElementById("models-charts-view").classList.remove("hidden");
        
        // Trigger chart rendering update to prevent sizing bugs on hidden canvas
        if (latencyChartInstance) latencyChartInstance.resize();
        if (probabilityChartInstance) probabilityChartInstance.resize();
    }
}

// Upload file to server and process response
function handleFileUpload(file) {
    // Validate image format
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    if (!allowedTypes.includes(file.type)) {
        alert("Unsupported file type! Please upload a JPG, JPEG, PNG, or WEBP image.");
        return;
    }

    // Set UI to loading state
    document.getElementById("results-placeholder").classList.add("hidden");
    document.getElementById("results-workspace").classList.add("hidden");
    document.getElementById("loading-state").classList.remove("hidden");
    document.getElementById("previews-container").classList.add("hidden");

    // Prepare FormData
    const formData = new FormData();
    formData.append("image", file);

    // Fetch API
    fetch("/api/predict", {
        method: "POST",
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            return response.json().then(err => { throw new Error(err.message || "Server Error") });
        }
        return response.json();
    })
    .then(data => {
        if (data.status === "success") {
            displayResults(data);
        } else {
            throw new Error(data.message || "Unknown error occurred.");
        }
    })
    .catch(error => {
        console.error("Inference failed:", error);
        alert(`Evaluation Error: ${error.message}`);
        
        // Reset to placeholder state
        document.getElementById("loading-state").classList.add("hidden");
        document.getElementById("results-placeholder").classList.remove("hidden");
    });
}

// Display predictions in the dashboard UI
function displayResults(data) {
    // 1. Hide loader, show results
    document.getElementById("loading-state").classList.add("hidden");
    document.getElementById("results-workspace").classList.remove("hidden");
    document.getElementById("previews-container").classList.remove("hidden");

    // 2. Set Preview Images
    document.getElementById("original-preview").src = data.original_image_url;
    document.getElementById("clean-preview").src = data.clean_image_url;

    const predictions = data.predictions;
    const modelKeys = Object.keys(predictions);

    // 3. Update Model Cards
    modelKeys.forEach(modelName => {
        const pred = predictions[modelName];
        
        // Update Verdict Badge
        const badge = document.getElementById(`badge-${modelName}`);
        badge.innerText = pred.label;
        badge.className = `verdict-badge ${pred.label.toLowerCase()}`;
        
        // Update Confidence Percentage and Progress bar width
        document.getElementById(`pct-${modelName}`).innerText = `${pred.confidence}%`;
        document.getElementById(`fill-${modelName}`).style.width = `${pred.confidence}%`;
        
        // Update Latency text
        document.getElementById(`latency-${modelName}`).innerText = `${pred.latency_ms} ms`;
        
        // Update Saliency Map Image src
        document.getElementById(`saliency-${modelName}`).src = pred.saliency_url;
        
        // Update Overlay clean image (so hover details show clean lesion on same sizing)
        document.getElementById(`overlay-${modelName}`).src = data.clean_image_url;
    });

    // 4. Update Charts
    updateCharts(predictions);
}

// Create/Update latency and probability comparison charts via Chart.js
function updateCharts(predictions) {
    const models = ['mobilenetv2', 'densenet121', 'resnet50', 'nasnetmobile'];
    const modelLabels = ['MobileNetV2', 'DenseNet121', 'ResNet50', 'NASNetMobile'];
    
    const latencies = models.map(m => predictions[m].latency_ms);
    const probabilities = models.map(m => predictions[m].probability * 100);

    // Set chart styling variables matching CSS dark theme
    Chart.defaults.color = '#94a3b8'; // text-muted
    Chart.defaults.font.family = "'Inter', sans-serif";
    
    // Destroy previous latency chart
    if (latencyChartInstance) {
        latencyChartInstance.destroy();
    }

    // Render Latency Chart
    const ctxLatency = document.getElementById('latencyChart').getContext('2d');
    latencyChartInstance = new Chart(ctxLatency, {
        type: 'bar',
        data: {
            labels: modelLabels,
            datasets: [{
                label: 'Inference Latency (ms)',
                data: latencies,
                backgroundColor: [
                    'rgba(6, 182, 212, 0.4)', // cyan
                    'rgba(6, 182, 212, 0.4)',
                    'rgba(139, 92, 246, 0.4)', // purple for heavier models
                    'rgba(6, 182, 212, 0.4)'
                ],
                borderColor: [
                    '#06b6d4',
                    '#06b6d4',
                    '#8b5cf6',
                    '#06b6d4'
                ],
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    title: { display: true, text: 'Latency (ms)' }
                }
            }
        }
    });

    // Destroy previous probability chart
    if (probabilityChartInstance) {
        probabilityChartInstance.destroy();
    }

    // Render Probability Chart
    const ctxProbability = document.getElementById('probabilityChart').getContext('2d');
    probabilityChartInstance = new Chart(ctxProbability, {
        type: 'bar',
        data: {
            labels: modelLabels,
            datasets: [{
                label: 'Melanoma Probability (%)',
                data: probabilities,
                backgroundColor: probabilities.map(p => 
                    p >= 50 ? 'rgba(244, 63, 94, 0.4)' : 'rgba(16, 185, 129, 0.4)'
                ),
                borderColor: probabilities.map(p => 
                    p >= 50 ? '#f43f5e' : '#10b981'
                ),
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    title: { display: true, text: 'Melanoma Probability (%)' }
                }
            }
        }
    });
}
