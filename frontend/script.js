// Store best algo globally for download
let _bestAlgoName = null;

function downloadBestAugmentedCSV() {
    if (!_bestAlgoName) {
        alert("No best algorithm found. Please run evaluation first.");
        return;
    }
    const link = document.createElement('a');
    link.href = `/download/${encodeURIComponent(_bestAlgoName)}`;
    link.download = `${_bestAlgoName}_augmented.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}

document.getElementById('btn-evaluate').addEventListener('click', async () => {
    const fileInput = document.getElementById('csvFile');
    if (!fileInput.files[0]) {
        alert("Please select a file first.");
        return;
    }

    // Show Loader
    document.getElementById('loader').classList.remove('hidden');
    document.getElementById('btn-evaluate').disabled = true;

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    try {
        const response = await fetch('/evaluate', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Error: ${response.statusText}`);
        }

        const data = await response.json();
        if (!data) {
            alert("Server returned empty response.");
            return;
        }

        // Hide Loader
        document.getElementById('loader').classList.add('hidden');
        
        // Populate Data
        populateResults(data.sdqi_results || []);
        populateFeatures(data.feature_summary);
        populateConclusion(data);

        // Show Next Step
        showStep(2);

    } catch (err) {
        alert(err.message);
        document.getElementById('loader').classList.add('hidden');
        document.getElementById('btn-evaluate').disabled = false;
    }
});

function showStep(stepId) {
    // Hide all
    // document.querySelectorAll('.step').forEach(el => el.classList.add('hidden'));
    // Actually, prompt implies sequential flow, maybe keep previous visible?
    // "GUI FLOW (STRICT): SCREEN 1... SCREEN 2..."
    // Let's just reveal them to create a scrolling report effect OR switch. 
    // "Switching screens" usually means hiding others.
    
    document.querySelectorAll('.step').forEach(el => el.classList.add('hidden'));
    document.getElementById(`step-${stepId}`).classList.remove('hidden');
}

function populateResults(results) {
    const tbody = document.querySelector('#results-table tbody');
    tbody.innerHTML = '';
    if (!results || results.length === 0) {
        tbody.innerHTML = "<tr><td colspan='5'>No augmentation results generated.</td></tr>";
        return;
    }
    // Sort by SDQI descending
    results.sort((a, b) => b.sdqi - a.sdqi);

    results.forEach(row => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${row.augmentation_name}</td>
            <td class="${getColorClass(row.fidelity)}">${row.fidelity.toFixed(3)}</td>
            <td class="${getColorClass(row.utility)}">${row.utility.toFixed(3)}</td>
            <td class="${getColorClass(row.privacy)}">${row.privacy.toFixed(3)}</td>
            <td><strong>${row.sdqi.toFixed(3)}</strong></td>
        `;
        tbody.appendChild(tr);
    });
}

function getColorClass(score) {
    if (score > 0.7) return 'good-score';
    if (score < 0.4) return 'bad-score';
    return '';
}

function populateFeatures(summary) {
    const container = document.getElementById('feature-summary');

    if (!summary || !summary.feature_importance) {
        container.innerHTML = "<p>Feature importance data not available.</p>";
        return;
    }

    let html = `
        <p><strong>Rows:</strong> ${summary.n_rows} | <strong>Features:</strong> ${summary.n_features}</p>
        <p><strong>Target Column:</strong> ${summary.target_col}</p>

        <h3>Feature Importance</h3>
        <canvas id="featureChart" height="120"></canvas>
    `;

    container.innerHTML = html;

    const labels = Object.keys(summary.feature_importance);
    const values = Object.values(summary.feature_importance);

    new Chart(document.getElementById("featureChart"), {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                label: "Importance Score",
                data: values,
                backgroundColor: [
                    "#ff6384",
                    "#36a2eb",
                    "#ffce56",
                    "#4bc0c0",
                    "#9966ff",
                    "#ff9f40"
                ]
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function populateConclusion(data) {
    if (!data || !data.xai_explanations) return;
    const bestAlgo = data.best_augmentation;
    _bestAlgoName = bestAlgo; // store globally for download
    const report = data.xai_explanations.final_conclusion;
    
    document.getElementById('best-algo-name').textContent = bestAlgo;
    document.getElementById('best-algo-reason').textContent = report.reasoning || "No reasoning available.";
    
    // Per algo explanations
    const xaiDiv = document.getElementById('xai-container');
    xaiDiv.innerHTML = '';
    
    // Just show best algo details? Or all? "For EACH augmentation... produce explanation"
    // "SCREEN 4... Which augmentation is BEST... Why it is best"
    // "Additionally... Product Per-augmentation explanation"
    
    // Let's list Best first, then others.
    
    for (const [algo, expl] of Object.entries(data.xai_explanations)) {
        if (algo === 'final_conclusion') continue;
        
        const div = document.createElement('div');
        div.style.marginBottom = "20px";
        div.innerHTML = `
            <h4>${algo} Analysis</h4>
            <p>${expl.summary}</p>
        `;
        
        if (algo === bestAlgo) {
            div.style.border = "2px solid #2563eb";
            div.style.padding = "10px";
            xaiDiv.prepend(div);
        } else {
            xaiDiv.appendChild(div);
        }
    }
}