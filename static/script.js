document.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const predictBtn = document.getElementById('predict-btn');
    const clearBtn = document.getElementById('clear-btn');
    
    const predictedDigitEl = document.getElementById('predicted-digit');
    const confidenceValueEl = document.getElementById('confidence-value');
    const probabilitiesBarsEl = document.getElementById('probabilities-bars');
    const statusMessageEl = document.getElementById('status-message');
    const predictionResultEl = document.querySelector('.prediction-result');

    // Setup canvas context
    // The background is CSS (black), but we leave canvas transparent or fill with black
    // Let's explicitly fill it with black initially so that base64 has a background
    // wait, we can also just leave it transparent and handle it in python.
    // Given our python code extracts alpha channel, we don't need to fill black.
    // Actually, drawing on canvas in JS by default has transparent background (rgba(0,0,0,0)).
    // Let's make sure it's black so there's no alpha channel issues if we prefer RGB.
    // The python code handles alpha channel gracefully, so either way is fine.
    // Let's fill it with black to be safe.
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    ctx.lineWidth = 18;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'white';

    let isDrawing = false;
    let hasDrawn = false; // To track if the user actually drew something

    // Initialize probabilities UI
    initProbabilities();

    // Mouse Events
    canvas.addEventListener('mousedown', startPosition);
    canvas.addEventListener('mouseup', endPosition);
    canvas.addEventListener('mouseout', endPosition);
    canvas.addEventListener('mousemove', draw);

    // Touch Events
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault(); // Prevent scrolling
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousedown', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    });

    canvas.addEventListener('touchend', (e) => {
        e.preventDefault();
        const mouseEvent = new MouseEvent('mouseup', {});
        canvas.dispatchEvent(mouseEvent);
    });

    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const mouseEvent = new MouseEvent('mousemove', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    });

    function getMousePos(canvas, evt) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: (evt.clientX - rect.left) * (canvas.width / rect.width),
            y: (evt.clientY - rect.top) * (canvas.height / rect.height)
        };
    }

    function startPosition(e) {
        isDrawing = true;
        draw(e);
    }

    function endPosition() {
        isDrawing = false;
        ctx.beginPath(); // Reset path so next click doesn't connect
    }

    function draw(e) {
        if (!isDrawing) return;
        
        const pos = getMousePos(canvas, e);
        
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
        
        hasDrawn = true;
        hideStatus();
    }

    // Clear Canvas
    clearBtn.addEventListener('click', () => {
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.beginPath();
        hasDrawn = false;
        
        // Reset UI
        predictedDigitEl.textContent = '?';
        confidenceValueEl.textContent = '--%';
        confidenceValueEl.className = 'confidence-value';
        initProbabilities();
        hideStatus();
        
        predictionResultEl.classList.remove('animate');
    });

    // Predict Digit
    predictBtn.addEventListener('click', async () => {
        if (!hasDrawn) {
            showStatus('Please draw a digit first.', 'error');
            return;
        }

        // Change button state
        const originalText = predictBtn.textContent;
        predictBtn.textContent = 'Predicting...';
        predictBtn.disabled = true;
        
        try {
            // Get base64 representation of the canvas
            const dataURL = canvas.toDataURL('image/png');
            
            // Send to backend
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ image: dataURL })
            });
            
            const result = await response.json();
            
            if (!response.ok) {
                throw new Error(result.error || 'Prediction failed');
            }
            
            // Update UI
            updatePredictionUI(result);
            
        } catch (error) {
            showStatus(error.message || 'Unable to make prediction. Please try again.', 'error');
        } finally {
            predictBtn.textContent = originalText;
            predictBtn.disabled = false;
        }
    });

    function updatePredictionUI(result) {
        const { digit, confidence, probabilities } = result;
        
        // Update main digit with animation
        predictionResultEl.classList.remove('animate');
        // Trigger reflow
        void predictionResultEl.offsetWidth;
        predictionResultEl.classList.add('animate');
        
        predictedDigitEl.textContent = digit;
        
        // Update confidence
        confidenceValueEl.textContent = `${confidence}%`;
        if (confidence < 70) {
            confidenceValueEl.className = 'confidence-value low';
            showStatus(`The model is not very confident. Try drawing the digit more clearly.`, 'warning');
        } else {
            confidenceValueEl.className = 'confidence-value';
            hideStatus();
        }
        
        // Update probability bars
        updateProbabilities(probabilities, digit);
    }

    function initProbabilities() {
        probabilitiesBarsEl.innerHTML = '';
        for (let i = 0; i < 10; i++) {
            const row = document.createElement('div');
            row.className = 'prob-row';
            row.id = `prob-row-${i}`;
            
            row.innerHTML = `
                <div class="prob-digit">${i}</div>
                <div class="prob-bar-container">
                    <div class="prob-bar" id="prob-bar-${i}"></div>
                </div>
                <div class="prob-value" id="prob-val-${i}">0.0%</div>
            `;
            
            probabilitiesBarsEl.appendChild(row);
        }
    }

    function updateProbabilities(probs, activeDigit) {
        for (let i = 0; i < 10; i++) {
            const prob = probs[i] || 0;
            const bar = document.getElementById(`prob-bar-${i}`);
            const val = document.getElementById(`prob-val-${i}`);
            const row = document.getElementById(`prob-row-${i}`);
            
            // Update bar width
            setTimeout(() => {
                bar.style.width = `${Math.max(1, prob)}%`;
            }, i * 50); // Stagger animation slightly
            
            // Update text
            val.textContent = `${prob.toFixed(1)}%`;
            
            // Highlight predicted
            if (i === activeDigit) {
                row.classList.add('active');
            } else {
                row.classList.remove('active');
            }
        }
    }

    function showStatus(message, type) {
        statusMessageEl.textContent = message;
        statusMessageEl.className = `status-message ${type}`;
        statusMessageEl.classList.remove('hidden');
    }

    function hideStatus() {
        statusMessageEl.classList.add('hidden');
    }
});
