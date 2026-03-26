/* ============================================
   NeuroViz — Perceptron Visualization
   Interactive single-neuron classifier with
   animated training and decision boundary
   ============================================ */

NeuroViz.register({
    id: 'perceptron',
    name: 'Perceptron',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        let w1 = 0.5, w2 = -0.3, bias = 0.1;
        let learningRate = 0.1;
        let activationFn = 'step';
        let datasetName = 'linear';
        let points = [];
        let dragPoint = null;
        let selectedNeuron = false;
        let epoch = 0;
        let trainingActive = false;
        let trainStepQueue = 0;
        let trainingHistory = [];  // loss per epoch
        let forwardPassAnim = null; // { progress, inputX, inputY, output }
        let weightUpdateAnim = null; // { progress, dw1, dw2, db }
        let lastTrainPointIdx = -1;

        // Neuron layout positions (in screen coords, set on resize)
        let neuronLayout = {};

        // ---- Activation functions ----
        const activations = {
            step: x => x >= 0 ? 1 : 0,
            sigmoid: x => 1 / (1 + Math.exp(-x)),
            tanh: x => Math.tanh(x)
        };

        const activationDerivatives = {
            step: x => 0,
            sigmoid: x => { const s = activations.sigmoid(x); return s * (1 - s); },
            tanh: x => 1 - Math.tanh(x) ** 2
        };

        // ---- Helpers ----
        function predict(x1, x2) {
            const z = w1 * x1 + w2 * x2 + bias;
            return activations[activationFn](z);
        }

        function weightedSum(x1, x2) {
            return w1 * x1 + w2 * x2 + bias;
        }

        function computeLoss() {
            if (points.length === 0) return 0;
            let loss = 0;
            for (const p of points) {
                const pred = predict(p.x, p.y);
                const target = p.label;
                if (activationFn === 'step') {
                    loss += (pred !== target) ? 1 : 0;
                } else {
                    const eps = 1e-7;
                    const clipped = math.clamp(pred, eps, 1 - eps);
                    loss += -(target * Math.log(clipped) + (1 - target) * Math.log(1 - clipped));
                }
            }
            return loss / points.length;
        }

        function generateDataset() {
            switch (datasetName) {
                case 'linear': points = data.linear(80, 0.12); break;
                case 'circles': points = data.circles(50, 0.08); break;
                case 'xor': points = data.xor(40, 0.08); break;
                case 'custom': points = []; break;
                default: points = data.linear(80, 0.12);
            }
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            tf = createTransform(W, H, { xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 50 });

            // Layout neuron diagram positions
            const cx = W - 140;
            const cy = H / 2;
            neuronLayout = {
                inputX1: { x: cx - 120, y: cy - 50 },
                inputX2: { x: cx - 120, y: cy + 50 },
                neuron: { x: cx, y: cy },
                output: { x: cx + 100, y: cy },
                radius: 22
            };
        }
        this._doResize = doResize;

        // ---- Training step ----
        function trainStep() {
            if (points.length === 0) return;

            // Shuffle and iterate through all points
            const indices = Array.from({ length: points.length }, (_, i) => i);
            for (let i = indices.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [indices[i], indices[j]] = [indices[j], indices[i]];
            }

            let totalUpdate = { dw1: 0, dw2: 0, db: 0 };

            for (const idx of indices) {
                const p = points[idx];
                const z = weightedSum(p.x, p.y);
                const pred = activations[activationFn](z);
                const target = p.label;
                const error = target - pred;

                let gradient;
                if (activationFn === 'step') {
                    gradient = error;
                } else {
                    gradient = error * activationDerivatives[activationFn](z);
                }

                const dw1 = learningRate * gradient * p.x;
                const dw2 = learningRate * gradient * p.y;
                const db = learningRate * gradient;

                w1 += dw1;
                w2 += dw2;
                bias += db;

                totalUpdate.dw1 += dw1;
                totalUpdate.dw2 += dw2;
                totalUpdate.db += db;
            }

            epoch++;
            const loss = computeLoss();
            trainingHistory.push(loss);
            if (trainingHistory.length > 500) trainingHistory.splice(0, trainingHistory.length - 300);

            // Trigger weight update animation
            weightUpdateAnim = { progress: 0, dw1: totalUpdate.dw1, dw2: totalUpdate.dw2, db: totalUpdate.db };

            // Pick a random point for forward pass animation
            lastTrainPointIdx = indices[0];
            forwardPassAnim = {
                progress: 0,
                inputX: points[lastTrainPointIdx].x,
                inputY: points[lastTrainPointIdx].y,
                output: predict(points[lastTrainPointIdx].x, points[lastTrainPointIdx].y)
            };

            // Update slider displays
            w1Slider._setValue(w1.toFixed(2));
            w2Slider._setValue(w2.toFixed(2));
            biasSlider._setValue(bias.toFixed(2));
        }

        // ---- Drawing ----
        function drawDecisionBoundary() {
            // Render as a heatmap grid
            const res = 60;
            const cellW = (tf.plotW) / res;
            const cellH = (tf.plotH) / res;

            for (let i = 0; i < res; i++) {
                for (let j = 0; j < res; j++) {
                    const dx = tf.toDataX(tf.padding + (i + 0.5) * cellW);
                    const dy = tf.toDataY(tf.padding + (j + 0.5) * cellH);
                    const pred = predict(dx, dy);
                    const sx = tf.padding + i * cellW;
                    const sy = tf.padding + j * cellH;

                    const t = math.clamp(pred, 0, 1);
                    const r = Math.round(math.lerp(0, 255, t));
                    const g = Math.round(math.lerp(229, 45, t));
                    const b = Math.round(math.lerp(255, 120, t));
                    ctx.fillStyle = `rgba(${r},${g},${b},0.12)`;
                    ctx.fillRect(sx, sy, cellW + 1, cellH + 1);
                }
            }

            // Draw the actual decision boundary line
            // z = w1*x + w2*y + b = 0  =>  y = -(w1*x + b) / w2
            if (Math.abs(w2) > 0.001) {
                const x1 = -1.5, x2 = 1.5;
                const y1 = -(w1 * x1 + bias) / w2;
                const y2 = -(w1 * x2 + bias) / w2;
                draw.glowLine(ctx, tf.toScreenX(x1), tf.toScreenY(y1), tf.toScreenX(x2), tf.toScreenY(y2), colors.yellow, 2.5, 15);
            } else if (Math.abs(w1) > 0.001) {
                // Vertical line: x = -b / w1
                const x = -bias / w1;
                draw.glowLine(ctx, tf.toScreenX(x), tf.toScreenY(-1.5), tf.toScreenX(x), tf.toScreenY(1.5), colors.yellow, 2.5, 15);
            }
        }

        function drawDataPoints() {
            for (let i = 0; i < points.length; i++) {
                const p = points[i];
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                const isLast = (i === lastTrainPointIdx && forwardPassAnim && forwardPassAnim.progress < 1);
                draw.dataPoint(ctx, sx, sy, p.label, { radius: isLast ? 7 : 5, glow: isLast });
            }
        }

        function drawNeuronDiagram(t) {
            const nl = neuronLayout;
            const nr = nl.radius;

            // Background glass panel
            ctx.save();
            ctx.globalAlpha = 0.7;
            draw.roundRect(ctx, nl.neuron.x - 170, nl.neuron.y - 100, 320, 200, 12, 'rgba(6,6,15,0.85)', 'rgba(255,255,255,0.06)');
            ctx.restore();

            // Title
            draw.text(ctx, 'NEURON', nl.neuron.x, nl.neuron.y - 82, { color: colors.muted, size: 9, weight: '600', mono: true });

            // Connections with weights
            const w1Color = w1 >= 0 ? colors.cyan : colors.magenta;
            const w2Color = w2 >= 0 ? colors.cyan : colors.magenta;

            draw.connection(ctx, nl.inputX1.x + nr, nl.inputX1.y, nl.neuron.x - nr, nl.neuron.y, {
                weight: w1, color: w1Color,
                pulse: !!forwardPassAnim,
                pulseProgress: forwardPassAnim ? math.clamp(forwardPassAnim.progress * 2, 0, 1) : 0
            });
            draw.connection(ctx, nl.inputX2.x + nr, nl.inputX2.y, nl.neuron.x - nr, nl.neuron.y, {
                weight: w2, color: w2Color,
                pulse: !!forwardPassAnim,
                pulseProgress: forwardPassAnim ? math.clamp(forwardPassAnim.progress * 2 - 0.1, 0, 1) : 0
            });

            // Output connection
            const outPulseProgress = forwardPassAnim ? math.clamp(forwardPassAnim.progress * 2 - 1, 0, 1) : 0;
            draw.connection(ctx, nl.neuron.x + nr, nl.neuron.y, nl.output.x - nr, nl.output.y, {
                weight: 0.6, color: colors.green,
                pulse: !!forwardPassAnim && forwardPassAnim.progress > 0.5,
                pulseProgress: outPulseProgress
            });

            // Weight labels
            const midX1 = (nl.inputX1.x + nl.neuron.x) / 2;
            const midY1 = (nl.inputX1.y + nl.neuron.y) / 2 - 12;
            draw.text(ctx, `w₁=${w1.toFixed(2)}`, midX1, midY1, { color: w1Color, size: 10, mono: true });

            const midX2 = (nl.inputX2.x + nl.neuron.x) / 2;
            const midY2 = (nl.inputX2.y + nl.neuron.y) / 2 + 14;
            draw.text(ctx, `w₂=${w2.toFixed(2)}`, midX2, midY2, { color: w2Color, size: 10, mono: true });

            // Bias label
            draw.text(ctx, `b=${bias.toFixed(2)}`, nl.neuron.x, nl.neuron.y + nr + 16, { color: colors.purple, size: 10, mono: true });

            // Input neurons
            const inputAct1 = forwardPassAnim ? forwardPassAnim.inputX : 0;
            const inputAct2 = forwardPassAnim ? forwardPassAnim.inputY : 0;
            draw.neuron(ctx, nl.inputX1.x, nl.inputX1.y, nr - 4, {
                activation: inputAct1, color: colors.cyan, label: 'x₁', glow: !!forwardPassAnim
            });
            draw.neuron(ctx, nl.inputX2.x, nl.inputX2.y, nr - 4, {
                activation: inputAct2, color: colors.cyan, label: 'x₂', glow: !!forwardPassAnim
            });

            // Main neuron
            const z = forwardPassAnim ? weightedSum(forwardPassAnim.inputX, forwardPassAnim.inputY) : 0;
            const act = forwardPassAnim ? activations[activationFn](z) : 0;
            draw.neuron(ctx, nl.neuron.x, nl.neuron.y, nr, {
                activation: act, color: colors.yellow, label: 'σ', glow: selectedNeuron, selected: selectedNeuron
            });

            // Output neuron
            draw.neuron(ctx, nl.output.x, nl.output.y, nr - 4, {
                activation: act, color: colors.green, label: 'ŷ'
            });

            // Show computation if forward pass is active
            if (forwardPassAnim && forwardPassAnim.progress > 0.3 && forwardPassAnim.progress < 0.95) {
                const zVal = weightedSum(forwardPassAnim.inputX, forwardPassAnim.inputY);
                draw.text(ctx, `z = ${zVal.toFixed(3)}`, nl.neuron.x, nl.neuron.y - nr - 14, {
                    color: colors.yellow, size: 10, mono: true
                });
            }

            // Show output value
            if (forwardPassAnim && forwardPassAnim.progress > 0.8) {
                draw.text(ctx, `ŷ = ${act.toFixed(3)}`, nl.output.x, nl.output.y - nr - 12, {
                    color: colors.green, size: 10, mono: true
                });
            }
        }

        function drawLossChart() {
            if (trainingHistory.length < 2) return;
            ctx.save();
            const chartW = 160, chartH = 90;
            const chartX = 8, chartY = H - chartH - 8;
            ctx.translate(chartX, chartY);
            draw.miniChart(ctx, trainingHistory.slice(-100), {
                width: chartW, height: chartH, color: colors.orange, label: 'LOSS'
            });
            ctx.restore();

            // Epoch counter
            draw.text(ctx, `Epoch: ${epoch}`, 88, H - chartH - 20, {
                color: colors.muted, size: 10, mono: true
            });
        }

        function render(timestamp) {
            draw.clear(ctx);

            // Background grid
            draw.grid(ctx, W, H, 40);

            // Decision boundary heatmap + line
            drawDecisionBoundary();

            // Axes
            draw.axes(ctx, W / 2 - 60, H / 2, tf.plotW, tf.plotH, {
                xLabel: 'x₁', yLabel: 'x₂', range: [-1.5, 1.5]
            });

            // Data points
            drawDataPoints();

            // Update forward pass animation
            if (forwardPassAnim) {
                forwardPassAnim.progress += 0.015;
                if (forwardPassAnim.progress > 1.5) forwardPassAnim = null;
            }

            // Update weight update animation
            if (weightUpdateAnim) {
                weightUpdateAnim.progress += 0.02;
                if (weightUpdateAnim.progress > 1) weightUpdateAnim = null;
            }

            // Neuron diagram
            drawNeuronDiagram(timestamp);

            // Loss chart
            drawLossChart();

            // Training info overlay
            if (trainingActive || epoch > 0) {
                const accuracy = points.length > 0
                    ? points.filter(p => Math.round(predict(p.x, p.y)) === p.label).length / points.length
                    : 0;
                draw.text(ctx, `Accuracy: ${(accuracy * 100).toFixed(1)}%`, W - 140, 20, {
                    color: accuracy > 0.9 ? colors.green : colors.orange, size: 12, mono: true, align: 'center'
                });
            }

            // Continue training if active
            if (trainingActive) {
                trainStepQueue++;
                if (trainStepQueue >= 3) { // Train every 3 frames for smooth animation
                    trainStep();
                    trainStepQueue = 0;
                }
            }
        }

        // ---- Build Controls ----
        const paramSection = ui.section('Parameters');
        const w1Slider = ui.slider('Weight w₁', { min: -3, max: 3, value: w1, step: 0.01, onChange: v => { w1 = v; } });
        const w2Slider = ui.slider('Weight w₂', { min: -3, max: 3, value: w2, step: 0.01, onChange: v => { w2 = v; } });
        const biasSlider = ui.slider('Bias b', { min: -3, max: 3, value: bias, step: 0.01, onChange: v => { bias = v; } });
        const lrSlider = ui.slider('Learning Rate', { min: 0.001, max: 1, value: learningRate, step: 0.001, onChange: v => { learningRate = v; } });
        paramSection.append(w1Slider, w2Slider, biasSlider, lrSlider);

        const actSection = ui.section('Activation');
        const actSelect = ui.select('Function', {
            options: [
                { value: 'step', label: 'Step' },
                { value: 'sigmoid', label: 'Sigmoid' },
                { value: 'tanh', label: 'Tanh' }
            ],
            value: activationFn,
            onChange: v => { activationFn = v; }
        });
        actSection.append(actSelect);

        const dataSection = ui.section('Dataset');
        const dataSelect = ui.select('Dataset', {
            options: [
                { value: 'linear', label: 'Linear' },
                { value: 'circles', label: 'Circles' },
                { value: 'xor', label: 'XOR' },
                { value: 'custom', label: 'Custom (click)' }
            ],
            value: datasetName,
            onChange: v => {
                datasetName = v;
                generateDataset();
                resetTraining();
            }
        });
        dataSection.append(dataSelect);

        const trainSection = ui.section('Training');
        const playback = ui.playback({
            onPlay: () => { trainingActive = true; },
            onPause: () => { trainingActive = false; },
            onStep: () => { trainStep(); },
            onReset: () => { resetTraining(); }
        });
        const randomizeBtn = ui.button('Randomize Weights', {
            onClick: () => {
                w1 = (Math.random() - 0.5) * 2;
                w2 = (Math.random() - 0.5) * 2;
                bias = (Math.random() - 0.5) * 2;
                w1Slider._setValue(w1.toFixed(2));
                w2Slider._setValue(w2.toFixed(2));
                biasSlider._setValue(bias.toFixed(2));
            },
            variant: 'default'
        });
        const clearBtn = ui.button('Clear Points', {
            onClick: () => { points = []; resetTraining(); },
            variant: 'danger'
        });
        trainSection.append(playback, ui.buttonGroup([randomizeBtn, clearBtn]));

        controls.append(paramSection, actSection, dataSection, trainSection);

        function resetTraining() {
            trainingActive = false;
            playback._setPlaying(false);
            epoch = 0;
            trainingHistory = [];
            forwardPassAnim = null;
            weightUpdateAnim = null;
            lastTrainPointIdx = -1;
            trainStepQueue = 0;
        }

        // ---- Build Info Panel ----
        info.appendChild(ui.info(
            'The <strong>Perceptron</strong> is the simplest neural network — a single artificial neuron that learns a linear decision boundary to classify data into two classes.',
            [
                {
                    title: 'History',
                    content: 'Invented by Frank Rosenblatt in 1958, the perceptron was one of the first algorithms that could learn from data. It sparked enormous excitement about AI.'
                },
                {
                    title: 'How It Works',
                    list: [
                        'Computes a weighted sum of inputs: z = w₁x₁ + w₂x₂ + b',
                        'Applies an activation function: ŷ = σ(z)',
                        'The decision boundary is the line where z = 0',
                        'Weights update proportionally to the error'
                    ]
                },
                {
                    title: 'Limitations',
                    content: 'A single perceptron can only learn <strong>linearly separable</strong> patterns. It famously cannot learn XOR — this limitation, highlighted by Minsky & Papert (1969), led to the first "AI winter".'
                },
                {
                    title: 'Interaction',
                    list: [
                        'Left-click on the plot to add class 0 (cyan) points',
                        'Right-click to add class 1 (magenta) points',
                        'Click the neuron in the diagram to see its math',
                        'Drag weight sliders to see the boundary move in real-time',
                        'Use the train button to watch the perceptron learn'
                    ]
                }
            ]
        ));

        // ---- Build Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Perceptron Equation',
            'z = \\mathbf{w} \\cdot \\mathbf{x} + b = w_1 x_1 + w_2 x_2 + b',
            'The weighted sum of inputs plus bias.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Activation Functions',
            '\\sigma(z) = \\begin{cases} \\text{step:} & \\mathbb{1}[z \\geq 0] \\\\ \\text{sigmoid:} & \\frac{1}{1+e^{-z}} \\\\ \\text{tanh:} & \\tanh(z) \\end{cases}',
            'Determines the output given the weighted sum.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Decision Boundary',
            'w_1 x_1 + w_2 x_2 + b = 0 \\implies x_2 = -\\frac{w_1}{w_2} x_1 - \\frac{b}{w_2}',
            'The boundary is a line in 2D space. Points on one side are class 0, the other class 1.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Perceptron Learning Rule',
            '\\Delta w_i = \\eta \\cdot (y - \\hat{y}) \\cdot x_i',
            'Weights adjust proportionally to the error (y - ŷ), the learning rate η, and the input value.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Weight Update',
            '\\mathbf{w}^{(t+1)} = \\mathbf{w}^{(t)} + \\eta (y - \\hat{y}) \\mathbf{x}',
            'Each misclassified point nudges the decision boundary toward correct classification.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Cross-Entropy Loss',
            '\\mathcal{L} = -\\frac{1}{N} \\sum_{i=1}^{N} \\left[ y_i \\ln \\hat{y}_i + (1-y_i) \\ln (1-\\hat{y}_i) \\right]',
            'Used when the activation is sigmoid or tanh. Measures how far predictions are from true labels.'
        ));

        // ---- Canvas Interaction ----
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check if clicked on main neuron
            const nl = neuronLayout;
            if (math.dist(mx, my, nl.neuron.x, nl.neuron.y) < nl.radius + 5) {
                selectedNeuron = !selectedNeuron;
                if (selectedNeuron) {
                    const z = weightedSum(
                        forwardPassAnim ? forwardPassAnim.inputX : 0,
                        forwardPassAnim ? forwardPassAnim.inputY : 0
                    );
                    tooltip.show(e.clientX, e.clientY, 'Perceptron Neuron',
                        `z = ${w1.toFixed(3)} \\cdot x_1 + ${w2.toFixed(3)} \\cdot x_2 + ${bias.toFixed(3)} = ${z.toFixed(3)}`
                    );
                } else {
                    tooltip.hide();
                }
                return;
            }

            // Otherwise add data point (class 0)
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                points.push({ x: dx, y: dy, label: 0 });
            }
            tooltip.hide();
            selectedNeuron = false;
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                points.push({ x: dx, y: dy, label: 1 });
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check hover over neurons for cursor
            const nl = neuronLayout;
            if (math.dist(mx, my, nl.neuron.x, nl.neuron.y) < nl.radius + 5) {
                canvas.style.cursor = 'pointer';
            } else {
                const dx = tf.toDataX(mx);
                const dy = tf.toDataY(my);
                if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                    canvas.style.cursor = 'crosshair';
                } else {
                    canvas.style.cursor = 'default';
                }
            }

            // Hover over data point
            for (const p of points) {
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                if (math.dist(mx, my, sx, sy) < 8) {
                    const z = weightedSum(p.x, p.y);
                    const pred = activations[activationFn](z);
                    tooltip.show(e.clientX, e.clientY, `Point (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`,
                        `z = ${z.toFixed(3)},\\; \\hat{y} = ${pred.toFixed(3)},\\; y = ${p.label}`
                    );
                    return;
                }
            }

            if (!selectedNeuron) tooltip.hide();
        });

        // ---- Init ----
        generateDataset();
        doResize();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },

    resize() {
        if (this._doResize) this._doResize();
    }
});
