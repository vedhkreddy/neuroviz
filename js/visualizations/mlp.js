/* ============================================
   NeuroViz — Multi-Layer Perceptron (MLP)
   Full network with real training, animated
   forward/backprop, and decision boundary
   ============================================ */

NeuroViz.register({
    id: 'mlp',
    name: 'Multi-Layer Perceptron',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- Canvas & State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        // Network architecture
        let architecture = [2, 6, 4, 2]; // input, hidden1, hidden2, output
        let activationFn = 'relu';
        let learningRate = 0.03;
        let datasetName = 'spiral';
        let batchSize = 16;

        // Network weights and state
        let network = null; // { weights: [], biases: [], activations: [], preActivations: [], gradients: {} }
        let points = [];
        let epoch = 0;
        let trainingActive = false;
        let lossHistory = [];
        let accuracyHistory = [];

        // Animation state
        let forwardPulses = []; // { layer, neuronFrom, neuronTo, progress, color }
        let backpropPulses = [];
        let animPhase = 'idle'; // idle, forward, backward
        let animTimer = 0;
        let selectedNeuron = null; // { layer, index }
        let selectedConnection = null; // { fromLayer, fromIdx, toLayer, toIdx }
        let hoverNeuron = null;
        let hoverConnection = null;

        // Decision boundary cache
        let boundaryImageData = null;
        let boundaryNeedsUpdate = true;
        let boundaryCanvas = null;
        let boundaryCtx = null;

        // ---- Activation Functions ----
        const activations = {
            relu: x => Math.max(0, x),
            sigmoid: x => 1 / (1 + Math.exp(-math.clamp(x, -500, 500))),
            tanh: x => Math.tanh(x)
        };

        const activationDerivs = {
            relu: x => x > 0 ? 1 : 0,
            sigmoid: x => { const s = activations.sigmoid(x); return s * (1 - s); },
            tanh: x => 1 - Math.tanh(x) ** 2
        };

        // ---- Network Initialization ----
        function initNetwork() {
            network = { weights: [], biases: [], activations: [], preActivations: [], gradW: [], gradB: [] };

            for (let l = 0; l < architecture.length - 1; l++) {
                const fanIn = architecture[l];
                const fanOut = architecture[l + 1];
                // He initialization for ReLU, Xavier for others
                const scale = activationFn === 'relu'
                    ? Math.sqrt(2.0 / fanIn)
                    : Math.sqrt(2.0 / (fanIn + fanOut));

                const W = [];
                for (let j = 0; j < fanOut; j++) {
                    const row = [];
                    for (let i = 0; i < fanIn; i++) {
                        row.push(math.gaussianRandom() * scale);
                    }
                    W.push(row);
                }
                network.weights.push(W);
                network.biases.push(new Array(fanOut).fill(0).map(() => math.gaussianRandom() * 0.01));
                network.gradW.push(W.map(row => row.map(() => 0)));
                network.gradB.push(new Array(fanOut).fill(0));
            }

            // Initialize activation storage
            network.activations = architecture.map(size => new Array(size).fill(0));
            network.preActivations = architecture.map(size => new Array(size).fill(0));
        }

        // ---- Forward Pass ----
        function forward(input) {
            network.activations[0] = [...input];
            network.preActivations[0] = [...input];

            for (let l = 0; l < network.weights.length; l++) {
                const W = network.weights[l];
                const b = network.biases[l];
                const prevAct = network.activations[l];
                const isOutput = (l === network.weights.length - 1);

                for (let j = 0; j < W.length; j++) {
                    let z = b[j];
                    for (let i = 0; i < prevAct.length; i++) {
                        z += W[j][i] * prevAct[i];
                    }
                    network.preActivations[l + 1][j] = z;

                    if (isOutput) {
                        // Softmax applied after
                        network.activations[l + 1][j] = z;
                    } else {
                        network.activations[l + 1][j] = activations[activationFn](z);
                    }
                }

                // Apply softmax to output layer
                if (isOutput) {
                    const logits = network.activations[l + 1];
                    const maxLogit = Math.max(...logits);
                    const exps = logits.map(v => Math.exp(v - maxLogit));
                    const sum = exps.reduce((a, b) => a + b, 0);
                    network.activations[l + 1] = exps.map(e => e / sum);
                }
            }

            return network.activations[architecture.length - 1];
        }

        // ---- Backward Pass ----
        function backward(target) {
            const numLayers = architecture.length;
            const deltas = new Array(numLayers).fill(null).map((_, i) => new Array(architecture[i]).fill(0));

            // Output layer delta (softmax + cross-entropy)
            const outputAct = network.activations[numLayers - 1];
            for (let j = 0; j < architecture[numLayers - 1]; j++) {
                deltas[numLayers - 1][j] = outputAct[j] - (j === target ? 1 : 0);
            }

            // Hidden layer deltas
            for (let l = numLayers - 2; l >= 1; l--) {
                const W_next = network.weights[l]; // weights connecting layer l to l+1
                for (let i = 0; i < architecture[l]; i++) {
                    let sum = 0;
                    for (let j = 0; j < architecture[l + 1]; j++) {
                        sum += W_next[j][i] * deltas[l + 1][j];
                    }
                    deltas[l][i] = sum * activationDerivs[activationFn](network.preActivations[l][i]);
                }
            }

            // Accumulate gradients
            for (let l = 0; l < network.weights.length; l++) {
                for (let j = 0; j < network.weights[l].length; j++) {
                    for (let i = 0; i < network.weights[l][j].length; i++) {
                        network.gradW[l][j][i] += deltas[l + 1][j] * network.activations[l][i];
                    }
                    network.gradB[l][j] += deltas[l + 1][j];
                }
            }
        }

        // ---- Update Weights ----
        function updateWeights(batchCount) {
            for (let l = 0; l < network.weights.length; l++) {
                for (let j = 0; j < network.weights[l].length; j++) {
                    for (let i = 0; i < network.weights[l][j].length; i++) {
                        network.weights[l][j][i] -= learningRate * network.gradW[l][j][i] / batchCount;
                        network.gradW[l][j][i] = 0;
                    }
                    network.biases[l][j] -= learningRate * network.gradB[l][j] / batchCount;
                    network.gradB[l][j] = 0;
                }
            }
        }

        // ---- Training Step (one epoch) ----
        function trainEpoch() {
            if (points.length === 0) return;

            // Shuffle
            const indices = Array.from({ length: points.length }, (_, i) => i);
            for (let i = indices.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [indices[i], indices[j]] = [indices[j], indices[i]];
            }

            let totalLoss = 0;
            let correct = 0;
            let batchCount = 0;

            for (let b = 0; b < indices.length; b++) {
                const p = points[indices[b]];
                const output = forward([p.x, p.y]);
                backward(p.label);
                batchCount++;

                // Cross-entropy loss
                const eps = 1e-7;
                totalLoss -= Math.log(math.clamp(output[p.label], eps, 1));

                // Accuracy
                const predicted = output.indexOf(Math.max(...output));
                if (predicted === p.label) correct++;

                // Mini-batch update
                if (batchCount >= batchSize || b === indices.length - 1) {
                    updateWeights(batchCount);
                    batchCount = 0;
                }
            }

            epoch++;
            lossHistory.push(totalLoss / points.length);
            if (lossHistory.length > 500) lossHistory.splice(0, lossHistory.length - 300);
            accuracyHistory.push(correct / points.length);
            if (accuracyHistory.length > 500) accuracyHistory.splice(0, accuracyHistory.length - 300);
            boundaryNeedsUpdate = true;

            // Trigger animation pulses periodically
            if (epoch % 5 === 0) {
                spawnForwardPulses();
                setTimeout(() => spawnBackpropPulses(), 400);
            }
        }

        // ---- Predict single point ----
        function predictPoint(x, y) {
            // Lightweight forward pass without modifying network state
            let act = [x, y];
            for (let l = 0; l < network.weights.length; l++) {
                const W = network.weights[l];
                const b = network.biases[l];
                const isOutput = (l === network.weights.length - 1);
                const newAct = [];

                for (let j = 0; j < W.length; j++) {
                    let z = b[j];
                    for (let i = 0; i < act.length; i++) {
                        z += W[j][i] * act[i];
                    }
                    newAct.push(isOutput ? z : activations[activationFn](z));
                }

                if (isOutput) {
                    const maxV = Math.max(...newAct);
                    const exps = newAct.map(v => Math.exp(v - maxV));
                    const sum = exps.reduce((a, b) => a + b, 0);
                    act = exps.map(e => e / sum);
                } else {
                    act = newAct;
                }
            }
            return act;
        }

        // ---- Animation Pulses ----
        function spawnForwardPulses() {
            forwardPulses = [];
            for (let l = 0; l < architecture.length - 1; l++) {
                for (let j = 0; j < Math.min(architecture[l + 1], 4); j++) {
                    const i = Math.floor(Math.random() * architecture[l]);
                    forwardPulses.push({
                        fromLayer: l, fromIdx: i,
                        toLayer: l + 1, toIdx: j,
                        progress: -l * 0.25,
                        color: colors.cyan
                    });
                }
            }
        }

        function spawnBackpropPulses() {
            backpropPulses = [];
            for (let l = architecture.length - 1; l > 0; l--) {
                for (let i = 0; i < Math.min(architecture[l - 1], 3); i++) {
                    const j = Math.floor(Math.random() * architecture[l]);
                    backpropPulses.push({
                        fromLayer: l, fromIdx: j,
                        toLayer: l - 1, toIdx: i,
                        progress: -(architecture.length - 1 - l) * 0.25,
                        color: colors.magenta
                    });
                }
            }
        }

        // ---- Layout Helpers ----
        function getNeuronPos(layer, index) {
            const numLayers = architecture.length;
            const diagramW = Math.min(W * 0.4, 350);
            const diagramH = H - 40;
            const diagramX = W - diagramW - 20;
            const diagramY = 20;

            const layerX = diagramX + (layer / (numLayers - 1)) * (diagramW - 40) + 20;
            const layerSize = architecture[layer];
            const maxNeurons = Math.max(...architecture);
            const spacing = Math.min(40, (diagramH - 40) / (maxNeurons + 1));
            const totalH = (layerSize - 1) * spacing;
            const startY = diagramY + diagramH / 2 - totalH / 2;
            const neuronY = startY + index * spacing;

            return { x: layerX, y: neuronY };
        }

        function getNeuronRadius() {
            const maxN = Math.max(...architecture);
            return math.clamp(16 - maxN * 0.5, 8, 18);
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            tf = createTransform(W * 0.55, H, { xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 50 });
            boundaryNeedsUpdate = true;

            // Create offscreen canvas for boundary
            if (!boundaryCanvas) {
                boundaryCanvas = document.createElement('canvas');
                boundaryCtx = boundaryCanvas.getContext('2d');
            }
            boundaryCanvas.width = Math.floor(W * 0.55);
            boundaryCanvas.height = H;
        }

        // ---- Generate Dataset ----
        function generateDataset() {
            switch (datasetName) {
                case 'spiral': points = data.spiral(100, 2, 0.3); break;
                case 'circles': points = data.circles(80, 0.08); break;
                case 'moons': points = data.moons(80, 0.1); break;
                case 'xor': points = data.xor(60, 0.08); break;
                case 'blobs': points = data.blobs(50); break;
                default: points = data.spiral(100, 2, 0.3);
            }
            // Ensure labels are 0 or 1 for binary classification
            const uniqueLabels = [...new Set(points.map(p => p.label))];
            if (uniqueLabels.length > 2) {
                // Remap to 2 classes
                points = points.filter(p => p.label < 2);
            }
        }

        // ---- Decision Boundary Rendering ----
        function renderBoundary() {
            if (!network || !boundaryCtx) return;

            const bW = boundaryCanvas.width;
            const bH = boundaryCanvas.height;
            const res = 50;
            const cellW = bW / res;
            const cellH = bH / res;

            boundaryCtx.clearRect(0, 0, bW, bH);

            for (let i = 0; i < res; i++) {
                for (let j = 0; j < res; j++) {
                    const sx = (i + 0.5) * cellW;
                    const sy = (j + 0.5) * cellH;
                    const dx = tf.toDataX(sx);
                    const dy = tf.toDataY(sy);

                    const pred = predictPoint(dx, dy);
                    const confidence = pred[0]; // probability of class 0

                    // Color blend: cyan (class 0) <-> magenta (class 1)
                    const t = math.clamp(1 - confidence, 0, 1);
                    const r = Math.round(math.lerp(0, 255, t));
                    const g = Math.round(math.lerp(229, 45, t));
                    const b = Math.round(math.lerp(255, 120, t));

                    boundaryCtx.fillStyle = `rgba(${r},${g},${b},0.18)`;
                    boundaryCtx.fillRect(i * cellW, j * cellH, cellW + 1, cellH + 1);
                }
            }

            boundaryNeedsUpdate = false;
        }

        // ---- Drawing ----
        function drawPlotArea() {
            // Draw cached boundary
            if (boundaryNeedsUpdate || !boundaryCanvas) {
                renderBoundary();
            }
            if (boundaryCanvas) {
                ctx.drawImage(boundaryCanvas, 0, 0);
            }

            // Axes
            const plotCX = W * 0.55 / 2;
            draw.axes(ctx, plotCX, H / 2, tf.plotW, tf.plotH, {
                xLabel: 'x₁', yLabel: 'x₂', range: [-1.5, 1.5]
            });

            // Data points
            for (const p of points) {
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                draw.dataPoint(ctx, sx, sy, p.label, { radius: 4, glow: false });
            }
        }

        function drawNetworkDiagram(timestamp) {
            const numLayers = architecture.length;
            const nr = getNeuronRadius();

            // Glass panel background
            const diagramW = Math.min(W * 0.4, 350);
            const panelX = W - diagramW - 10;
            ctx.save();
            draw.roundRect(ctx, panelX, 5, diagramW + 5, H - 10, 12, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');
            ctx.restore();

            // Layer labels
            const layerNames = ['Input'];
            for (let l = 1; l < numLayers - 1; l++) layerNames.push(`Hidden ${l}`);
            layerNames.push('Output');

            for (let l = 0; l < numLayers; l++) {
                const pos = getNeuronPos(l, 0);
                draw.text(ctx, layerNames[l], pos.x, 18, {
                    color: colors.muted, size: 8, mono: true, weight: '600'
                });
                draw.text(ctx, `(${architecture[l]})`, pos.x, 28, {
                    color: 'rgba(255,255,255,0.2)', size: 8, mono: true
                });
            }

            // Draw connections first (behind neurons)
            for (let l = 0; l < numLayers - 1; l++) {
                for (let i = 0; i < architecture[l]; i++) {
                    for (let j = 0; j < architecture[l + 1]; j++) {
                        const from = getNeuronPos(l, i);
                        const to = getNeuronPos(l + 1, j);
                        const w = network ? network.weights[l][j][i] : 0;

                        const isSelected = selectedConnection &&
                            selectedConnection.fromLayer === l && selectedConnection.fromIdx === i &&
                            selectedConnection.toLayer === l + 1 && selectedConnection.toIdx === j;

                        const isHovered = hoverConnection &&
                            hoverConnection.fromLayer === l && hoverConnection.fromIdx === i &&
                            hoverConnection.toLayer === l + 1 && hoverConnection.toIdx === j;

                        draw.connection(ctx, from.x + nr, from.y, to.x - nr, to.y, {
                            weight: w,
                            selected: isSelected || isHovered
                        });
                    }
                }
            }

            // Draw forward propagation pulses
            for (const pulse of forwardPulses) {
                if (pulse.progress >= 0 && pulse.progress <= 1) {
                    const from = getNeuronPos(pulse.fromLayer, pulse.fromIdx);
                    const to = getNeuronPos(pulse.toLayer, pulse.toIdx);
                    const px = math.lerp(from.x + nr, to.x - nr, ease.outCubic(pulse.progress));
                    const py = math.lerp(from.y, to.y, ease.outCubic(pulse.progress));
                    draw.glowCircle(ctx, px, py, 4, pulse.color, 18, 0.9);
                }
            }

            // Draw backprop pulses
            for (const pulse of backpropPulses) {
                if (pulse.progress >= 0 && pulse.progress <= 1) {
                    const from = getNeuronPos(pulse.fromLayer, pulse.fromIdx);
                    const to = getNeuronPos(pulse.toLayer, pulse.toIdx);
                    const px = math.lerp(from.x - nr, to.x + nr, ease.outCubic(pulse.progress));
                    const py = math.lerp(from.y, to.y, ease.outCubic(pulse.progress));
                    draw.glowCircle(ctx, px, py, 3.5, pulse.color, 16, 0.85);
                }
            }

            // Draw neurons
            for (let l = 0; l < numLayers; l++) {
                for (let i = 0; i < architecture[l]; i++) {
                    const pos = getNeuronPos(l, i);
                    const act = network ? network.activations[l][i] : 0;

                    let color;
                    if (l === 0) color = colors.cyan;
                    else if (l === numLayers - 1) color = colors.green;
                    else color = colors.yellow;

                    const isSelected = selectedNeuron && selectedNeuron.layer === l && selectedNeuron.index === i;
                    const isHovered = hoverNeuron && hoverNeuron.layer === l && hoverNeuron.index === i;

                    draw.neuron(ctx, pos.x, pos.y, nr, {
                        activation: act,
                        color,
                        label: l === 0 ? (i === 0 ? 'x₁' : 'x₂') : '',
                        glow: isHovered,
                        selected: isSelected
                    });

                    // Show activation value for selected neuron
                    if (isSelected && network) {
                        draw.text(ctx, act.toFixed(3), pos.x, pos.y + nr + 12, {
                            color, size: 8, mono: true
                        });
                    }
                }
            }
        }

        function drawLossOverlay() {
            if (lossHistory.length < 2) return;

            ctx.save();
            const chartW = 150, chartH = 80;
            const chartX = 8, chartY = H - chartH - 8;
            ctx.translate(chartX, chartY);
            draw.miniChart(ctx, lossHistory.slice(-200), {
                width: chartW, height: chartH, color: colors.orange, label: 'LOSS'
            });
            ctx.restore();

            // Accuracy overlay
            if (accuracyHistory.length >= 2) {
                ctx.save();
                const accX = 166, accY = H - chartH - 8;
                ctx.translate(accX, accY);
                draw.miniChart(ctx, accuracyHistory.slice(-200), {
                    width: 150, height: chartH, color: colors.green, label: 'ACCURACY'
                });
                ctx.restore();
            }

            // Epoch counter
            draw.text(ctx, `Epoch: ${epoch}`, 80, H - 100, {
                color: colors.muted, size: 10, mono: true
            });
        }

        function render(timestamp) {
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            // Plot area (left side)
            drawPlotArea();

            // Network diagram (right side)
            drawNetworkDiagram(timestamp);

            // Update pulse animations
            for (const pulse of forwardPulses) {
                pulse.progress += 0.02;
            }
            forwardPulses = forwardPulses.filter(p => p.progress < 1.2);

            for (const pulse of backpropPulses) {
                pulse.progress += 0.02;
            }
            backpropPulses = backpropPulses.filter(p => p.progress < 1.2);

            // Loss overlay
            drawLossOverlay();

            // Training
            if (trainingActive) {
                animTimer++;
                if (animTimer >= 2) {
                    trainEpoch();
                    animTimer = 0;
                }
            }
        }

        // ---- Canvas Interaction ----
        function findNeuronAt(mx, my) {
            const nr = getNeuronRadius();
            for (let l = 0; l < architecture.length; l++) {
                for (let i = 0; i < architecture[l]; i++) {
                    const pos = getNeuronPos(l, i);
                    if (math.dist(mx, my, pos.x, pos.y) < nr + 4) {
                        return { layer: l, index: i };
                    }
                }
            }
            return null;
        }

        function findConnectionAt(mx, my) {
            const nr = getNeuronRadius();
            for (let l = 0; l < architecture.length - 1; l++) {
                for (let i = 0; i < architecture[l]; i++) {
                    for (let j = 0; j < architecture[l + 1]; j++) {
                        const from = getNeuronPos(l, i);
                        const to = getNeuronPos(l + 1, j);
                        // Point-to-line distance
                        const x1 = from.x + nr, y1 = from.y;
                        const x2 = to.x - nr, y2 = to.y;
                        const len = math.dist(x1, y1, x2, y2);
                        if (len < 1) continue;
                        const t = math.clamp(((mx - x1) * (x2 - x1) + (my - y1) * (y2 - y1)) / (len * len), 0, 1);
                        const projX = x1 + t * (x2 - x1);
                        const projY = y1 + t * (y2 - y1);
                        if (math.dist(mx, my, projX, projY) < 6) {
                            return { fromLayer: l, fromIdx: i, toLayer: l + 1, toIdx: j };
                        }
                    }
                }
            }
            return null;
        }

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check neuron click
            const neuron = findNeuronAt(mx, my);
            if (neuron) {
                selectedNeuron = selectedNeuron &&
                    selectedNeuron.layer === neuron.layer && selectedNeuron.index === neuron.index
                    ? null : neuron;
                selectedConnection = null;

                if (selectedNeuron && network) {
                    const l = selectedNeuron.layer;
                    const i = selectedNeuron.index;
                    const act = network.activations[l][i].toFixed(4);
                    const pre = network.preActivations[l][i].toFixed(4);
                    const b = l > 0 ? network.biases[l - 1][i].toFixed(4) : 'N/A';
                    tooltip.show(e.clientX, e.clientY, `Neuron [${l}, ${i}]`,
                        `a = ${act},\\; z = ${pre},\\; b = ${b}`
                    );
                } else {
                    tooltip.hide();
                }
                return;
            }

            // Check connection click
            const conn = findConnectionAt(mx, my);
            if (conn) {
                selectedConnection = selectedConnection &&
                    selectedConnection.fromLayer === conn.fromLayer && selectedConnection.fromIdx === conn.fromIdx &&
                    selectedConnection.toLayer === conn.toLayer && selectedConnection.toIdx === conn.toIdx
                    ? null : conn;
                selectedNeuron = null;

                if (selectedConnection && network) {
                    const w = network.weights[conn.fromLayer][conn.toIdx][conn.fromIdx].toFixed(4);
                    const g = network.gradW[conn.fromLayer][conn.toIdx][conn.fromIdx].toFixed(6);
                    tooltip.show(e.clientX, e.clientY, `Weight [${conn.fromLayer}→${conn.toLayer}]`,
                        `w = ${w},\\; \\nabla w = ${g}`
                    );
                } else {
                    tooltip.hide();
                }
                return;
            }

            // Click on plot area to add point
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5 && mx < W * 0.55) {
                points.push({ x: dx, y: dy, label: 0 });
                boundaryNeedsUpdate = true;
            }

            tooltip.hide();
            selectedNeuron = null;
            selectedConnection = null;
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5 && mx < W * 0.55) {
                points.push({ x: dx, y: dy, label: 1 });
                boundaryNeedsUpdate = true;
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            hoverNeuron = findNeuronAt(mx, my);
            hoverConnection = findConnectionAt(mx, my);

            if (hoverNeuron) {
                canvas.style.cursor = 'pointer';
                if (network) {
                    const l = hoverNeuron.layer;
                    const i = hoverNeuron.index;
                    const act = network.activations[l][i].toFixed(4);
                    tooltip.show(e.clientX, e.clientY, `Neuron [${l}, ${i}]`,
                        `a = ${act}`
                    );
                }
            } else if (hoverConnection) {
                canvas.style.cursor = 'pointer';
                if (network) {
                    const w = network.weights[hoverConnection.fromLayer][hoverConnection.toIdx][hoverConnection.fromIdx];
                    tooltip.show(e.clientX, e.clientY, 'Connection',
                        `w = ${w.toFixed(4)}`
                    );
                }
            } else {
                const dx = tf.toDataX(mx);
                const dy = tf.toDataY(my);
                if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5 && mx < W * 0.55) {
                    canvas.style.cursor = 'crosshair';
                } else {
                    canvas.style.cursor = 'default';
                }
                if (!selectedNeuron && !selectedConnection) tooltip.hide();
            }
        });

        // ---- Build Controls ----
        const archSection = ui.section('Architecture');
        const hidden1Slider = ui.slider('Hidden Layer 1', {
            min: 1, max: 16, value: architecture[1], step: 1,
            onChange: v => {
                architecture[1] = Math.round(v);
                fullReset();
            }
        });
        const hidden2Slider = ui.slider('Hidden Layer 2', {
            min: 0, max: 16, value: architecture[2], step: 1,
            onChange: v => {
                const n = Math.round(v);
                if (n === 0) {
                    architecture = [2, architecture[1], 2];
                } else {
                    if (architecture.length === 3) {
                        architecture = [2, architecture[1], n, 2];
                    } else {
                        architecture[2] = n;
                    }
                }
                fullReset();
            }
        });
        archSection.append(hidden1Slider, hidden2Slider);

        const trainSection = ui.section('Training');
        const lrSlider = ui.slider('Learning Rate', {
            min: 0.001, max: 0.5, value: learningRate, step: 0.001,
            onChange: v => { learningRate = v; }
        });
        const batchSlider = ui.slider('Batch Size', {
            min: 1, max: 64, value: batchSize, step: 1,
            onChange: v => { batchSize = Math.round(v); }
        });
        const actSelect = ui.select('Activation', {
            options: [
                { value: 'relu', label: 'ReLU' },
                { value: 'sigmoid', label: 'Sigmoid' },
                { value: 'tanh', label: 'Tanh' }
            ],
            value: activationFn,
            onChange: v => { activationFn = v; fullReset(); }
        });
        trainSection.append(lrSlider, batchSlider, actSelect);

        const dataSection = ui.section('Dataset');
        const dataSelect = ui.select('Dataset', {
            options: [
                { value: 'spiral', label: 'Spiral' },
                { value: 'circles', label: 'Circles' },
                { value: 'moons', label: 'Moons' },
                { value: 'xor', label: 'XOR' },
                { value: 'blobs', label: 'Blobs' }
            ],
            value: datasetName,
            onChange: v => { datasetName = v; generateDataset(); fullReset(); }
        });
        dataSection.append(dataSelect);

        const controlSection = ui.section('Controls');
        const playback = ui.playback({
            onPlay: () => { trainingActive = true; },
            onPause: () => { trainingActive = false; },
            onStep: () => {
                trainEpoch();
                spawnForwardPulses();
                setTimeout(() => spawnBackpropPulses(), 300);
            },
            onReset: () => { fullReset(); }
        });
        const clearBtn = ui.button('New Data', {
            onClick: () => { generateDataset(); fullReset(); },
            variant: 'default'
        });
        const resetBtn = ui.button('Reset Weights', {
            onClick: () => { fullReset(); },
            variant: 'danger'
        });
        controlSection.append(playback, ui.buttonGroup([clearBtn, resetBtn]));

        controls.append(archSection, trainSection, dataSection, controlSection);

        function fullReset() {
            trainingActive = false;
            playback._setPlaying(false);
            epoch = 0;
            lossHistory = [];
            accuracyHistory = [];
            forwardPulses = [];
            backpropPulses = [];
            selectedNeuron = null;
            selectedConnection = null;
            animTimer = 0;
            initNetwork();
            boundaryNeedsUpdate = true;
        }

        // ---- Build Info Panel ----
        info.appendChild(ui.info(
            'The <strong>Multi-Layer Perceptron</strong> (MLP) is a feedforward neural network with one or more hidden layers. It can learn complex, non-linear decision boundaries that a single perceptron cannot.',
            [
                {
                    title: 'Universal Approximation',
                    content: 'A neural network with a single hidden layer of sufficient width can approximate any continuous function to arbitrary precision (Cybenko, 1989; Hornik, 1991). However, deeper networks are often exponentially more efficient.'
                },
                {
                    title: 'Depth vs Width',
                    content: 'Deeper networks can represent hierarchical features and compositional structure. A deep network with O(n) neurons per layer can represent functions that would require O(2^n) neurons in a single hidden layer.'
                },
                {
                    title: 'Vanishing Gradients',
                    content: 'With sigmoid or tanh activations, gradients can shrink exponentially as they propagate backward through many layers. <strong>ReLU</strong> helps mitigate this by maintaining gradients for positive inputs.'
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click any neuron to see its activation, bias, and gradient',
                        'Click any connection to see its weight and gradient',
                        'Watch colored pulses flow forward (cyan) and backward (magenta)',
                        'Left/right click on the plot to add class 0/1 points',
                        'Try different datasets and watch the decision boundary evolve'
                    ]
                }
            ]
        ));

        // ---- Build Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Forward Propagation',
            '\\mathbf{a}^{(l)} = \\sigma\\!\\left( \\mathbf{W}^{(l)} \\mathbf{a}^{(l-1)} + \\mathbf{b}^{(l)} \\right)',
            'Each layer computes a linear transformation followed by a nonlinear activation.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Activation Functions',
            '\\text{ReLU}(z) = \\max(0, z) \\qquad \\sigma(z) = \\frac{1}{1+e^{-z}} \\qquad \\tanh(z)',
            'Nonlinearities that enable the network to learn complex functions.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Softmax Output',
            'P(y=k) = \\frac{e^{z_k}}{\\sum_{j} e^{z_j}}',
            'Converts raw logits into a probability distribution over classes.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Cross-Entropy Loss',
            '\\mathcal{L} = -\\sum_{k} y_k \\ln \\hat{y}_k',
            'Measures the difference between predicted and true class distributions. For one-hot targets, simplifies to -ln(ŷ_c) for the correct class c.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Backpropagation',
            '\\frac{\\partial \\mathcal{L}}{\\partial w_{ij}^{(l)}} = \\delta_j^{(l)} \\cdot a_i^{(l-1)}',
            'The gradient of the loss w.r.t. each weight is the product of the downstream error signal and the upstream activation.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Chain Rule (Error Signal)',
            '\\delta_j^{(l)} = \\sigma\'(z_j^{(l)}) \\sum_k w_{jk}^{(l+1)} \\delta_k^{(l+1)}',
            'Error signals propagate backward through the network, multiplied by the derivative of the activation function at each layer.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Weight Update (SGD)',
            '\\mathbf{W}^{(l)} \\leftarrow \\mathbf{W}^{(l)} - \\eta \\frac{\\partial \\mathcal{L}}{\\partial \\mathbf{W}^{(l)}}',
            'Weights are updated in the direction that reduces the loss, scaled by the learning rate η.'
        ));

        // ---- Init ----
        generateDataset();
        initNetwork();
        doResize();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },

    resize() {
        // Will be called by framework
    }
});
