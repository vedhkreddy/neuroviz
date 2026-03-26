/* ============================================
   NeuroViz — Autoencoder / VAE Visualization
   Interactive autoencoder with latent space
   exploration, interpolation, and reconstruction
   ============================================ */

NeuroViz.register({
    id: 'autoencoder',
    name: 'Autoencoder / VAE',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- Canvas ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;

        // ---- State ----
        let isVAE = true;
        let latentDims = 2;
        let archDepth = 2; // 1-3 hidden layers
        let selectedInput = 0;
        let trainingActive = false;
        let epoch = 0;
        let time = 0;

        // Network weights (simplified)
        // Encoder: input(64) -> hidden -> latent(2) [mu, logvar for VAE]
        // Decoder: latent(2) -> hidden -> output(64)
        const inputSize = 64; // 8x8
        const hiddenSize = 16;
        let encW1, encB1, encW2, encB2; // encoder
        let encMuW, encMuB, encLogvarW, encLogvarB; // VAE heads
        let decW1, decB1, decW2, decB2; // decoder

        // Data: 8x8 patterns
        const patterns = [];
        const patternNames = ['A', 'B', 'X', 'O', '+', 'L', 'T', 'H'];
        let encodedPoints = []; // {x, y, class, mu, logvar}
        let lossHistory = [];
        let klHistory = [];
        let reconHistory = [];

        // Interaction
        let latentDragPoint = null; // dragging in latent space
        let decodedPattern = null; // decoded from latent point
        let interpolationActive = false;
        let interpA = null; // {x, y}
        let interpB = null; // {x, y}
        let interpT = 0;
        let interpPatterns = []; // decoded along interpolation line
        let dataFlowProgress = 0;
        let hoveredEncodedIdx = -1;

        // Layout regions
        let archRegion, latentRegion, reconRegion, interpRegion, lossRegion;

        // ---- Pattern definitions (8x8 binary grids) ----
        function initPatterns() {
            patterns.length = 0;
            const defs = {
                'A': [
                    0,0,1,1,1,1,0,0,
                    0,1,0,0,0,0,1,0,
                    1,0,0,0,0,0,0,1,
                    1,1,1,1,1,1,1,1,
                    1,0,0,0,0,0,0,1,
                    1,0,0,0,0,0,0,1,
                    1,0,0,0,0,0,0,1,
                    0,0,0,0,0,0,0,0
                ],
                'B': [
                    1,1,1,1,1,1,0,0,
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    1,1,1,1,1,1,0,0,
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    1,1,1,1,1,1,0,0,
                    0,0,0,0,0,0,0,0
                ],
                'X': [
                    1,0,0,0,0,0,1,0,
                    0,1,0,0,0,1,0,0,
                    0,0,1,0,1,0,0,0,
                    0,0,0,1,0,0,0,0,
                    0,0,1,0,1,0,0,0,
                    0,1,0,0,0,1,0,0,
                    1,0,0,0,0,0,1,0,
                    0,0,0,0,0,0,0,0
                ],
                'O': [
                    0,0,1,1,1,1,0,0,
                    0,1,0,0,0,0,1,0,
                    1,0,0,0,0,0,0,1,
                    1,0,0,0,0,0,0,1,
                    1,0,0,0,0,0,0,1,
                    0,1,0,0,0,0,1,0,
                    0,0,1,1,1,1,0,0,
                    0,0,0,0,0,0,0,0
                ],
                '+': [
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    1,1,1,1,1,1,1,1,
                    1,1,1,1,1,1,1,1,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0
                ],
                'L': [
                    1,0,0,0,0,0,0,0,
                    1,0,0,0,0,0,0,0,
                    1,0,0,0,0,0,0,0,
                    1,0,0,0,0,0,0,0,
                    1,0,0,0,0,0,0,0,
                    1,0,0,0,0,0,0,0,
                    1,1,1,1,1,1,0,0,
                    0,0,0,0,0,0,0,0
                ],
                'T': [
                    1,1,1,1,1,1,1,1,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,1,1,0,0,0,
                    0,0,0,0,0,0,0,0
                ],
                'H': [
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    1,1,1,1,1,1,1,0,
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    1,0,0,0,0,0,1,0,
                    0,0,0,0,0,0,0,0
                ]
            };
            for (const name of patternNames) {
                patterns.push({ name, data: new Float64Array(defs[name]) });
            }
        }

        // ---- Matrix ops ----
        function createMatrix(rows, cols) {
            const m = [];
            for (let i = 0; i < rows; i++) {
                m[i] = new Float64Array(cols);
                for (let j = 0; j < cols; j++) {
                    m[i][j] = math.gaussianRandom() * Math.sqrt(2.0 / cols);
                }
            }
            return m;
        }

        function createBias(size) { return new Float64Array(size); }

        function matVec(mat, vec) {
            const out = new Float64Array(mat.length);
            for (let i = 0; i < mat.length; i++) {
                let s = 0;
                for (let j = 0; j < vec.length; j++) s += mat[i][j] * vec[j];
                out[i] = s;
            }
            return out;
        }

        function addVec(a, b) {
            const out = new Float64Array(a.length);
            for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
            return out;
        }

        function applyRelu(vec) {
            const out = new Float64Array(vec.length);
            for (let i = 0; i < vec.length; i++) out[i] = Math.max(0, vec[i]);
            return out;
        }

        function applySigmoid(vec) {
            const out = new Float64Array(vec.length);
            for (let i = 0; i < vec.length; i++) out[i] = 1 / (1 + Math.exp(-math.clamp(vec[i], -15, 15)));
            return out;
        }

        // ---- Network Init ----
        function initNetworks() {
            encW1 = createMatrix(hiddenSize, inputSize);
            encB1 = createBias(hiddenSize);
            encW2 = createMatrix(latentDims, hiddenSize);
            encB2 = createBias(latentDims);

            // VAE heads
            encMuW = createMatrix(latentDims, hiddenSize);
            encMuB = createBias(latentDims);
            encLogvarW = createMatrix(latentDims, hiddenSize);
            encLogvarB = createBias(latentDims);

            decW1 = createMatrix(hiddenSize, latentDims);
            decB1 = createBias(hiddenSize);
            decW2 = createMatrix(inputSize, hiddenSize);
            decB2 = createBias(inputSize);
        }

        // ---- Encoder ----
        function encode(input) {
            const h = applyRelu(addVec(matVec(encW1, input), encB1));
            if (isVAE) {
                const mu = addVec(matVec(encMuW, h), encMuB);
                const logvar = addVec(matVec(encLogvarW, h), encLogvarB);
                // Reparameterization
                const z = new Float64Array(latentDims);
                for (let i = 0; i < latentDims; i++) {
                    z[i] = mu[i] + Math.exp(0.5 * logvar[i]) * math.gaussianRandom();
                }
                return { z, mu, logvar, hidden: h };
            } else {
                const z = addVec(matVec(encW2, h), encB2);
                return { z, mu: z, logvar: null, hidden: h };
            }
        }

        // ---- Decoder ----
        function decode(z) {
            const h = applyRelu(addVec(matVec(decW1, z), decB1));
            const out = applySigmoid(addVec(matVec(decW2, h), decB2));
            return out;
        }

        // ---- Training ----
        function trainStep() {
            const lr = 0.01;
            const eps = 0.003;

            // Train on each pattern
            let totalLoss = 0;
            let totalRecon = 0;
            let totalKL = 0;

            for (const pattern of patterns) {
                const input = pattern.data;

                // Forward pass
                const encoded = encode(input);
                const output = decode(encoded.z);

                // Reconstruction loss (BCE)
                let reconLoss = 0;
                for (let i = 0; i < inputSize; i++) {
                    const p = math.clamp(output[i], 1e-7, 1 - 1e-7);
                    reconLoss += -(input[i] * Math.log(p) + (1 - input[i]) * Math.log(1 - p));
                }
                totalRecon += reconLoss;

                // KL divergence for VAE
                let klLoss = 0;
                if (isVAE && encoded.logvar) {
                    for (let i = 0; i < latentDims; i++) {
                        klLoss += -0.5 * (1 + encoded.logvar[i] - encoded.mu[i] * encoded.mu[i] - Math.exp(encoded.logvar[i]));
                    }
                }
                totalKL += klLoss;
                totalLoss += reconLoss + klLoss;

                // Numerical gradient updates (stochastic subset for speed)
                const numUpdates = 8;
                const lossFunc = () => {
                    const enc = encode(input);
                    const dec = decode(enc.z);
                    let l = 0;
                    for (let i = 0; i < inputSize; i++) {
                        const p = math.clamp(dec[i], 1e-7, 1 - 1e-7);
                        l += -(input[i] * Math.log(p) + (1 - input[i]) * Math.log(1 - p));
                    }
                    if (isVAE && enc.logvar) {
                        for (let i = 0; i < latentDims; i++) {
                            l += -0.5 * (1 + enc.logvar[i] - enc.mu[i] * enc.mu[i] - Math.exp(enc.logvar[i]));
                        }
                    }
                    return l;
                };

                // Update random weights
                for (let u = 0; u < numUpdates; u++) {
                    const choice = Math.floor(Math.random() * 4);
                    let targetMat, targetRows, targetCols;
                    switch (choice) {
                        case 0: targetMat = encW1; break;
                        case 1: targetMat = decW2; break;
                        case 2: targetMat = decW1; break;
                        case 3: targetMat = isVAE ? encMuW : encW2; break;
                    }
                    const r = Math.floor(Math.random() * targetMat.length);
                    const c = Math.floor(Math.random() * targetMat[0].length);
                    const orig = targetMat[r][c];
                    targetMat[r][c] = orig + eps;
                    const lP = lossFunc();
                    targetMat[r][c] = orig - eps;
                    const lM = lossFunc();
                    targetMat[r][c] = orig - lr * (lP - lM) / (2 * eps);
                }

                // Update biases
                const biases = [decB1, decB2, encB1];
                if (isVAE) biases.push(encMuB, encLogvarB);
                else biases.push(encB2);
                for (const bias of biases) {
                    for (let i = 0; i < bias.length; i++) {
                        const orig = bias[i];
                        bias[i] = orig + eps;
                        const lP = lossFunc();
                        bias[i] = orig - eps;
                        const lM = lossFunc();
                        bias[i] = orig - lr * (lP - lM) / (2 * eps);
                    }
                }
            }

            totalLoss /= patterns.length;
            totalRecon /= patterns.length;
            totalKL /= patterns.length;

            lossHistory.push(math.clamp(totalLoss / inputSize, 0, 3));
            if (lossHistory.length > 500) lossHistory.splice(0, lossHistory.length - 300);
            reconHistory.push(math.clamp(totalRecon / inputSize, 0, 3));
            if (reconHistory.length > 500) reconHistory.splice(0, reconHistory.length - 300);
            klHistory.push(math.clamp(totalKL / latentDims, 0, 5));
            if (klHistory.length > 500) klHistory.splice(0, klHistory.length - 300);

            epoch++;
            updateEncodedPoints();
        }

        function updateEncodedPoints() {
            encodedPoints = [];
            for (let i = 0; i < patterns.length; i++) {
                const enc = encode(patterns[i].data);
                encodedPoints.push({
                    x: enc.mu[0], y: enc.mu[1 % latentDims] || 0,
                    class: i,
                    name: patterns[i].name,
                    mu: enc.mu,
                    logvar: enc.logvar
                });
            }
        }

        function updateInterpolation() {
            if (!interpA || !interpB) return;
            interpPatterns = [];
            const steps = 8;
            for (let i = 0; i <= steps; i++) {
                const t = i / steps;
                const z = new Float64Array(latentDims);
                for (let d = 0; d < latentDims; d++) {
                    z[d] = math.lerp(interpA[d], interpB[d], t);
                }
                interpPatterns.push(decode(z));
            }
        }

        // ---- Layout ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;

            const midX = W * 0.48;
            const topH = H * 0.38;

            archRegion = { x: 15, y: 15, w: W - 30, h: topH };

            const bottomY = topH + 30;
            const bottomH = H - bottomY - 15;
            const latentW = Math.min(bottomH, (W - 50) * 0.35);

            latentRegion = { x: 15, y: bottomY, w: latentW, h: latentW };
            reconRegion = { x: latentW + 30, y: bottomY, w: W - latentW - 45, h: bottomH * 0.55 };
            interpRegion = { x: latentW + 30, y: bottomY + bottomH * 0.58, w: W - latentW - 45, h: bottomH * 0.38 };
            lossRegion = { x: 15, y: bottomY + latentW + 8, w: latentW, h: Math.max(50, H - bottomY - latentW - 20) };
        }

        // ---- Drawing: Architecture ----
        function drawArchitecture() {
            const r = archRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, isVAE ? 'VARIATIONAL AUTOENCODER' : 'AUTOENCODER', r.x + r.w / 2, r.y + 14, {
                color: colors.cyan, size: 10, weight: '700', mono: true, align: 'center'
            });

            const cy = r.y + r.h * 0.55;
            const layerX = [];
            const totalLayers = 2 + archDepth * 2 + (isVAE ? 1 : 0); // input + enc_hidden*depth + bottleneck(+vae) + dec_hidden*depth + output
            const spacing = (r.w - 80) / (4 + archDepth * 2);

            // Define layer positions and sizes
            const layers = [];

            // Input layer
            layers.push({ x: r.x + 40, neurons: 8, label: 'Input\n8x8', color: colors.cyan, type: 'input' });

            // Encoder hidden layers
            for (let d = 0; d < archDepth; d++) {
                const size = Math.max(3, 8 - (d + 1) * 2);
                layers.push({
                    x: r.x + 40 + (d + 1) * spacing,
                    neurons: size,
                    label: `Enc H${d + 1}`,
                    color: colors.cyan,
                    type: 'encoder'
                });
            }

            // Bottleneck / Latent
            if (isVAE) {
                layers.push({
                    x: r.x + 40 + (archDepth + 1) * spacing,
                    neurons: 2,
                    label: '\u03BC',
                    color: colors.yellow,
                    type: 'mu'
                });
                layers.push({
                    x: r.x + 40 + (archDepth + 1.5) * spacing,
                    neurons: 2,
                    label: 'z',
                    color: colors.yellow,
                    type: 'latent'
                });
            } else {
                layers.push({
                    x: r.x + 40 + (archDepth + 1) * spacing,
                    neurons: 2,
                    label: 'z',
                    color: colors.yellow,
                    type: 'latent'
                });
            }

            // Decoder hidden layers
            for (let d = archDepth - 1; d >= 0; d--) {
                const size = Math.max(3, 8 - (d + 1) * 2);
                const offset = isVAE ? archDepth + 2.5 + (archDepth - 1 - d) : archDepth + 2 + (archDepth - 1 - d);
                layers.push({
                    x: r.x + 40 + offset * spacing,
                    neurons: size,
                    label: `Dec H${archDepth - d}`,
                    color: colors.magenta,
                    type: 'decoder'
                });
            }

            // Output layer
            const lastOffset = isVAE ? archDepth * 2 + 2.5 : archDepth * 2 + 2;
            layers.push({
                x: r.x + 40 + lastOffset * spacing,
                neurons: 8,
                label: 'Output\n8x8',
                color: colors.magenta,
                type: 'output'
            });

            // Draw connections between layers
            for (let l = 0; l < layers.length - 1; l++) {
                const la = layers[l];
                const lb = layers[l + 1];
                const flowPhase = math.clamp((dataFlowProgress - l / layers.length) * layers.length, 0, 1);

                for (let i = 0; i < la.neurons; i++) {
                    for (let j = 0; j < lb.neurons; j++) {
                        const y1 = cy + (i - (la.neurons - 1) / 2) * 16;
                        const y2 = cy + (j - (lb.neurons - 1) / 2) * 16;

                        // Gradient color: cyan -> yellow -> magenta
                        const t = l / (layers.length - 1);
                        let connColor;
                        if (t < 0.5) {
                            connColor = `rgba(0,229,255,${0.08 + flowPhase * 0.12})`;
                        } else {
                            connColor = `rgba(255,45,120,${0.08 + flowPhase * 0.12})`;
                        }

                        draw.connection(ctx, la.x + 10, y1, lb.x - 10, y2, {
                            weight: 0.15,
                            color: connColor,
                            pulse: dataFlowProgress > 0,
                            pulseProgress: flowPhase
                        });
                    }
                }
            }

            // Draw neurons
            for (const layer of layers) {
                for (let i = 0; i < layer.neurons; i++) {
                    const y = cy + (i - (layer.neurons - 1) / 2) * 16;
                    const flowT = math.clamp(
                        (dataFlowProgress - layers.indexOf(layer) / layers.length) * layers.length, 0, 1
                    );
                    draw.neuron(ctx, layer.x, y, 7, {
                        activation: flowT * 0.7,
                        color: layer.color,
                        glow: flowT > 0.3
                    });
                }
                const labelY = cy + (layer.neurons - 1) / 2 * 16 + 20;
                draw.text(ctx, layer.label, layer.x, labelY, {
                    color: layer.color, size: 7, mono: true, align: 'center'
                });
            }

            // Encoder / Decoder labels
            const encEndX = layers[Math.floor(layers.length / 2)].x;
            draw.text(ctx, 'ENCODER', r.x + 40 + (encEndX - r.x - 40) / 2, r.y + r.h - 8, {
                color: colors.cyan, size: 8, mono: true, align: 'center'
            });
            draw.text(ctx, 'DECODER', encEndX + (r.x + r.w - 40 - encEndX) / 2, r.y + r.h - 8, {
                color: colors.magenta, size: 8, mono: true, align: 'center'
            });

            // Bottleneck arrow
            draw.text(ctx, 'BOTTLENECK', encEndX, r.y + 30, {
                color: colors.yellow, size: 8, mono: true, align: 'center'
            });

            ctx.restore();
        }

        // ---- Drawing: Latent Space ----
        function drawLatentSpace() {
            const r = latentRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,15,0.85)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, '2D LATENT SPACE', r.x + r.w / 2, r.y + 14, {
                color: '#8899aa', size: 9, weight: '600', mono: true, align: 'center'
            });

            const pad = 25;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2 - 8;

            // Find data range
            let minX = -3, maxX = 3, minY = -3, maxY = 3;
            if (encodedPoints.length > 0) {
                for (const p of encodedPoints) {
                    minX = Math.min(minX, p.x - 1); maxX = Math.max(maxX, p.x + 1);
                    minY = Math.min(minY, p.y - 1); maxY = Math.max(maxY, p.y + 1);
                }
            }

            function toSX(v) { return r.x + pad + ((v - minX) / (maxX - minX)) * plotW; }
            function toSY(v) { return r.y + pad + 8 + plotH - ((v - minY) / (maxY - minY)) * plotH; }
            function fromSX(s) { return ((s - r.x - pad) / plotW) * (maxX - minX) + minX; }
            function fromSY(s) { return (1 - (s - r.y - pad - 8) / plotH) * (maxY - minY) + minY; }

            // Grid
            ctx.strokeStyle = 'rgba(255,255,255,0.04)';
            ctx.lineWidth = 0.5;
            for (let i = 0; i <= 6; i++) {
                const x = r.x + pad + (i / 6) * plotW;
                const y = r.y + pad + 8 + (i / 6) * plotH;
                ctx.beginPath(); ctx.moveTo(x, r.y + pad + 8); ctx.lineTo(x, r.y + pad + 8 + plotH); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(r.x + pad, y); ctx.lineTo(r.x + pad + plotW, y); ctx.stroke();
            }

            // Axes
            ctx.strokeStyle = 'rgba(255,255,255,0.1)';
            const zeroX = toSX(0);
            const zeroY = toSY(0);
            if (zeroX > r.x + pad && zeroX < r.x + r.w - pad) {
                ctx.beginPath(); ctx.moveTo(zeroX, r.y + pad + 8); ctx.lineTo(zeroX, r.y + pad + 8 + plotH); ctx.stroke();
            }
            if (zeroY > r.y + pad + 8 && zeroY < r.y + r.h - pad) {
                ctx.beginPath(); ctx.moveTo(r.x + pad, zeroY); ctx.lineTo(r.x + pad + plotW, zeroY); ctx.stroke();
            }

            // VAE: draw variance ellipses
            if (isVAE) {
                for (let i = 0; i < encodedPoints.length; i++) {
                    const p = encodedPoints[i];
                    if (!p.logvar) continue;
                    const cx = toSX(p.x);
                    const cy2 = toSY(p.y);
                    const stdX = Math.exp(0.5 * p.logvar[0]) * plotW / (maxX - minX);
                    const stdY = Math.exp(0.5 * (p.logvar[1 % latentDims] || p.logvar[0])) * plotH / (maxY - minY);
                    const classColor = colors.classColors ? colors.classColors[i % 8] : colors.cyan;

                    ctx.save();
                    ctx.strokeStyle = classColor;
                    ctx.globalAlpha = 0.25;
                    ctx.lineWidth = 1;
                    ctx.setLineDash([3, 3]);
                    ctx.beginPath();
                    ctx.ellipse(cx, cy2, Math.min(stdX * 2, 60), Math.min(stdY * 2, 60), 0, 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.restore();
                }
            }

            // Draw encoded points
            for (let i = 0; i < encodedPoints.length; i++) {
                const p = encodedPoints[i];
                const sx = toSX(p.x);
                const sy = toSY(p.y);
                const classColor = colors.classColors ? colors.classColors[i % 8] : colors.cyan;
                const isHovered = i === hoveredEncodedIdx;
                const radius = isHovered ? 8 : 5;

                draw.glowCircle(ctx, sx, sy, radius, classColor, isHovered ? 1.0 : 0.8, isHovered ? 12 : 5);
                draw.text(ctx, p.name, sx, sy - radius - 5, {
                    color: classColor, size: 9, mono: true, align: 'center', weight: '700'
                });
            }

            // Interpolation line
            if (interpA && interpB) {
                const ax = toSX(interpA[0]), ay = toSY(interpA[1 % latentDims] || interpA[0]);
                const bx = toSX(interpB[0]), by = toSY(interpB[1 % latentDims] || interpB[0]);
                draw.glowLine(ctx, ax, ay, bx, by, colors.yellow, 1.5, 6);

                // Animated point along line
                const ix = math.lerp(ax, bx, interpT);
                const iy = math.lerp(ay, by, interpT);
                draw.glowCircle(ctx, ix, iy, 5, colors.yellow, 1.0, 10);
            }

            // Drag point
            if (latentDragPoint) {
                const sx = toSX(latentDragPoint.x);
                const sy = toSY(latentDragPoint.y);
                draw.glowCircle(ctx, sx, sy, 7, colors.green, 1.0, 15);
                draw.text(ctx, 'decode', sx + 10, sy - 8, { color: colors.green, size: 8, mono: true });
            }

            // Store transform for mouse interaction
            latentRegion._toSX = toSX;
            latentRegion._toSY = toSY;
            latentRegion._fromSX = fromSX;
            latentRegion._fromSY = fromSY;

            ctx.restore();
        }

        // ---- Drawing: Pattern Grid ----
        function drawPatternGrid(px, py, data, cellSize, label, color) {
            const gridSize = 8;
            for (let row = 0; row < gridSize; row++) {
                for (let col = 0; col < gridSize; col++) {
                    const val = data[row * gridSize + col];
                    const alpha = math.clamp(val, 0, 1);
                    ctx.fillStyle = `rgba(${hexToRgb(color)},${alpha * 0.9 + 0.05})`;
                    ctx.fillRect(px + col * cellSize, py + row * cellSize, cellSize - 1, cellSize - 1);
                }
            }
            if (label) {
                draw.text(ctx, label, px + gridSize * cellSize / 2, py + gridSize * cellSize + 10, {
                    color: '#8899aa', size: 8, mono: true, align: 'center'
                });
            }
        }

        function hexToRgb(hex) {
            const r = parseInt(hex.slice(1, 3), 16);
            const g = parseInt(hex.slice(3, 5), 16);
            const b = parseInt(hex.slice(5, 7), 16);
            return `${r},${g},${b}`;
        }

        // ---- Drawing: Reconstruction Demo ----
        function drawReconstruction() {
            const r = reconRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, 'RECONSTRUCTION PIPELINE', r.x + r.w / 2, r.y + 14, {
                color: '#8899aa', size: 9, weight: '600', mono: true, align: 'center'
            });

            const cellSize = Math.min(6, (r.w - 120) / 32);
            const gridPx = 8 * cellSize;
            const startY = r.y + 28;

            // Input pattern
            const input = patterns[selectedInput].data;
            drawPatternGrid(r.x + 15, startY, input, cellSize, 'Input', colors.cyan);

            // Arrow
            draw.arrow(ctx, r.x + 15 + gridPx + 5, startY + gridPx / 2, r.x + 15 + gridPx + 25, startY + gridPx / 2, {
                color: colors.cyan, width: 1.5, headSize: 4
            });

            // Encoded representation (bar chart of latent dims)
            const encResult = encode(input);
            const barX = r.x + 15 + gridPx + 30;
            const barW = 30;
            draw.text(ctx, 'Latent z', barX + barW / 2, startY - 2, { color: colors.yellow, size: 7, mono: true, align: 'center' });
            for (let d = 0; d < Math.min(latentDims, 4); d++) {
                const barH = math.clamp(Math.abs(encResult.mu[d]) * 8, 2, gridPx / 2 - 2);
                const by = startY + gridPx / 2;
                const dir = encResult.mu[d] >= 0 ? -1 : 1;
                ctx.fillStyle = colors.yellow;
                ctx.globalAlpha = 0.7;
                ctx.fillRect(barX + d * 10, by, 8, barH * dir);
                ctx.globalAlpha = 1;
                draw.text(ctx, encResult.mu[d].toFixed(1), barX + d * 10 + 4, by + barH * dir + 8 * dir, {
                    color: colors.yellow, size: 6, mono: true, align: 'center'
                });
            }

            // Arrow
            draw.arrow(ctx, barX + barW + 5, startY + gridPx / 2, barX + barW + 25, startY + gridPx / 2, {
                color: colors.magenta, width: 1.5, headSize: 4
            });

            // Decoded output
            const decoded = decode(encResult.z);
            const decX = barX + barW + 30;
            drawPatternGrid(decX, startY, decoded, cellSize, 'Decoded', colors.magenta);

            // Arrow to error
            draw.arrow(ctx, decX + gridPx + 5, startY + gridPx / 2, decX + gridPx + 25, startY + gridPx / 2, {
                color: colors.orange, width: 1.5, headSize: 4
            });

            // Error heatmap
            const errX = decX + gridPx + 30;
            const errData = new Float64Array(inputSize);
            for (let i = 0; i < inputSize; i++) {
                errData[i] = Math.abs(input[i] - decoded[i]);
            }
            drawPatternGrid(errX, startY, errData, cellSize, 'Error', colors.orange);

            // Decoded from latent drag
            if (decodedPattern) {
                const dpX = errX + gridPx + 25;
                if (dpX + gridPx < r.x + r.w - 5) {
                    drawPatternGrid(dpX, startY, decodedPattern, cellSize, 'From z', colors.green);
                }
            }

            ctx.restore();
        }

        // ---- Drawing: Interpolation ----
        function drawInterpolation() {
            const r = interpRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, 'LATENT SPACE INTERPOLATION', r.x + r.w / 2, r.y + 12, {
                color: '#8899aa', size: 8, weight: '600', mono: true, align: 'center'
            });

            if (interpPatterns.length > 0) {
                const cellSize = Math.min(5, (r.w - 40) / (interpPatterns.length * 10));
                const gridPx = 8 * cellSize;
                const totalW = interpPatterns.length * (gridPx + 6);
                const startX = r.x + (r.w - totalW) / 2;
                const startY = r.y + 22;

                for (let i = 0; i < interpPatterns.length; i++) {
                    const px = startX + i * (gridPx + 6);
                    const t = i / (interpPatterns.length - 1);

                    // Color gradient from cyan to magenta
                    const cr = Math.round(math.lerp(0, 255, t));
                    const cg = Math.round(math.lerp(229, 45, t));
                    const cb = Math.round(math.lerp(255, 120, t));
                    const stepColor = `#${cr.toString(16).padStart(2, '0')}${cg.toString(16).padStart(2, '0')}${cb.toString(16).padStart(2, '0')}`;

                    drawPatternGrid(px, startY, interpPatterns[i], cellSize, null, stepColor);

                    // Highlight current interpolation position
                    if (Math.abs(t - interpT) < 0.07) {
                        ctx.strokeStyle = colors.yellow;
                        ctx.lineWidth = 1.5;
                        ctx.strokeRect(px - 1, startY - 1, gridPx + 2, gridPx + 2);
                    }
                }

                // Labels
                draw.text(ctx, patterns[0].name, startX + gridPx / 2, startY + gridPx + 8, {
                    color: colors.cyan, size: 8, mono: true, align: 'center'
                });
                draw.text(ctx, patterns[Math.min(1, patterns.length - 1)].name,
                    startX + totalW - gridPx / 2, startY + gridPx + 8, {
                    color: colors.magenta, size: 8, mono: true, align: 'center'
                });
            } else {
                draw.text(ctx, 'Train the model, then interpolation appears here', r.x + r.w / 2, r.y + r.h / 2, {
                    color: '#556677', size: 10, mono: true, align: 'center'
                });
            }

            ctx.restore();
        }

        // ---- Drawing: Loss Charts ----
        function drawLossCharts() {
            const r = lossRegion;
            if (r.h < 30) return;

            ctx.save();
            const chartW = Math.min(140, r.w - 10);
            const chartH = Math.min(55, r.h - 5);

            if (lossHistory.length > 2) {
                ctx.save();
                ctx.translate(r.x, r.y);
                draw.miniChart(ctx, lossHistory.slice(-100), {
                    width: chartW, height: chartH, color: colors.orange, label: isVAE ? 'ELBO LOSS' : 'RECON LOSS'
                });
                ctx.restore();
            }

            if (isVAE && klHistory.length > 2 && r.h > chartH + 15) {
                ctx.save();
                ctx.translate(r.x, r.y + chartH + 5);
                draw.miniChart(ctx, klHistory.slice(-100), {
                    width: chartW, height: Math.min(45, r.h - chartH - 10), color: colors.purple, label: 'KL DIV'
                });
                ctx.restore();
            }

            draw.text(ctx, `Epoch: ${epoch}`, r.x + chartW / 2, r.y - 4, {
                color: '#667788', size: 9, mono: true, align: 'center'
            });

            ctx.restore();
        }

        // ---- Main Render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            // Animate data flow
            dataFlowProgress += 0.008;
            if (dataFlowProgress > 1.3) dataFlowProgress = 0;

            // Animate interpolation
            if (interpolationActive) {
                interpT += 0.005;
                if (interpT > 1) { interpT = 0; }
            }

            drawArchitecture();
            drawLatentSpace();
            drawReconstruction();
            drawInterpolation();
            drawLossCharts();

            if (trainingActive) {
                trainStep();
                // Update interpolation
                if (encodedPoints.length >= 2) {
                    interpA = encodedPoints[0].mu;
                    interpB = encodedPoints[Math.min(1, encodedPoints.length - 1)].mu;
                    updateInterpolation();
                    if (!interpolationActive) interpolationActive = true;
                }
            }
        }

        // ---- Mouse Interaction ----
        canvas.addEventListener('mousedown', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const lr = latentRegion;
            const pad = 25;
            if (mx >= lr.x + pad && mx <= lr.x + lr.w - pad &&
                my >= lr.y + pad + 8 && my <= lr.y + lr.h - pad && lr._fromSX) {
                const lx = lr._fromSX(mx);
                const ly = lr._fromSY(my);
                latentDragPoint = { x: lx, y: ly };
                const z = new Float64Array(latentDims);
                z[0] = lx;
                if (latentDims > 1) z[1] = ly;
                decodedPattern = decode(z);
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const lr = latentRegion;
            const pad = 25;
            if (latentDragPoint && lr._fromSX) {
                if (mx >= lr.x + pad && mx <= lr.x + lr.w - pad &&
                    my >= lr.y + pad + 8 && my <= lr.y + lr.h - pad) {
                    const lx = lr._fromSX(mx);
                    const ly = lr._fromSY(my);
                    latentDragPoint = { x: lx, y: ly };
                    const z = new Float64Array(latentDims);
                    z[0] = lx;
                    if (latentDims > 1) z[1] = ly;
                    decodedPattern = decode(z);
                }
            }

            // Check hover on encoded points
            hoveredEncodedIdx = -1;
            if (lr._toSX) {
                for (let i = 0; i < encodedPoints.length; i++) {
                    const p = encodedPoints[i];
                    const sx = lr._toSX(p.x);
                    const sy = lr._toSY(p.y);
                    if (math.dist(mx, my, sx, sy) < 12) {
                        hoveredEncodedIdx = i;
                        tooltip.show(e.clientX, e.clientY, `Pattern "${p.name}"`,
                            `z = (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`
                        );
                        return;
                    }
                }
            }
            if (hoveredEncodedIdx === -1 && !latentDragPoint) tooltip.hide();
        });

        canvas.addEventListener('mouseup', () => {
            // Keep decoded pattern visible
        });

        // ---- Controls ----
        const modelSection = ui.section('Model');
        const vaeToggle = ui.toggle('VAE Mode', {
            value: isVAE,
            onChange: v => { isVAE = v; resetAll(); }
        });
        const depthSlider = ui.slider('Depth', {
            min: 1, max: 3, value: archDepth, step: 1,
            onChange: v => { archDepth = v; }
        });
        const latentSlider = ui.slider('Latent Dims', {
            min: 2, max: 8, value: latentDims, step: 1,
            onChange: v => { latentDims = v; resetAll(); }
        });
        modelSection.append(vaeToggle, depthSlider, latentSlider);

        const inputSection = ui.section('Input Pattern');
        const inputSelect = ui.select('Pattern', {
            options: patternNames.map((n, i) => ({ value: i.toString(), label: n })),
            value: '0',
            onChange: v => { selectedInput = parseInt(v); }
        });
        inputSection.append(inputSelect);

        const trainSection = ui.section('Training');
        const playback = ui.playback({
            onPlay: () => { trainingActive = true; },
            onPause: () => { trainingActive = false; },
            onStep: () => { trainStep(); updateEncodedPoints(); },
            onReset: () => { resetAll(); }
        });
        trainSection.append(playback);

        controls.append(modelSection, inputSection, trainSection);

        function resetAll() {
            epoch = 0;
            lossHistory = [];
            klHistory = [];
            reconHistory = [];
            trainingActive = false;
            playback._setPlaying(false);
            interpolationActive = false;
            interpPatterns = [];
            interpT = 0;
            interpA = null;
            interpB = null;
            latentDragPoint = null;
            decodedPattern = null;
            encodedPoints = [];
            initNetworks();
            updateEncodedPoints();
        }

        // ---- Info Panel ----
        info.appendChild(ui.info(
            'An <strong>Autoencoder</strong> learns to compress data into a low-dimensional latent representation and then reconstruct it. A <strong>Variational Autoencoder (VAE)</strong> adds a probabilistic twist, learning a smooth latent space ideal for generation.',
            [
                {
                    title: 'Dimensionality Reduction',
                    content: 'The encoder compresses high-dimensional input (here 8\u00d78 = 64 pixels) into a small latent vector (2D). This bottleneck forces the network to learn the most important features.'
                },
                {
                    title: 'AE vs VAE',
                    list: [
                        'AE: Deterministic encoding. Latent space may have gaps and discontinuities.',
                        'VAE: Probabilistic encoding (\u03BC, \u03C3). Latent space is smooth and continuous.',
                        'VAE uses the reparameterization trick: z = \u03BC + \u03C3 \u22C5 \u03B5, \u03B5 ~ N(0,1)',
                        'VAE adds KL divergence loss to regularize the latent space'
                    ]
                },
                {
                    title: 'Latent Space',
                    content: 'The 2D latent space shows where each pattern is encoded. In a VAE, nearby points decode to similar patterns, enabling smooth interpolation and generation of new patterns.'
                },
                {
                    title: 'Applications',
                    list: [
                        'Image generation and editing',
                        'Denoising and inpainting',
                        'Anomaly detection (high reconstruction error = anomaly)',
                        'Data compression and feature learning'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Toggle VAE mode to see the difference in latent space structure',
                        'Click/drag in latent space to decode arbitrary points',
                        'Watch interpolation between two patterns in latent space',
                        'Hover encoded points to see their latent coordinates'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Autoencoder Loss',
            '\\mathcal{L}_{AE} = \\|x - \\hat{x}\\|^2 = \\|x - D(E(x))\\|^2',
            'The AE minimizes reconstruction error between input x and decoded output.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'VAE Loss (ELBO)',
            '\\mathcal{L}_{VAE} = \\underbrace{\\mathbb{E}_{q(z|x)}[-\\log p(x|z)]}_{\\text{Reconstruction}} + \\underbrace{D_{KL}(q(z|x) \\| p(z))}_{\\text{Regularization}}',
            'The VAE loss balances reconstruction quality with latent space regularity.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'KL Divergence',
            'D_{KL}(q(z|x) \\| p(z)) = -\\frac{1}{2} \\sum_{j=1}^{d} \\left(1 + \\log \\sigma_j^2 - \\mu_j^2 - \\sigma_j^2\\right)',
            'Measures how far the learned posterior q(z|x) is from the prior p(z) = N(0,I).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Reparameterization Trick',
            'z = \\mu + \\sigma \\odot \\epsilon, \\quad \\epsilon \\sim \\mathcal{N}(0, I)',
            'Enables backpropagation through the stochastic sampling step by separating the randomness.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Encoder Output (VAE)',
            'q(z|x) = \\mathcal{N}(z; \\mu(x), \\text{diag}(\\sigma^2(x)))',
            'The encoder outputs parameters of a Gaussian distribution, not a single point.'
        ));

        // ---- Init ----
        initPatterns();
        initNetworks();
        updateEncodedPoints();
        doResize();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },
    resize() {}
});
