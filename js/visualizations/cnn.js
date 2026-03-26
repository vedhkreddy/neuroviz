/* ============================================
   CNN (Convolutional Neural Network) Visualization
   ============================================ */
NeuroViz.register({
    id: 'cnn',
    name: 'Convolutional Neural Network',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, animate } = NeuroViz;
        const canvasObj = NeuroViz.createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W = canvasObj.width, H = canvasObj.height;

        // ---- State ----
        const state = {
            playing: false,
            speed: 1,
            stepTimer: 0,
            kernelSize: 3,
            stride: 1,
            padding: 0,
            selectedPreset: 'edge-h',
            showReLU: true,
            currentLayer: 0, // 0=conv1, 1=pool1, 2=conv2, 3=pool2
            convStep: 0,
            totalConvSteps: 0,
            highlightCell: null,  // {layer, row, col}
            receptiveField: null, // {startRow, startCol, size}
            mouseX: 0,
            mouseY: 0
        };

        // ---- Image Generation ----
        const IMG_SIZE = 16;
        let inputImage = generateImage('edges');

        function generateImage(pattern) {
            const img = [];
            for (let r = 0; r < IMG_SIZE; r++) {
                img[r] = [];
                for (let c = 0; c < IMG_SIZE; c++) {
                    let v = 0;
                    switch (pattern) {
                        case 'edges':
                            v = (c < IMG_SIZE / 2) ? 0.2 : 0.9;
                            if (c === Math.floor(IMG_SIZE / 2) - 1 || c === Math.floor(IMG_SIZE / 2)) v = 0.55;
                            v += (Math.random() - 0.5) * 0.05;
                            break;
                        case 'circle': {
                            const dx = c - IMG_SIZE / 2 + 0.5;
                            const dy = r - IMG_SIZE / 2 + 0.5;
                            const dist = Math.sqrt(dx * dx + dy * dy);
                            v = dist < IMG_SIZE * 0.35 ? 0.85 : 0.15;
                            if (Math.abs(dist - IMG_SIZE * 0.35) < 1.2) v = 0.5;
                            v += (Math.random() - 0.5) * 0.04;
                            break;
                        }
                        case 'diagonal':
                            v = (r + c < IMG_SIZE) ? 0.8 : 0.2;
                            if (Math.abs(r + c - IMG_SIZE) < 2) v = 0.5;
                            v += (Math.random() - 0.5) * 0.05;
                            break;
                        case 'cross':
                            v = 0.15;
                            if (Math.abs(r - IMG_SIZE / 2 + 0.5) < 2 || Math.abs(c - IMG_SIZE / 2 + 0.5) < 2) v = 0.85;
                            v += (Math.random() - 0.5) * 0.04;
                            break;
                        case 'gradient':
                            v = (r + c) / (2 * IMG_SIZE);
                            v += (Math.random() - 0.5) * 0.03;
                            break;
                        default:
                            v = Math.random();
                    }
                    img[r][c] = math.clamp(v, 0, 1);
                }
            }
            return img;
        }

        // ---- Kernel Presets ----
        const kernelPresets = {
            'edge-h': { name: 'Edge Horiz', values: [[-1,-1,-1],[0,0,0],[1,1,1]] },
            'edge-v': { name: 'Edge Vert', values: [[-1,0,1],[-1,0,1],[-1,0,1]] },
            'edge-d': { name: 'Edge Diag', values: [[0,1,0],[-1,0,1],[0,-1,0]] },
            'blur': { name: 'Blur', values: [[1/9,1/9,1/9],[1/9,1/9,1/9],[1/9,1/9,1/9]] },
            'sharpen': { name: 'Sharpen', values: [[0,-1,0],[-1,5,-1],[0,-1,0]] },
            'emboss': { name: 'Emboss', values: [[-2,-1,0],[-1,1,1],[0,1,2]] },
            'sobel-x': { name: 'Sobel X', values: [[-1,0,1],[-2,0,2],[-1,0,1]] },
            'sobel-y': { name: 'Sobel Y', values: [[-1,-2,-1],[0,0,0],[1,2,1]] }
        };

        let currentKernel = JSON.parse(JSON.stringify(kernelPresets['edge-h'].values));
        let customKernel = [[0,0,0],[0,1,0],[0,0,0]];

        // ---- Convolution Engine ----
        function computeOutputSize(inputSize, kernelSize, stride, padding) {
            return Math.floor((inputSize + 2 * padding - kernelSize) / stride) + 1;
        }

        function padImage(img, padding) {
            if (padding === 0) return img;
            const rows = img.length;
            const cols = img[0].length;
            const padded = [];
            for (let r = 0; r < rows + 2 * padding; r++) {
                padded[r] = [];
                for (let c = 0; c < cols + 2 * padding; c++) {
                    const sr = r - padding;
                    const sc = c - padding;
                    padded[r][c] = (sr >= 0 && sr < rows && sc >= 0 && sc < cols) ? img[sr][sc] : 0;
                }
            }
            return padded;
        }

        function convolve(img, kernel, stride, padding) {
            const padded = padImage(img, padding);
            const kSize = kernel.length;
            const outSize = computeOutputSize(img.length, kSize, stride, padding);
            const output = [];
            for (let r = 0; r < outSize; r++) {
                output[r] = [];
                for (let c = 0; c < outSize; c++) {
                    let sum = 0;
                    for (let kr = 0; kr < kSize; kr++) {
                        for (let kc = 0; kc < kSize; kc++) {
                            sum += padded[r * stride + kr][c * stride + kc] * kernel[kr][kc];
                        }
                    }
                    output[r][c] = sum;
                }
            }
            return output;
        }

        function applyReLU(fmap) {
            return fmap.map(row => row.map(v => Math.max(0, v)));
        }

        function maxPool(fmap, poolSize = 2) {
            const inSize = fmap.length;
            const outSize = Math.floor(inSize / poolSize);
            const output = [];
            const indices = [];
            for (let r = 0; r < outSize; r++) {
                output[r] = [];
                indices[r] = [];
                for (let c = 0; c < outSize; c++) {
                    let maxVal = -Infinity;
                    let maxR = 0, maxC = 0;
                    for (let pr = 0; pr < poolSize; pr++) {
                        for (let pc = 0; pc < poolSize; pc++) {
                            const val = fmap[r * poolSize + pr][c * poolSize + pc];
                            if (val > maxVal) {
                                maxVal = val;
                                maxR = r * poolSize + pr;
                                maxC = c * poolSize + pc;
                            }
                        }
                    }
                    output[r][c] = maxVal;
                    indices[r][c] = { r: maxR, c: maxC };
                }
            }
            return { output, indices };
        }

        // ---- Pipeline Computation ----
        let pipeline = {};

        function computePipeline() {
            const k1 = currentKernel;
            // Conv1
            const conv1Raw = convolve(inputImage, k1, state.stride, state.padding);
            const conv1 = state.showReLU ? applyReLU(conv1Raw) : conv1Raw;
            // Pool1
            const pool1Result = maxPool(conv1);
            // Conv2 with a second kernel (simple edge detector)
            const k2 = kernelPresets['edge-v'].values;
            const conv2Raw = convolve(pool1Result.output, k2, 1, 0);
            const conv2 = state.showReLU ? applyReLU(conv2Raw) : conv2Raw;
            // Pool2
            const pool2Result = maxPool(conv2);

            pipeline = {
                input: inputImage,
                conv1Raw,
                conv1,
                pool1: pool1Result.output,
                pool1Indices: pool1Result.indices,
                conv2Raw,
                conv2,
                pool2: pool2Result.output,
                pool2Indices: pool2Result.indices
            };

            const outSize = computeOutputSize(IMG_SIZE, state.kernelSize, state.stride, state.padding);
            state.totalConvSteps = outSize * outSize;
        }

        computePipeline();

        // ---- Normalize for display ----
        function normalizeMap(fmap) {
            let mn = Infinity, mx = -Infinity;
            for (let r = 0; r < fmap.length; r++) {
                for (let c = 0; c < fmap[r].length; c++) {
                    mn = Math.min(mn, fmap[r][c]);
                    mx = Math.max(mx, fmap[r][c]);
                }
            }
            if (mx === mn) return fmap.map(row => row.map(() => 0.5));
            return fmap.map(row => row.map(v => (v - mn) / (mx - mn)));
        }

        // ---- Drawing ----
        function drawGrid(x, y, data, cellSize, opts = {}) {
            const { label, highlight, highlightColor, partialFill, maxStep, showValues, border } = opts;
            const rows = data.length;
            const cols = data[0].length;
            const norm = normalizeMap(data);

            // Label
            if (label) {
                draw.text(ctx, label, x + (cols * cellSize) / 2, y - 10, {
                    color: colors.white, size: 10, weight: '600', mono: true
                });
            }

            for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                    const step = r * cols + c;
                    const cx = x + c * cellSize;
                    const cy = y + r * cellSize;

                    if (partialFill && step >= maxStep) {
                        // Unfilled cell
                        ctx.fillStyle = 'rgba(12, 12, 36, 0.5)';
                        ctx.fillRect(cx, cy, cellSize, cellSize);
                        ctx.strokeStyle = 'rgba(255,255,255,0.05)';
                        ctx.lineWidth = 0.5;
                        ctx.strokeRect(cx, cy, cellSize, cellSize);
                        continue;
                    }

                    const val = norm[r][c];
                    draw.heatmapCell(ctx, cx, cy, cellSize, cellSize, val, { border: true });

                    if (showValues && cellSize >= 20) {
                        draw.text(ctx, data[r][c].toFixed(1), cx + cellSize / 2, cy + cellSize / 2, {
                            size: Math.min(8, cellSize * 0.35), mono: true,
                            color: val > 0.5 ? 'rgba(0,0,0,0.7)' : 'rgba(255,255,255,0.7)'
                        });
                    }

                    // Highlight
                    if (highlight) {
                        const { startR, startC, endR, endC } = highlight;
                        if (r >= startR && r < endR && c >= startC && c < endC) {
                            ctx.strokeStyle = highlightColor || colors.cyan;
                            ctx.lineWidth = 2;
                            ctx.strokeRect(cx, cy, cellSize, cellSize);
                        }
                    }
                }
            }

            // Border
            if (border !== false) {
                ctx.strokeStyle = 'rgba(255,255,255,0.1)';
                ctx.lineWidth = 1;
                ctx.strokeRect(x, y, cols * cellSize, rows * cellSize);
            }
        }

        function drawKernelOverlay(x, y, cellSize, kernelRow, kernelCol) {
            const kSize = currentKernel.length;
            const startR = kernelRow * state.stride;
            const startC = kernelCol * state.stride;

            // Glow border around kernel position on input
            ctx.save();
            ctx.shadowColor = colors.cyan;
            ctx.shadowBlur = 12;
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.strokeRect(
                x + startC * cellSize - 1,
                y + startR * cellSize - 1,
                kSize * cellSize + 2,
                kSize * cellSize + 2
            );
            ctx.restore();
        }

        function drawKernelEditor(x, y, cellSize) {
            const kSize = currentKernel.length;
            draw.text(ctx, 'Kernel', x + (kSize * cellSize) / 2, y - 12, {
                color: colors.cyan, size: 11, weight: '600', mono: true
            });

            for (let r = 0; r < kSize; r++) {
                for (let c = 0; c < kSize; c++) {
                    const cx = x + c * cellSize;
                    const cy = y + r * cellSize;
                    const val = currentKernel[r][c];
                    const norm = math.clamp((val + 2) / 4, 0, 1);

                    // Cell background with glow
                    ctx.save();
                    const isActive = state.playing && isKernelCellActive(r, c);
                    if (isActive) {
                        ctx.shadowColor = colors.yellow;
                        ctx.shadowBlur = 15;
                    }
                    draw.heatmapCell(ctx, cx, cy, cellSize, cellSize, norm, { colormap: 'coolwarm', border: true });
                    ctx.restore();

                    // Value text
                    draw.text(ctx, val.toFixed(1), cx + cellSize / 2, cy + cellSize / 2, {
                        size: Math.min(10, cellSize * 0.4), mono: true,
                        color: '#fff', weight: '600'
                    });
                }
            }

            // Border glow
            ctx.save();
            ctx.shadowColor = colors.cyan;
            ctx.shadowBlur = 8;
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(x, y, kSize * cellSize, kSize * cellSize);
            ctx.restore();
        }

        function isKernelCellActive(kr, kc) {
            if (!state.playing && state.convStep === 0) return false;
            const outSize = computeOutputSize(IMG_SIZE, state.kernelSize, state.stride, state.padding);
            const step = Math.min(state.convStep, state.totalConvSteps - 1);
            const outR = Math.floor(step / outSize);
            const outC = step % outSize;
            // The kernel cell is "active" during computation
            return true;
        }

        function drawMathOverlay(x, y, outR, outC) {
            const kSize = currentKernel.length;
            const padded = padImage(inputImage, state.padding);
            const startR = outR * state.stride;
            const startC = outC * state.stride;

            let sum = 0;
            const terms = [];
            for (let kr = 0; kr < kSize; kr++) {
                for (let kc = 0; kc < kSize; kc++) {
                    const imgVal = padded[startR + kr] ? (padded[startR + kr][startC + kc] || 0) : 0;
                    const kVal = currentKernel[kr][kc];
                    const product = imgVal * kVal;
                    sum += product;
                    terms.push({ imgVal, kVal, product });
                }
            }

            // Draw glass panel
            const panelW = 220;
            const panelH = 70;
            ctx.save();
            ctx.fillStyle = 'rgba(6, 6, 15, 0.9)';
            ctx.strokeStyle = 'rgba(0, 229, 255, 0.3)';
            ctx.lineWidth = 1;
            draw.roundRect(ctx, x, y, panelW, panelH, 6, 'rgba(6, 6, 15, 0.9)', 'rgba(0, 229, 255, 0.3)');

            draw.text(ctx, `Conv[${outR},${outC}]`, x + panelW / 2, y + 14, {
                color: colors.cyan, size: 10, weight: '600', mono: true
            });

            // Show sum calculation
            const topTerms = terms.slice(0, 4);
            let mathStr = topTerms.map(t =>
                `${t.imgVal.toFixed(1)}*${t.kVal.toFixed(1)}`
            ).join(' + ');
            if (terms.length > 4) mathStr += ' + ...';

            draw.text(ctx, mathStr, x + panelW / 2, y + 34, {
                color: 'rgba(255,255,255,0.7)', size: 8, mono: true
            });

            draw.text(ctx, `= ${sum.toFixed(3)}`, x + panelW / 2, y + 52, {
                color: colors.yellow, size: 11, weight: '700', mono: true
            });

            ctx.restore();
        }

        function drawPoolingOverlay(x, y, poolMap, indices, cellSize) {
            if (!indices) return;
            const rows = indices.length;
            const cols = indices[0].length;

            for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                    const idx = indices[r][c];
                    // Highlight the max cell in the source map
                    const srcX = x + idx.c * cellSize;
                    const srcY = y + idx.r * cellSize;
                    ctx.save();
                    ctx.shadowColor = colors.green;
                    ctx.shadowBlur = 6;
                    ctx.strokeStyle = colors.green;
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(srcX + 1, srcY + 1, cellSize - 2, cellSize - 2);
                    ctx.restore();
                }
            }
        }

        function drawReceptiveField(inputX, inputY, cellSize) {
            if (!state.highlightCell) return;
            const { layer, row, col } = state.highlightCell;

            let rf = computeReceptiveField(layer, row, col);
            if (!rf) return;

            // Highlight on input image
            ctx.save();
            ctx.strokeStyle = colors.magenta;
            ctx.shadowColor = colors.magenta;
            ctx.shadowBlur = 15;
            ctx.lineWidth = 2;
            ctx.setLineDash([4, 3]);
            ctx.strokeRect(
                inputX + rf.startC * cellSize - 1,
                inputY + rf.startR * cellSize - 1,
                (rf.endC - rf.startC) * cellSize + 2,
                (rf.endR - rf.startR) * cellSize + 2
            );
            ctx.setLineDash([]);
            ctx.restore();

            // Label
            draw.text(ctx, `Receptive Field: ${rf.endR - rf.startR}x${rf.endC - rf.startC}`,
                inputX + (IMG_SIZE * cellSize) / 2, inputY + IMG_SIZE * cellSize + 14, {
                    color: colors.magenta, size: 9, mono: true
                }
            );
        }

        function computeReceptiveField(layer, row, col) {
            const kSize = state.kernelSize;
            const stride = state.stride;

            switch (layer) {
                case 0: { // conv1
                    const startR = row * stride - state.padding;
                    const startC = col * stride - state.padding;
                    return {
                        startR: Math.max(0, startR),
                        startC: Math.max(0, startC),
                        endR: Math.min(IMG_SIZE, startR + kSize),
                        endC: Math.min(IMG_SIZE, startC + kSize)
                    };
                }
                case 1: { // pool1
                    const pStartR = row * 2;
                    const pStartC = col * 2;
                    const cStartR = pStartR * stride - state.padding;
                    const cStartC = pStartC * stride - state.padding;
                    return {
                        startR: Math.max(0, cStartR),
                        startC: Math.max(0, cStartC),
                        endR: Math.min(IMG_SIZE, cStartR + kSize + 1),
                        endC: Math.min(IMG_SIZE, cStartC + kSize + 1)
                    };
                }
                case 2: { // conv2
                    const p1StartR = row;
                    const p1StartC = col;
                    const effectiveR = p1StartR * 2 * stride - state.padding;
                    const effectiveC = p1StartC * 2 * stride - state.padding;
                    return {
                        startR: Math.max(0, effectiveR),
                        startC: Math.max(0, effectiveC),
                        endR: Math.min(IMG_SIZE, effectiveR + kSize + 3),
                        endC: Math.min(IMG_SIZE, effectiveC + kSize + 3)
                    };
                }
                case 3: { // pool2
                    return { startR: 0, startC: 0, endR: IMG_SIZE, endC: IMG_SIZE };
                }
                default: return null;
            }
        }

        // ---- Arrow between layers ----
        function drawLayerArrow(x1, y1, x2, y2, label) {
            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;
            draw.arrow(ctx, x1, midY, x2 - 6, midY, 'rgba(255,255,255,0.2)', 1.5, 6);
            if (label) {
                draw.text(ctx, label, midX, midY - 10, {
                    color: 'rgba(255,255,255,0.4)', size: 8, mono: true
                });
            }
        }

        // ---- Layout computation ----
        function getLayout() {
            const pad = 30;
            const inputCellSize = Math.min(14, (H - 120) / IMG_SIZE);
            const inputW = IMG_SIZE * inputCellSize;
            const inputH = IMG_SIZE * inputCellSize;

            const conv1Size = computeOutputSize(IMG_SIZE, state.kernelSize, state.stride, state.padding);
            const conv1CellSize = Math.min(14, (H - 120) / Math.max(conv1Size, 1));
            const conv1W = conv1Size * conv1CellSize;

            const pool1Size = Math.floor(conv1Size / 2);
            const pool1CellSize = Math.min(16, (H - 120) / Math.max(pool1Size, 1));

            const conv2Size = pool1Size >= 3 ? computeOutputSize(pool1Size, 3, 1, 0) : 0;
            const conv2CellSize = conv2Size > 0 ? Math.min(18, (H - 120) / Math.max(conv2Size, 1)) : 0;

            const pool2Size = conv2Size > 0 ? Math.floor(conv2Size / 2) : 0;
            const pool2CellSize = pool2Size > 0 ? Math.min(22, (H - 120) / Math.max(pool2Size, 1)) : 0;

            const kernelCellSize = Math.min(28, (H - 100) / 6);
            const spacing = 50;
            const totalW = inputW + spacing + conv1W + spacing +
                (pool1Size > 0 ? pool1Size * pool1CellSize + spacing : 0) +
                (conv2Size > 0 ? conv2Size * conv2CellSize + spacing : 0) +
                (pool2Size > 0 ? pool2Size * pool2CellSize : 0);

            const startX = Math.max(pad, (W - totalW) / 2);
            const topY = 50;

            let cx = startX;
            const layout = {
                input: { x: cx, y: topY, cellSize: inputCellSize, size: IMG_SIZE },
                kernelDisplay: { x: 0, y: 0, cellSize: kernelCellSize }
            };
            cx += inputW + spacing;

            layout.conv1 = { x: cx, y: topY, cellSize: conv1CellSize, size: conv1Size };
            cx += conv1W + spacing;

            if (pool1Size > 0) {
                layout.pool1 = { x: cx, y: topY, cellSize: pool1CellSize, size: pool1Size };
                cx += pool1Size * pool1CellSize + spacing;
            }

            if (conv2Size > 0) {
                layout.conv2 = { x: cx, y: topY, cellSize: conv2CellSize, size: conv2Size };
                cx += conv2Size * conv2CellSize + spacing;
            }

            if (pool2Size > 0) {
                layout.pool2 = { x: cx, y: topY, cellSize: pool2CellSize, size: pool2Size };
            }

            // Kernel display below input
            layout.kernelDisplay.x = startX;
            layout.kernelDisplay.y = topY + inputH + 30;

            return layout;
        }

        // ---- Main Render ----
        function render(time) {
            const dpr = window.devicePixelRatio || 1;
            ctx.save();
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            const layout = getLayout();

            // Title
            draw.text(ctx, 'Convolutional Neural Network', W / 2, 22, {
                color: colors.cyan, size: 14, weight: '700'
            });

            // Input image
            drawGrid(layout.input.x, layout.input.y, inputImage, layout.input.cellSize, {
                label: `Input ${IMG_SIZE}x${IMG_SIZE}`, showValues: false, border: true
            });

            // Current convolution position overlay
            if (pipeline.conv1 && state.totalConvSteps > 0) {
                const outSize = pipeline.conv1.length;
                const step = Math.min(state.convStep, state.totalConvSteps - 1);
                const outR = Math.floor(step / outSize);
                const outC = step % outSize;

                if (state.playing || state.convStep > 0) {
                    drawKernelOverlay(layout.input.x, layout.input.y, layout.input.cellSize, outR, outC);
                }

                // Conv1 feature map (partial fill during animation)
                drawGrid(layout.conv1.x, layout.conv1.y, pipeline.conv1, layout.conv1.cellSize, {
                    label: `Conv1 ${outSize}x${outSize}`,
                    partialFill: state.playing || state.convStep < state.totalConvSteps,
                    maxStep: state.convStep,
                    showValues: layout.conv1.cellSize >= 18,
                    border: true,
                    highlight: (state.playing || state.convStep > 0) ? {
                        startR: outR, startC: outC, endR: outR + 1, endC: outC + 1
                    } : null,
                    highlightColor: colors.yellow
                });

                // Math overlay for current step
                if ((state.playing || state.convStep > 0) && state.convStep < state.totalConvSteps) {
                    drawMathOverlay(
                        layout.conv1.x, layout.conv1.y + outSize * layout.conv1.cellSize + 8,
                        outR, outC
                    );
                }

                // Arrow between input and conv1
                drawLayerArrow(
                    layout.input.x + IMG_SIZE * layout.input.cellSize,
                    layout.input.y + (IMG_SIZE * layout.input.cellSize) / 2,
                    layout.conv1.x,
                    layout.conv1.y + (outSize * layout.conv1.cellSize) / 2,
                    'Conv'
                );
            }

            // Pool1
            if (pipeline.pool1 && layout.pool1 && state.convStep >= state.totalConvSteps) {
                drawGrid(layout.pool1.x, layout.pool1.y, pipeline.pool1, layout.pool1.cellSize, {
                    label: `MaxPool ${pipeline.pool1.length}x${pipeline.pool1.length}`,
                    showValues: layout.pool1.cellSize >= 18,
                    border: true
                });

                // Show which cells were chosen by max pooling
                if (pipeline.pool1Indices && layout.conv1) {
                    drawPoolingOverlay(
                        layout.conv1.x, layout.conv1.y,
                        pipeline.pool1, pipeline.pool1Indices,
                        layout.conv1.cellSize
                    );
                }

                drawLayerArrow(
                    layout.conv1.x + pipeline.conv1.length * layout.conv1.cellSize,
                    layout.conv1.y + (pipeline.conv1.length * layout.conv1.cellSize) / 2,
                    layout.pool1.x,
                    layout.pool1.y + (pipeline.pool1.length * layout.pool1.cellSize) / 2,
                    'Pool'
                );
            }

            // Conv2
            if (pipeline.conv2 && pipeline.conv2.length > 0 && layout.conv2 && state.convStep >= state.totalConvSteps) {
                drawGrid(layout.conv2.x, layout.conv2.y, pipeline.conv2, layout.conv2.cellSize, {
                    label: `Conv2 ${pipeline.conv2.length}x${pipeline.conv2.length}`,
                    showValues: layout.conv2.cellSize >= 18,
                    border: true
                });

                if (layout.pool1) {
                    drawLayerArrow(
                        layout.pool1.x + pipeline.pool1.length * layout.pool1.cellSize,
                        layout.pool1.y + (pipeline.pool1.length * layout.pool1.cellSize) / 2,
                        layout.conv2.x,
                        layout.conv2.y + (pipeline.conv2.length * layout.conv2.cellSize) / 2,
                        'Conv'
                    );
                }
            }

            // Pool2
            if (pipeline.pool2 && pipeline.pool2.length > 0 && layout.pool2 && state.convStep >= state.totalConvSteps) {
                drawGrid(layout.pool2.x, layout.pool2.y, pipeline.pool2, layout.pool2.cellSize, {
                    label: `Pool2 ${pipeline.pool2.length}x${pipeline.pool2.length}`,
                    showValues: layout.pool2.cellSize >= 18,
                    border: true
                });

                if (layout.conv2) {
                    drawLayerArrow(
                        layout.conv2.x + pipeline.conv2.length * layout.conv2.cellSize,
                        layout.conv2.y + (pipeline.conv2.length * layout.conv2.cellSize) / 2,
                        layout.pool2.x,
                        layout.pool2.y + (pipeline.pool2.length * layout.pool2.cellSize) / 2,
                        'Pool'
                    );
                }
            }

            // Kernel editor display
            drawKernelEditor(layout.kernelDisplay.x, layout.kernelDisplay.y, layout.kernelDisplay.cellSize);

            // ReLU indicator
            if (state.showReLU) {
                const ky = layout.kernelDisplay.y + state.kernelSize * layout.kernelDisplay.cellSize + 16;
                draw.text(ctx, 'ReLU: ON (negative values clipped to 0)', layout.kernelDisplay.x + 60, ky, {
                    color: colors.green, size: 9, mono: true, align: 'left'
                });
            }

            // Receptive field highlight
            drawReceptiveField(layout.input.x, layout.input.y, layout.input.cellSize);

            // Step counter
            draw.text(ctx, `Step: ${state.convStep}/${state.totalConvSteps}`, W - 20, H - 12, {
                color: 'rgba(255,255,255,0.3)', size: 9, mono: true, align: 'right'
            });

            ctx.restore();
        }

        // ---- Animation step ----
        function step() {
            if (state.convStep < state.totalConvSteps) {
                state.convStep++;
            }
        }

        let lastStepTime = 0;
        const stopAnim = animate((time) => {
            if (state.playing) {
                const interval = Math.max(30, 300 / state.speed);
                if (time - lastStepTime > interval) {
                    step();
                    lastStepTime = time;
                    if (state.convStep >= state.totalConvSteps) {
                        state.playing = false;
                        if (playbackCtrl) playbackCtrl._setPlaying(false);
                    }
                }
            }
            render(time);
        });

        // ---- Click Handler ----
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const layout = getLayout();

            // Check clicks on feature maps for receptive field
            const maps = [
                { key: 'conv1', data: pipeline.conv1, layer: 0 },
                { key: 'pool1', data: pipeline.pool1, layer: 1 },
                { key: 'conv2', data: pipeline.conv2, layer: 2 },
                { key: 'pool2', data: pipeline.pool2, layer: 3 }
            ];

            state.highlightCell = null;

            for (const m of maps) {
                if (!m.data || !layout[m.key]) continue;
                const l = layout[m.key];
                const size = m.data.length;
                const row = Math.floor((my - l.y) / l.cellSize);
                const col = Math.floor((mx - l.x) / l.cellSize);
                if (row >= 0 && row < size && col >= 0 && col < size) {
                    state.highlightCell = { layer: m.layer, row, col };
                    break;
                }
            }

            // Check kernel editor clicks
            const kl = layout.kernelDisplay;
            const kSize = currentKernel.length;
            const kRow = Math.floor((my - kl.y) / kl.cellSize);
            const kCol = Math.floor((mx - kl.x) / kl.cellSize);
            if (kRow >= 0 && kRow < kSize && kCol >= 0 && kCol < kSize) {
                // Cycle kernel value
                const vals = [-2, -1, -0.5, 0, 0.5, 1, 2, 5];
                const curIdx = vals.indexOf(currentKernel[kRow][kCol]);
                currentKernel[kRow][kCol] = vals[(curIdx + 1) % vals.length];
                computePipeline();
                state.convStep = 0;
            }
        });

        // Mousemove for tooltip
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            state.mouseX = e.clientX - rect.left;
            state.mouseY = e.clientY - rect.top;

            const layout = getLayout();
            const l = layout.conv1;
            if (pipeline.conv1 && l) {
                const size = pipeline.conv1.length;
                const row = Math.floor((state.mouseY - l.y) / l.cellSize);
                const col = Math.floor((state.mouseX - l.x) / l.cellSize);
                if (row >= 0 && row < size && col >= 0 && col < size) {
                    const val = pipeline.conv1[row][col];
                    tooltip.show(e.clientX, e.clientY,
                        `Conv1[${row},${col}]`,
                        `${val.toFixed(4)}`
                    );
                    return;
                }
            }
            tooltip.hide();
        });

        canvas.addEventListener('mouseleave', () => tooltip.hide());

        // ---- Controls ----
        const ctrlSection = ui.section('Convolution');
        controls.appendChild(ctrlSection);

        // Image pattern
        const patternSelect = ui.select('Pattern', {
            options: [
                { value: 'edges', label: 'Vertical Edge' },
                { value: 'circle', label: 'Circle' },
                { value: 'diagonal', label: 'Diagonal' },
                { value: 'cross', label: 'Cross' },
                { value: 'gradient', label: 'Gradient' }
            ],
            value: 'edges',
            onChange: (v) => {
                inputImage = generateImage(v);
                computePipeline();
                state.convStep = 0;
            }
        });
        ctrlSection.appendChild(patternSelect);

        // Kernel preset
        const presetSelect = ui.select('Kernel', {
            options: Object.entries(kernelPresets).map(([k, v]) => ({ value: k, label: v.name })),
            value: 'edge-h',
            onChange: (v) => {
                state.selectedPreset = v;
                currentKernel = JSON.parse(JSON.stringify(kernelPresets[v].values));
                computePipeline();
                state.convStep = 0;
            }
        });
        ctrlSection.appendChild(presetSelect);

        // Stride
        const strideSlider = ui.slider('Stride', {
            min: 1, max: 3, value: 1, step: 1,
            onChange: (v) => {
                state.stride = v;
                computePipeline();
                state.convStep = 0;
            }
        });
        ctrlSection.appendChild(strideSlider);

        // Padding
        const paddingSlider = ui.slider('Padding', {
            min: 0, max: 2, value: 0, step: 1,
            onChange: (v) => {
                state.padding = v;
                computePipeline();
                state.convStep = 0;
            }
        });
        ctrlSection.appendChild(paddingSlider);

        // Speed
        const speedSlider = ui.slider('Speed', {
            min: 0.25, max: 5, value: 1, step: 0.25,
            onChange: (v) => { state.speed = v; }
        });
        ctrlSection.appendChild(speedSlider);

        // ReLU toggle
        const reluToggle = ui.toggle('ReLU Activation', {
            value: true,
            onChange: (v) => {
                state.showReLU = v;
                computePipeline();
                state.convStep = 0;
            }
        });
        ctrlSection.appendChild(reluToggle);

        // Playback
        const playbackCtrl = ui.playback({
            onPlay: () => {
                if (state.convStep >= state.totalConvSteps) state.convStep = 0;
                state.playing = true;
            },
            onPause: () => { state.playing = false; },
            onStep: () => {
                state.playing = false;
                step();
            },
            onReset: () => {
                state.playing = false;
                state.convStep = 0;
                state.highlightCell = null;
            }
        });
        ctrlSection.appendChild(playbackCtrl);

        // Complete pipeline button
        const completeBtn = ui.button('Complete Pipeline', {
            variant: 'primary',
            onClick: () => {
                state.convStep = state.totalConvSteps;
                state.playing = false;
                if (playbackCtrl) playbackCtrl._setPlaying(false);
            }
        });
        ctrlSection.appendChild(completeBtn);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Convolutional Neural Networks</strong> are the backbone of modern computer vision. They learn spatial hierarchies of features through learnable convolution kernels.',
            [
                {
                    title: 'How It Works',
                    list: [
                        'A small kernel slides across the input image',
                        'At each position, element-wise multiplication and summation produce one output value',
                        'The resulting <strong>feature map</strong> highlights specific patterns',
                        'Pooling reduces spatial dimensions while keeping important features'
                    ]
                },
                {
                    title: 'Key Properties',
                    list: [
                        '<strong>Translation invariance:</strong> detects patterns regardless of position',
                        '<strong>Parameter sharing:</strong> same kernel weights across all positions',
                        '<strong>Feature hierarchy:</strong> early layers detect edges, deeper layers detect complex shapes',
                        '<strong>Receptive field:</strong> each output neuron "sees" a local region of the input'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click on feature map cells to see their receptive field in the input',
                        'Click kernel cells to edit values manually',
                        'Use presets to see common edge detection and filter kernels'
                    ]
                },
                {
                    title: 'Applications',
                    content: 'Image classification (ResNet, VGG), object detection (YOLO, Faster R-CNN), semantic segmentation (U-Net), generative models (StyleGAN), and medical imaging.'
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Convolution Operation',
            '(I * K)[i,j] = \\sum_{m=0}^{k-1} \\sum_{n=0}^{k-1} I[i \\cdot s + m,\\, j \\cdot s + n] \\cdot K[m,n]',
            'I = input, K = kernel, s = stride, k = kernel size'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Output Size',
            'O = \\left\\lfloor \\frac{W - K + 2P}{S} \\right\\rfloor + 1',
            'W = input size, K = kernel size, P = padding, S = stride'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Max Pooling',
            'y_{i,j} = \\max_{(m,n) \\in R_{i,j}} x_{m,n}',
            'Selects the maximum value from each pooling region R'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'ReLU Activation',
            'f(x) = \\max(0, x)',
            'Clips negative values to zero, introducing non-linearity'
        ));

        // ---- Resize ----
        this._resize = () => {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            ctx = canvas.getContext('2d');
            ctx.scale(dims.ratio, dims.ratio);
        };

        this._stopAnim = stopAnim;
    },

    resize() {
        if (this._resize) this._resize();
    },

    destroy() {
        if (this._stopAnim) this._stopAnim();
        NeuroViz.tooltip.hide();
    }
});
