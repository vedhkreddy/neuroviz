/* ============================================
   Convolution Operations — Computer Vision
   ============================================ */
NeuroViz.register({
    id: 'conv-ops',
    name: 'Convolution Operations',
    category: 'computer-vision',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, animate } = NeuroViz;
        const canvasObj = NeuroViz.createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W = canvasObj.width, H = canvasObj.height;

        // ---- State ----
        const state = {
            playing: false,
            speed: 1,
            selectedPreset: 'sobel-x',
            stride: 1,
            threshold: 0.5,
            showPipeline: false,
            pipelineStage: 0, // 0=original, 1=blur, 2=gradient, 3=threshold
            animStep: 0,
            totalSteps: 0,
            editorOpen: false,
            mouseX: 0,
            mouseY: 0,
            showFrequency: false
        };

        // ---- Image Generation (32x32 photo-like) ----
        const IMG_SIZE = 32;

        function generateImage() {
            const img = [];
            for (let r = 0; r < IMG_SIZE; r++) {
                img[r] = [];
                for (let c = 0; c < IMG_SIZE; c++) {
                    let v = 0;

                    // Build up layers of structure for a photo-like pattern
                    // Background gradient
                    v += 0.15 + 0.2 * (r / IMG_SIZE);

                    // Large circular bright region (like a face/object)
                    const dx1 = (c - IMG_SIZE * 0.5) / IMG_SIZE;
                    const dy1 = (r - IMG_SIZE * 0.45) / IMG_SIZE;
                    const dist1 = Math.sqrt(dx1 * dx1 + dy1 * dy1);
                    if (dist1 < 0.35) v += 0.4 * (1 - dist1 / 0.35);

                    // Smaller bright spot (highlight)
                    const dx2 = (c - IMG_SIZE * 0.4) / IMG_SIZE;
                    const dy2 = (r - IMG_SIZE * 0.35) / IMG_SIZE;
                    const dist2 = Math.sqrt(dx2 * dx2 + dy2 * dy2);
                    if (dist2 < 0.12) v += 0.25;

                    // Dark region (shadow/feature)
                    const dx3 = (c - IMG_SIZE * 0.6) / IMG_SIZE;
                    const dy3 = (r - IMG_SIZE * 0.6) / IMG_SIZE;
                    const dist3 = Math.sqrt(dx3 * dx3 + dy3 * dy3);
                    if (dist3 < 0.15) v -= 0.2;

                    // Horizontal edge band
                    if (r >= IMG_SIZE * 0.7 && r <= IMG_SIZE * 0.75) v += 0.3;

                    // Vertical edge band
                    if (c >= IMG_SIZE * 0.15 && c <= IMG_SIZE * 0.2) v += 0.15;

                    // Diagonal texture
                    v += 0.05 * Math.sin((r + c) * 0.5);

                    // Subtle noise
                    v += (Math.random() - 0.5) * 0.06;

                    // Corner darken (vignette)
                    const cx = (c / IMG_SIZE - 0.5) * 2;
                    const cy = (r / IMG_SIZE - 0.5) * 2;
                    const vignette = Math.sqrt(cx * cx + cy * cy);
                    v -= Math.max(0, (vignette - 0.8)) * 0.5;

                    img[r][c] = math.clamp(v, 0, 1);
                }
            }
            return img;
        }

        let inputImage = generateImage();

        // ---- Kernel Presets ----
        const kernelPresets = {
            'sobel-x': {
                name: 'Sobel X',
                size: 3,
                values: [[-1,0,1],[-2,0,2],[-1,0,1]],
                desc: 'Detects vertical edges (horizontal gradients)'
            },
            'sobel-y': {
                name: 'Sobel Y',
                size: 3,
                values: [[-1,-2,-1],[0,0,0],[1,2,1]],
                desc: 'Detects horizontal edges (vertical gradients)'
            },
            'laplacian': {
                name: 'Laplacian',
                size: 3,
                values: [[0,1,0],[1,-4,1],[0,1,0]],
                desc: 'Detects edges in all directions (2nd derivative)'
            },
            'gaussian-3': {
                name: 'Gaussian 3x3',
                size: 3,
                values: [[1/16,2/16,1/16],[2/16,4/16,2/16],[1/16,2/16,1/16]],
                desc: 'Smooths image, removes high-frequency noise'
            },
            'gaussian-5': {
                name: 'Gaussian 5x5',
                size: 5,
                values: [
                    [1/256,4/256,6/256,4/256,1/256],
                    [4/256,16/256,24/256,16/256,4/256],
                    [6/256,24/256,36/256,24/256,6/256],
                    [4/256,16/256,24/256,16/256,4/256],
                    [1/256,4/256,6/256,4/256,1/256]
                ],
                desc: 'Stronger Gaussian blur with wider support'
            },
            'sharpen': {
                name: 'Sharpen',
                size: 3,
                values: [[0,-1,0],[-1,5,-1],[0,-1,0]],
                desc: 'Enhances edges and fine details'
            },
            'emboss': {
                name: 'Emboss',
                size: 3,
                values: [[-2,-1,0],[-1,1,1],[0,1,2]],
                desc: 'Creates a 3D relief effect with directional lighting'
            },
            'ridge': {
                name: 'Ridge Detection',
                size: 3,
                values: [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
                desc: 'Highlights ridges and thin structures'
            }
        };

        let currentKernel = JSON.parse(JSON.stringify(kernelPresets['sobel-x'].values));
        let kernelSize = 3;

        // ---- Convolution Engine ----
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

        function convolve(img, kernel, stride = 1, padding = 0) {
            const padded = padImage(img, padding);
            const kSize = kernel.length;
            const inSize = img.length;
            const outSize = Math.floor((inSize + 2 * padding - kSize) / stride) + 1;
            const output = [];
            for (let r = 0; r < outSize; r++) {
                output[r] = [];
                for (let c = 0; c < outSize; c++) {
                    let sum = 0;
                    for (let kr = 0; kr < kSize; kr++) {
                        for (let kc = 0; kc < kSize; kc++) {
                            const pr = r * stride + kr;
                            const pc = c * stride + kc;
                            if (pr < padded.length && pc < padded[0].length) {
                                sum += padded[pr][pc] * kernel[kr][kc];
                            }
                        }
                    }
                    output[r][c] = sum;
                }
            }
            return output;
        }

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

        function absNormalizeMap(fmap) {
            let mx = 0;
            for (let r = 0; r < fmap.length; r++) {
                for (let c = 0; c < fmap[r].length; c++) {
                    mx = Math.max(mx, Math.abs(fmap[r][c]));
                }
            }
            if (mx === 0) return fmap.map(row => row.map(() => 0.5));
            return fmap.map(row => row.map(v => (v / mx + 1) / 2));
        }

        function thresholdMap(fmap, thresh) {
            return fmap.map(row => row.map(v => Math.abs(v) > thresh ? 1 : 0));
        }

        // ---- Pipeline Computation ----
        let outputImage = [];
        let pipelineResults = {};

        function computeOutput() {
            const pad = Math.floor(kernelSize / 2);
            outputImage = convolve(inputImage, currentKernel, state.stride, pad);

            // Edge detection pipeline
            const gaussKernel = kernelPresets['gaussian-3'].values;
            const blurred = convolve(inputImage, gaussKernel, 1, 1);
            const sobelX = convolve(blurred, kernelPresets['sobel-x'].values, 1, 1);
            const sobelY = convolve(blurred, kernelPresets['sobel-y'].values, 1, 1);

            // Gradient magnitude
            const gradMag = [];
            const gRows = Math.min(sobelX.length, sobelY.length);
            const gCols = gRows > 0 ? Math.min(sobelX[0].length, sobelY[0].length) : 0;
            for (let r = 0; r < gRows; r++) {
                gradMag[r] = [];
                for (let c = 0; c < gCols; c++) {
                    gradMag[r][c] = Math.sqrt(sobelX[r][c] ** 2 + sobelY[r][c] ** 2);
                }
            }

            // Threshold
            let maxGrad = 0;
            for (let r = 0; r < gRows; r++) {
                for (let c = 0; c < gCols; c++) {
                    maxGrad = Math.max(maxGrad, gradMag[r][c]);
                }
            }
            const normGrad = maxGrad > 0
                ? gradMag.map(row => row.map(v => v / maxGrad))
                : gradMag;
            const thresholded = normGrad.map(row => row.map(v => v > state.threshold ? 1 : 0));

            pipelineResults = { blurred, sobelX, sobelY, gradMag: normGrad, thresholded };

            const outSize = Math.floor((IMG_SIZE + 2 * Math.floor(kernelSize / 2) - kernelSize) / state.stride) + 1;
            state.totalSteps = outSize * outSize;
        }

        computeOutput();

        // ---- Drawing Helpers ----
        function drawImageGrid(x, y, data, cellSize, opts = {}) {
            const { label, colormap, highlight, highlightColor, glow, partialFill, maxStep, binary } = opts;
            const rows = data.length;
            if (rows === 0) return;
            const cols = data[0].length;
            const norm = binary ? data : (colormap === 'raw' ? data : normalizeMap(data));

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
                        ctx.fillStyle = 'rgba(12, 12, 36, 0.5)';
                        ctx.fillRect(cx, cy, cellSize, cellSize);
                        continue;
                    }

                    const val = norm[r][c];
                    if (binary) {
                        ctx.fillStyle = val > 0.5 ? '#ffffff' : '#040410';
                        ctx.fillRect(cx, cy, cellSize, cellSize);
                    } else if (colormap === 'coolwarm') {
                        draw.heatmapCell(ctx, cx, cy, cellSize, cellSize, val, { colormap: 'coolwarm' });
                    } else {
                        // Grayscale
                        const g = Math.round(val * 255);
                        ctx.fillStyle = `rgb(${g},${g},${g})`;
                        ctx.fillRect(cx, cy, cellSize, cellSize);
                    }

                    if (cellSize >= 2) {
                        ctx.strokeStyle = 'rgba(255,255,255,0.02)';
                        ctx.lineWidth = 0.5;
                        ctx.strokeRect(cx, cy, cellSize, cellSize);
                    }
                }
            }

            // Glow border
            if (glow) {
                ctx.save();
                ctx.shadowColor = glow;
                ctx.shadowBlur = 10;
                ctx.strokeStyle = glow;
                ctx.lineWidth = 1.5;
                ctx.strokeRect(x - 1, y - 1, cols * cellSize + 2, rows * cellSize + 2);
                ctx.restore();
            } else {
                ctx.strokeStyle = 'rgba(255,255,255,0.1)';
                ctx.lineWidth = 1;
                ctx.strokeRect(x, y, cols * cellSize, rows * cellSize);
            }

            // Kernel position highlight
            if (highlight) {
                ctx.save();
                ctx.shadowColor = highlightColor || colors.cyan;
                ctx.shadowBlur = 12;
                ctx.strokeStyle = highlightColor || colors.cyan;
                ctx.lineWidth = 2;
                ctx.strokeRect(
                    x + highlight.c * cellSize - 1,
                    y + highlight.r * cellSize - 1,
                    highlight.size * cellSize + 2,
                    highlight.size * cellSize + 2
                );
                ctx.restore();
            }
        }

        function drawKernelHeatmap(x, y, cellSize) {
            const kSize = currentKernel.length;

            draw.text(ctx, 'Kernel', x + (kSize * cellSize) / 2, y - 14, {
                color: colors.cyan, size: 11, weight: '700', mono: true
            });

            // Find range for coloring
            let mn = Infinity, mx = -Infinity;
            for (let r = 0; r < kSize; r++) {
                for (let c = 0; c < kSize; c++) {
                    mn = Math.min(mn, currentKernel[r][c]);
                    mx = Math.max(mx, currentKernel[r][c]);
                }
            }
            const range = Math.max(Math.abs(mn), Math.abs(mx)) || 1;

            for (let r = 0; r < kSize; r++) {
                for (let c = 0; c < kSize; c++) {
                    const cx = x + c * cellSize;
                    const cy = y + r * cellSize;
                    const val = currentKernel[r][c];
                    const norm = (val / range + 1) / 2; // Map to 0..1

                    draw.heatmapCell(ctx, cx, cy, cellSize, cellSize, norm, { colormap: 'coolwarm', border: true });

                    // Value
                    const displayVal = Math.abs(val) < 0.01 ? '0' :
                        (Number.isInteger(val) ? val.toString() : val.toFixed(2));
                    draw.text(ctx, displayVal, cx + cellSize / 2, cy + cellSize / 2, {
                        size: Math.min(11, cellSize * 0.35), mono: true,
                        color: '#fff', weight: '600'
                    });
                }
            }

            // Glow border
            ctx.save();
            ctx.shadowColor = colors.cyan;
            ctx.shadowBlur = 10;
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 1.5;
            ctx.strokeRect(x - 1, y - 1, kSize * cellSize + 2, kSize * cellSize + 2);
            ctx.restore();
        }

        function drawFrequencyViz(x, y, w, h) {
            // Conceptual frequency domain visualization
            draw.text(ctx, 'Frequency Response (Conceptual)', x + w / 2, y - 10, {
                color: colors.purple, size: 10, weight: '600', mono: true
            });

            // Draw a 2D frequency grid
            const gridSize = 16;
            const cellW = w / gridSize;
            const cellH = h / gridSize;

            // Compute rough frequency response of the kernel
            for (let fr = 0; fr < gridSize; fr++) {
                for (let fc = 0; fc < gridSize; fc++) {
                    // Approximate: kernel response to sinusoidal patterns
                    const fxNorm = (fc - gridSize / 2) / (gridSize / 2);
                    const fyNorm = (fr - gridSize / 2) / (gridSize / 2);
                    const freq = Math.sqrt(fxNorm * fxNorm + fyNorm * fyNorm);

                    let response = 0;
                    const kSize = currentKernel.length;
                    for (let kr = 0; kr < kSize; kr++) {
                        for (let kc = 0; kc < kSize; kc++) {
                            const phase = 2 * Math.PI * (fxNorm * kc / kSize + fyNorm * kr / kSize);
                            response += currentKernel[kr][kc] * Math.cos(phase);
                        }
                    }
                    const magnitude = Math.abs(response);
                    const norm = math.clamp(magnitude / 6, 0, 1);

                    const cx = x + fc * cellW;
                    const cy = y + fr * cellH;
                    draw.heatmapCell(ctx, cx, cy, cellW, cellH, norm, { colormap: 'plasma' });
                }
            }

            ctx.strokeStyle = 'rgba(179, 136, 255, 0.3)';
            ctx.lineWidth = 1;
            ctx.strokeRect(x, y, w, h);

            // Labels
            draw.text(ctx, 'Low freq', x + w / 2, y + h + 12, {
                color: 'rgba(255,255,255,0.3)', size: 8, mono: true
            });
            draw.text(ctx, 'High freq', x + w - 5, y + h + 12, {
                color: 'rgba(255,255,255,0.3)', size: 8, mono: true, align: 'right'
            });
        }

        function drawEdgePipeline(baseX, baseY) {
            const stages = [
                { label: 'Original', data: inputImage },
                { label: 'Gaussian Blur', data: pipelineResults.blurred || inputImage },
                { label: 'Gradient Mag.', data: pipelineResults.gradMag || inputImage },
                { label: `Threshold (${state.threshold.toFixed(2)})`, data: pipelineResults.thresholded || inputImage, binary: true }
            ];

            const cellSize = Math.min(6, Math.floor((W - 80) / (IMG_SIZE * 4 + 60)));
            const gridW = IMG_SIZE * cellSize;
            const spacing = Math.max(15, (W - 60 - gridW * 4) / 3);
            let cx = baseX;

            for (let i = 0; i < stages.length; i++) {
                const s = stages[i];
                const isActive = state.showPipeline && i <= state.pipelineStage;
                const alpha = isActive ? 1 : 0.3;

                ctx.save();
                ctx.globalAlpha = alpha;
                drawImageGrid(cx, baseY, s.data, cellSize, {
                    label: s.label,
                    binary: s.binary,
                    glow: isActive ? (i === state.pipelineStage ? colors.magenta : 'rgba(255,45,120,0.3)') : null
                });
                ctx.restore();

                // Arrow to next
                if (i < stages.length - 1) {
                    const arrowX1 = cx + gridW + 3;
                    const arrowX2 = cx + gridW + spacing - 3;
                    const arrowY = baseY + (IMG_SIZE * cellSize) / 2;
                    ctx.globalAlpha = isActive ? 0.6 : 0.15;
                    draw.arrow(ctx, arrowX1, arrowY, arrowX2, arrowY, colors.magenta, 1.5, 5);
                    ctx.globalAlpha = 1;
                }

                cx += gridW + spacing;
            }
        }

        // ---- Main Render ----
        function render(time) {
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            // Title
            draw.text(ctx, 'Convolution Operations', W / 2, 20, {
                color: colors.magenta, size: 14, weight: '700'
            });

            const pad = Math.floor(kernelSize / 2);
            const outSize = outputImage.length;
            const cellSize = Math.min(8, Math.floor((H - 200) / IMG_SIZE));
            const gridW = IMG_SIZE * cellSize;
            const outGridW = outSize > 0 ? outSize * cellSize : 0;

            // Layout: before | kernel | after (side by side)
            const totalWidth = gridW + 120 + outGridW + (kernelSize * 30) + 40;
            const startX = Math.max(20, (W - totalWidth) / 2);
            const topY = 50;

            // Kernel animation position
            let kernelHighlight = null;
            if (state.playing && state.animStep < state.totalSteps && outSize > 0) {
                const outR = Math.floor(state.animStep / outSize);
                const outC = state.animStep % outSize;
                const srcR = outR * state.stride;
                const srcC = outC * state.stride;
                kernelHighlight = { r: srcR - pad, c: srcC - pad, size: kernelSize };
                // Clamp for padded case
                kernelHighlight.r = Math.max(0, kernelHighlight.r);
                kernelHighlight.c = Math.max(0, kernelHighlight.c);
            }

            // Input image
            drawImageGrid(startX, topY, inputImage, cellSize, {
                label: `Input ${IMG_SIZE}x${IMG_SIZE}`,
                highlight: kernelHighlight,
                highlightColor: colors.cyan
            });

            // Arrow
            const arrowX1 = startX + gridW + 8;
            const kernelAreaX = arrowX1 + 15;
            const arrowX2 = kernelAreaX + kernelSize * 30 + 15;

            const midY = topY + (IMG_SIZE * cellSize) / 2;
            draw.arrow(ctx, arrowX1, midY, kernelAreaX - 5, midY, 'rgba(255,255,255,0.2)', 1.5, 6);
            draw.text(ctx, '*', (arrowX1 + kernelAreaX) / 2, midY - 12, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Kernel heatmap
            const kernelCellSize = 30;
            const kernelY = midY - (kernelSize * kernelCellSize) / 2;
            drawKernelHeatmap(kernelAreaX, kernelY, kernelCellSize);

            // Arrow from kernel to output
            draw.arrow(ctx, arrowX2, midY, arrowX2 + 20, midY, 'rgba(255,255,255,0.2)', 1.5, 6);
            draw.text(ctx, '=', arrowX2 + 10, midY - 12, {
                color: colors.yellow, size: 16, weight: '700'
            });

            // Output image
            const outputX = arrowX2 + 28;
            if (outSize > 0) {
                const outputHighlight = (state.playing && state.animStep < state.totalSteps) ? {
                    r: Math.floor(state.animStep / outSize),
                    c: state.animStep % outSize,
                    size: 1
                } : null;

                drawImageGrid(outputX, topY, outputImage, cellSize, {
                    label: `Output ${outSize}x${outSize}`,
                    colormap: 'coolwarm',
                    partialFill: state.playing,
                    maxStep: state.animStep,
                    glow: colors.yellow,
                    highlight: outputHighlight,
                    highlightColor: colors.yellow
                });
            }

            // Current computation overlay
            if (state.playing && state.animStep < state.totalSteps && outSize > 0) {
                const outR = Math.floor(state.animStep / outSize);
                const outC = state.animStep % outSize;
                const val = outputImage[outR] ? outputImage[outR][outC] : 0;

                // Math computation box
                const boxW = 180;
                const boxH = 50;
                const boxX = outputX + outGridW + 10;
                const boxY = topY + 10;
                draw.roundRect(ctx, boxX, boxY, boxW, boxH, 6, 'rgba(6,6,15,0.92)', 'rgba(0,229,255,0.3)');
                draw.text(ctx, `out[${outR},${outC}]`, boxX + boxW / 2, boxY + 16, {
                    color: colors.cyan, size: 10, weight: '600', mono: true
                });
                draw.text(ctx, `= ${val.toFixed(4)}`, boxX + boxW / 2, boxY + 34, {
                    color: colors.yellow, size: 12, weight: '700', mono: true
                });
            }

            // Preset description
            const preset = kernelPresets[state.selectedPreset];
            if (preset) {
                draw.text(ctx, preset.desc, startX + gridW / 2, topY + IMG_SIZE * cellSize + 16, {
                    color: 'rgba(255,255,255,0.4)', size: 9, mono: true, align: 'center'
                });
            }

            // Frequency domain visualization
            if (state.showFrequency) {
                const freqSize = Math.min(130, (H - IMG_SIZE * cellSize - 120));
                const freqX = W - freqSize - 30;
                const freqY = topY;
                drawFrequencyViz(freqX, freqY, freqSize, freqSize);
            }

            // Edge detection pipeline
            const pipelineY = topY + IMG_SIZE * cellSize + 40;
            if (pipelineY + IMG_SIZE * 6 + 30 < H) {
                draw.line(ctx, 20, pipelineY - 10, W - 20, pipelineY - 10, 'rgba(255,255,255,0.05)', 1);
                draw.text(ctx, 'Edge Detection Pipeline', W / 2, pipelineY + 2, {
                    color: colors.magenta, size: 11, weight: '700'
                });
                drawEdgePipeline(startX, pipelineY + 20);
            }

            // Step counter
            draw.text(ctx, `Step: ${state.animStep}/${state.totalSteps}`, W - 20, H - 12, {
                color: 'rgba(255,255,255,0.3)', size: 9, mono: true, align: 'right'
            });
        }

        // ---- Animation ----
        function step() {
            if (state.animStep < state.totalSteps) {
                state.animStep++;
            }
        }

        let lastStepTime = 0;
        const stopAnim = animate((time) => {
            if (state.playing) {
                const interval = Math.max(10, 150 / state.speed);
                if (time - lastStepTime > interval) {
                    step();
                    lastStepTime = time;
                    if (state.animStep >= state.totalSteps) {
                        state.playing = false;
                        if (playbackCtrl) playbackCtrl._setPlaying(false);
                    }
                }
            }
            render(time);
        });

        // ---- Mouse interactions ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const cellSize = Math.min(8, Math.floor((H - 200) / IMG_SIZE));
            const gridW = IMG_SIZE * cellSize;
            const totalWidth = gridW + 120 + (outputImage.length * cellSize) + (kernelSize * 30) + 40;
            const startX = Math.max(20, (W - totalWidth) / 2);
            const topY = 50;

            // Over input?
            const ir = Math.floor((my - topY) / cellSize);
            const ic = Math.floor((mx - startX) / cellSize);
            if (ir >= 0 && ir < IMG_SIZE && ic >= 0 && ic < IMG_SIZE) {
                tooltip.show(e.clientX, e.clientY,
                    `pixel[${ir},${ic}]`,
                    `${inputImage[ir][ic].toFixed(3)}`
                );
                return;
            }

            // Over output?
            const arrowX1 = startX + gridW + 8;
            const kernelAreaX = arrowX1 + 15;
            const arrowX2 = kernelAreaX + kernelSize * 30 + 15;
            const outputX = arrowX2 + 28;
            const outSize = outputImage.length;
            if (outSize > 0) {
                const or_ = Math.floor((my - topY) / cellSize);
                const oc = Math.floor((mx - outputX) / cellSize);
                if (or_ >= 0 && or_ < outSize && oc >= 0 && oc < outSize) {
                    tooltip.show(e.clientX, e.clientY,
                        `out[${or_},${oc}]`,
                        `${outputImage[or_][oc].toFixed(4)}`
                    );
                    return;
                }
            }

            tooltip.hide();
        });

        canvas.addEventListener('mouseleave', () => tooltip.hide());

        // Kernel editor click
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const cellSizeImg = Math.min(8, Math.floor((H - 200) / IMG_SIZE));
            const gridW = IMG_SIZE * cellSizeImg;
            const totalWidth = gridW + 120 + (outputImage.length * cellSizeImg) + (kernelSize * 30) + 40;
            const startX = Math.max(20, (W - totalWidth) / 2);
            const arrowX1 = startX + gridW + 8;
            const kernelAreaX = arrowX1 + 15;
            const topY = 50;
            const midY = topY + (IMG_SIZE * cellSizeImg) / 2;
            const kernelCellSize = 30;
            const kernelY = midY - (kernelSize * kernelCellSize) / 2;

            const kr = Math.floor((my - kernelY) / kernelCellSize);
            const kc = Math.floor((mx - kernelAreaX) / kernelCellSize);

            if (kr >= 0 && kr < kernelSize && kc >= 0 && kc < kernelSize) {
                // Cycle value
                const vals = [-2, -1, -0.5, 0, 0.5, 1, 2, 4, 8];
                const curVal = currentKernel[kr][kc];
                let best = 0;
                let bestDist = Infinity;
                for (let i = 0; i < vals.length; i++) {
                    const d = Math.abs(vals[i] - curVal);
                    if (d < bestDist) { bestDist = d; best = i; }
                }
                currentKernel[kr][kc] = vals[(best + 1) % vals.length];
                computeOutput();
                state.animStep = 0;
            }
        });

        // ---- Controls ----
        const ctrlSection = ui.section('Filter Settings');
        controls.appendChild(ctrlSection);

        // Kernel preset
        const presetSelect = ui.select('Kernel Preset', {
            options: Object.entries(kernelPresets).map(([k, v]) => ({ value: k, label: v.name })),
            value: 'sobel-x',
            onChange: (v) => {
                state.selectedPreset = v;
                const p = kernelPresets[v];
                currentKernel = JSON.parse(JSON.stringify(p.values));
                kernelSize = p.size;
                computeOutput();
                state.animStep = 0;
            }
        });
        ctrlSection.appendChild(presetSelect);

        // Stride
        const strideSlider = ui.slider('Stride', {
            min: 1, max: 3, value: 1, step: 1,
            onChange: (v) => {
                state.stride = v;
                computeOutput();
                state.animStep = 0;
            }
        });
        ctrlSection.appendChild(strideSlider);

        // Speed
        const speedSlider = ui.slider('Anim Speed', {
            min: 0.5, max: 10, value: 1, step: 0.5,
            onChange: (v) => { state.speed = v; }
        });
        ctrlSection.appendChild(speedSlider);

        // Threshold (for edge pipeline)
        const threshSlider = ui.slider('Edge Threshold', {
            min: 0.05, max: 0.95, value: 0.5, step: 0.05,
            onChange: (v) => {
                state.threshold = v;
                computeOutput();
            }
        });
        ctrlSection.appendChild(threshSlider);

        // Frequency toggle
        const freqToggle = ui.toggle('Frequency Domain', {
            value: false,
            onChange: (v) => { state.showFrequency = v; }
        });
        ctrlSection.appendChild(freqToggle);

        // Pipeline toggle
        const pipelineToggle = ui.toggle('Edge Pipeline', {
            value: false,
            onChange: (v) => {
                state.showPipeline = v;
                state.pipelineStage = v ? 3 : 0;
            }
        });
        ctrlSection.appendChild(pipelineToggle);

        // Pipeline stage selector (visible when pipeline is on)
        const pipelineStageSlider = ui.slider('Pipeline Stage', {
            min: 0, max: 3, value: 3, step: 1,
            onChange: (v) => { state.pipelineStage = v; }
        });
        ctrlSection.appendChild(pipelineStageSlider);

        // Playback
        const playbackCtrl = ui.playback({
            onPlay: () => {
                if (state.animStep >= state.totalSteps) state.animStep = 0;
                state.playing = true;
            },
            onPause: () => { state.playing = false; },
            onStep: () => {
                state.playing = false;
                step();
            },
            onReset: () => {
                state.playing = false;
                state.animStep = 0;
            }
        });
        ctrlSection.appendChild(playbackCtrl);

        // Apply All button
        const applyBtn = ui.button('Apply Instantly', {
            variant: 'primary',
            onClick: () => {
                state.animStep = state.totalSteps;
                state.playing = false;
                if (playbackCtrl) playbackCtrl._setPlaying(false);
            }
        });
        ctrlSection.appendChild(applyBtn);

        // New image
        const newImgBtn = ui.button('New Image', {
            onClick: () => {
                inputImage = generateImage();
                computeOutput();
                state.animStep = 0;
            }
        });
        ctrlSection.appendChild(newImgBtn);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Convolution operations</strong> are the fundamental building block of image processing and computer vision. A kernel (filter) slides across the image, computing weighted sums to extract features.',
            [
                {
                    title: 'How Convolution Works',
                    list: [
                        'A small kernel matrix is placed over each image region',
                        'Element-wise multiplication is performed between kernel and image patch',
                        'All products are summed to produce one output pixel',
                        'The kernel slides across the entire image with a given stride'
                    ]
                },
                {
                    title: 'Filter Types',
                    list: [
                        '<strong>Sobel:</strong> Approximates the image gradient in X or Y direction',
                        '<strong>Laplacian:</strong> Second-order derivative, detects edges in all directions',
                        '<strong>Gaussian:</strong> Weighted average for smoothing/blurring',
                        '<strong>Sharpen:</strong> Enhances edges by boosting the center pixel',
                        '<strong>Emboss:</strong> Creates a 3D relief effect',
                        '<strong>Ridge:</strong> Highlights thin line structures'
                    ]
                },
                {
                    title: 'Edge Detection Pipeline',
                    content: 'A typical pipeline: (1) Smooth with Gaussian to reduce noise, (2) Compute gradient magnitude using Sobel, (3) Apply threshold to get binary edges. This is a simplified version of the <strong>Canny edge detector</strong>.'
                },
                {
                    title: 'Frequency Domain',
                    content: 'Convolution in the spatial domain equals multiplication in the frequency domain. Low-pass filters (blur) attenuate high frequencies. High-pass filters (edge detection) attenuate low frequencies. <strong>Gabor filters</strong> combine both to detect oriented textures at specific frequencies.'
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click kernel cells to manually edit values',
                        'Hover over pixels to see exact values',
                        'Enable the edge pipeline to see the full detection workflow',
                        'Toggle frequency domain to see the kernel\'s spectral response'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            '2D Convolution',
            '(I * K)[i,j] = \\sum_{m} \\sum_{n} I[i+m,\\, j+n] \\cdot K[m,n]',
            'Sliding inner product between image patch and kernel'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Sobel Operator',
            'G_x = \\begin{bmatrix} -1 & 0 & 1 \\\\ -2 & 0 & 2 \\\\ -1 & 0 & 1 \\end{bmatrix} * I, \\quad G = \\sqrt{G_x^2 + G_y^2}',
            'Approximates the image gradient; magnitude gives edge strength'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Gaussian Kernel',
            'G(x,y) = \\frac{1}{2\\pi\\sigma^2} e^{-\\frac{x^2+y^2}{2\\sigma^2}}',
            'Weights pixels by distance from center; sigma controls blur width'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Laplacian',
            '\\nabla^2 I = \\frac{\\partial^2 I}{\\partial x^2} + \\frac{\\partial^2 I}{\\partial y^2}',
            'Second-order derivative detects regions of rapid intensity change'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Convolution Theorem',
            'I * K = \\mathcal{F}^{-1}\\{\\mathcal{F}\\{I\\} \\cdot \\mathcal{F}\\{K\\}\\}',
            'Convolution in spatial domain = multiplication in frequency domain'
        ));

        mathPanel.appendChild(ui.mathBlock(
            'Output Size',
            'O = \\left\\lfloor \\frac{W + 2P - K}{S} \\right\\rfloor + 1',
            'W = input size, K = kernel size, P = padding, S = stride'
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
