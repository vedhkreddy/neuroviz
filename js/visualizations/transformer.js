/* ============================================
   Transformer / Self-Attention Visualization
   ============================================ */
NeuroViz.register({
    id: 'transformer',
    name: 'Transformer / Self-Attention',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { colors, draw, ui, math, tooltip, ease, createCanvas, animate } = NeuroViz;

        // ---- State ----
        let state = {
            tokens: ['The', 'cat', 'sat', 'on', 'the', 'mat'],
            dModel: 64,
            numHeads: 4,
            temperature: 1.0,
            currentHead: 0,
            currentLayer: 0,
            view: 'attention',  // attention | qkv | positional | block
            animTime: 0,
            animPhase: 0,       // 0-1 for fade-in effects
            selectedCell: null, // {row, col} for heatmap click
            selectedGate: null, // for block diagram clicks
            hoveredToken: -1,
            playing: true,
            // Computed data
            embeddings: [],
            Wq: [], Wk: [], Wv: [], Wo: [],
            Q: [], K: [], V: [],
            attentionWeights: [],  // per-head
            attentionOutput: [],
            posEncoding: []
        };

        // ---- Canvas ----
        const cv = createCanvas(container);
        let { canvas, ctx } = cv;
        let W, H;

        function resizeCanvas() {
            const dims = cv.resize();
            W = dims.width;
            H = dims.height;
            ctx = canvas.getContext('2d');
        }
        resizeCanvas();

        // ---- Token colors ----
        const tokenColors = [
            '#00e5ff', '#ff2d78', '#ffc72c', '#00e676', '#b388ff', '#ff9100',
            '#448aff', '#ff5252', '#69f0ae', '#ea80fc'
        ];
        function tokenColor(i) { return tokenColors[i % tokenColors.length]; }

        // ---- Initialize model parameters ----
        function initModel() {
            const N = state.tokens.length;
            const d = state.dModel;
            const dh = d / state.numHeads;

            // Random embeddings
            state.embeddings = [];
            for (let i = 0; i < N; i++) {
                const emb = [];
                // Use token-dependent seed for consistency
                for (let j = 0; j < d; j++) {
                    emb.push(math.gaussianRandom() * 0.5);
                }
                state.embeddings.push(emb);
            }

            // Positional encoding
            state.posEncoding = [];
            for (let pos = 0; pos < N; pos++) {
                const pe = [];
                for (let i = 0; i < d; i++) {
                    const angle = pos / Math.pow(10000, (2 * Math.floor(i / 2)) / d);
                    pe.push(i % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
                }
                state.posEncoding.push(pe);
            }

            // Add positional encoding to embeddings
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < d; j++) {
                    state.embeddings[i][j] += state.posEncoding[i][j];
                }
            }

            // Per-head weight matrices
            state.attentionWeights = [];
            state.Q = [];
            state.K = [];
            state.V = [];

            for (let h = 0; h < state.numHeads; h++) {
                // Generate weight matrices for this head
                const Wq = [], Wk = [], Wv = [];
                for (let i = 0; i < d; i++) {
                    const rq = [], rk = [], rv = [];
                    for (let j = 0; j < dh; j++) {
                        rq.push(math.gaussianRandom() * 0.3);
                        rk.push(math.gaussianRandom() * 0.3);
                        rv.push(math.gaussianRandom() * 0.3);
                    }
                    Wq.push(rq); Wk.push(rk); Wv.push(rv);
                }

                // Q = X * Wq, K = X * Wk, V = X * Wv
                const Qh = math.matMul(state.embeddings, Wq);
                const Kh = math.matMul(state.embeddings, Wk);
                const Vh = math.matMul(state.embeddings, Wv);
                state.Q.push(Qh);
                state.K.push(Kh);
                state.V.push(Vh);

                // Attention = softmax(Q * K^T / sqrt(d_k))
                const KhT = math.transpose(Kh);
                const scores = math.matMul(Qh, KhT);
                const scale = Math.sqrt(dh);

                const weights = [];
                for (let i = 0; i < N; i++) {
                    const row = scores[i].map(s => s / (scale * state.temperature));
                    weights.push(math.softmax(row));
                }
                state.attentionWeights.push(weights);
            }

            state.animPhase = 0;
            state.selectedCell = null;
        }

        initModel();

        // ---- Drawing Functions ----

        function drawTokenBoxes(x, y, w, highlight = -1) {
            const N = state.tokens.length;
            const boxW = Math.min(70, (w - 10) / N);
            const boxH = 32;
            const gap = 4;
            const totalW = N * (boxW + gap) - gap;
            const startX = x + (w - totalW) / 2;

            const boxes = [];
            for (let i = 0; i < N; i++) {
                const bx = startX + i * (boxW + gap);
                const color = tokenColor(i);
                const isHover = i === highlight || i === state.hoveredToken;

                ctx.save();
                if (isHover) {
                    ctx.shadowColor = color;
                    ctx.shadowBlur = 15;
                }
                draw.roundRect(ctx, bx, y, boxW, boxH, 6, 'rgba(12,12,36,0.9)', color);
                if (isHover) {
                    ctx.shadowBlur = 0;
                }
                ctx.restore();

                draw.text(ctx, state.tokens[i], bx + boxW / 2, y + boxH / 2, {
                    color, size: 11, weight: '600', mono: true
                });

                boxes.push({ x: bx, y, w: boxW, h: boxH, idx: i });
            }
            return boxes;
        }

        function drawAttentionView() {
            const N = state.tokens.length;
            const weights = state.attentionWeights[state.currentHead];
            if (!weights) return;

            const margin = 30;
            const topY = 20;

            // Title
            draw.text(ctx, `Self-Attention  |  Head ${state.currentHead + 1} of ${state.numHeads}`, W / 2, topY, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Token boxes at top
            const tokenBoxesTop = drawTokenBoxes(margin, topY + 25, W - margin * 2);

            // Attention heatmap
            const hmX = margin + 60;
            const hmY = topY + 80;
            const cellMax = Math.min(55, (W - margin * 2 - 80) / N, (H * 0.42) / N);
            const cellSize = Math.max(20, cellMax);
            const hmW = cellSize * N;
            const hmH = cellSize * N;

            // Row labels (query tokens)
            for (let i = 0; i < N; i++) {
                const cy = hmY + i * cellSize + cellSize / 2;
                draw.text(ctx, state.tokens[i], hmX - 8, cy, {
                    color: tokenColor(i), size: 10, align: 'right', mono: true, weight: '600'
                });
            }

            // Column labels (key tokens)
            for (let j = 0; j < N; j++) {
                const cx = hmX + j * cellSize + cellSize / 2;
                ctx.save();
                ctx.translate(cx, hmY - 8);
                ctx.rotate(-Math.PI / 4);
                draw.text(ctx, state.tokens[j], 0, 0, {
                    color: tokenColor(j), size: 10, align: 'left', mono: true, weight: '600'
                });
                ctx.restore();
            }

            // Heatmap cells with animation
            const fadeIn = math.clamp(state.animPhase * 2, 0, 1);
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    const cx = hmX + j * cellSize;
                    const cy = hmY + i * cellSize;
                    const val = weights[i][j] * fadeIn;
                    const isSelected = state.selectedCell &&
                        state.selectedCell.row === i && state.selectedCell.col === j;

                    draw.heatmapCell(ctx, cx, cy, cellSize - 1, cellSize - 1, val, {
                        colormap: 'plasma', border: true
                    });

                    // Value text
                    if (cellSize > 30) {
                        draw.text(ctx, val.toFixed(2), cx + cellSize / 2 - 0.5, cy + cellSize / 2, {
                            color: val > 0.5 ? '#000' : 'rgba(255,255,255,0.8)',
                            size: 9, mono: true
                        });
                    }

                    // Selection highlight
                    if (isSelected) {
                        ctx.strokeStyle = '#fff';
                        ctx.lineWidth = 2;
                        ctx.strokeRect(cx - 1, cy - 1, cellSize + 1, cellSize + 1);
                    }
                }
            }

            // Axis labels
            draw.text(ctx, 'Query', hmX - 50, hmY + hmH / 2, {
                color: colors.muted, size: 11, weight: '600'
            });
            ctx.save();
            ctx.translate(hmX + hmW / 2, hmY - 30);
            draw.text(ctx, 'Key', 0, 0, {
                color: colors.muted, size: 11, weight: '600'
            });
            ctx.restore();

            // ---- Arched attention lines below heatmap ----
            const archY = hmY + hmH + 40;
            const tokenBoxesBottom = drawTokenBoxes(margin, archY, W - margin * 2, state.hoveredToken);
            const archBase = archY + 40;

            // Draw arched connections for hovered/selected token
            const showToken = state.hoveredToken >= 0 ? state.hoveredToken : 0;
            for (let j = 0; j < N; j++) {
                if (j === showToken) continue;
                const w_val = weights[showToken][j] * fadeIn;
                if (w_val < 0.01) continue;

                const fromBox = tokenBoxesBottom[showToken];
                const toBox = tokenBoxesBottom[j];
                const fx = fromBox.x + fromBox.w / 2;
                const tx = toBox.x + toBox.w / 2;
                const midX = (fx + tx) / 2;
                const archHeight = Math.abs(tx - fx) * 0.4 + 20;

                ctx.save();
                ctx.strokeStyle = tokenColor(showToken);
                ctx.lineWidth = math.clamp(w_val * 6, 0.5, 5);
                ctx.globalAlpha = math.clamp(w_val * 1.5, 0.1, 0.9);
                ctx.shadowColor = tokenColor(showToken);
                ctx.shadowBlur = w_val * 12;

                ctx.beginPath();
                ctx.moveTo(fx, archBase);
                ctx.quadraticCurveTo(midX, archBase + archHeight, tx, archBase);
                ctx.stroke();
                ctx.restore();

                // Weight label on arch
                if (w_val > 0.1) {
                    const labelY = archBase + archHeight * 0.5;
                    draw.text(ctx, w_val.toFixed(2), midX, labelY + 5, {
                        color: 'rgba(255,255,255,0.6)', size: 8, mono: true
                    });
                }
            }

            // ---- Selected cell detail ----
            if (state.selectedCell) {
                const { row, col } = state.selectedCell;
                const detailX = hmX + hmW + 30;
                const detailY = hmY;
                const detailW = W - detailX - margin;

                if (detailW > 120) {
                    draw.roundRect(ctx, detailX, detailY, detailW, hmH, 8, 'rgba(12,12,36,0.95)', 'rgba(255,255,255,0.1)');

                    const dh = state.dModel / state.numHeads;
                    const Qvec = state.Q[state.currentHead][row];
                    const Kvec = state.K[state.currentHead][col];
                    const dotProd = Qvec.reduce((s, v, i) => s + v * Kvec[i], 0);
                    const scaled = dotProd / Math.sqrt(dh);

                    const px = detailX + 12;
                    let py = detailY + 20;

                    draw.text(ctx, `Attention(${state.tokens[row]} → ${state.tokens[col]})`, detailX + detailW / 2, py, {
                        color: colors.cyan, size: 12, weight: '700'
                    });
                    py += 30;

                    draw.text(ctx, `Q·K^T = ${dotProd.toFixed(3)}`, px, py, {
                        color: colors.yellow, size: 11, align: 'left', mono: true
                    });
                    py += 22;

                    draw.text(ctx, `/ √d_k = / √${dh} = ${Math.sqrt(dh).toFixed(2)}`, px, py, {
                        color: colors.muted, size: 10, align: 'left', mono: true
                    });
                    py += 22;

                    draw.text(ctx, `Scaled score = ${scaled.toFixed(3)}`, px, py, {
                        color: colors.green, size: 11, align: 'left', mono: true
                    });
                    py += 22;

                    draw.text(ctx, `softmax → ${weights[row][col].toFixed(4)}`, px, py, {
                        color: colors.magenta, size: 11, align: 'left', mono: true, weight: '700'
                    });
                    py += 30;

                    // Show all softmax values for this query
                    draw.text(ctx, `Full row (softmax):`, px, py, {
                        color: colors.muted, size: 10, align: 'left'
                    });
                    py += 18;
                    for (let k = 0; k < N; k++) {
                        const barW = detailW - 60;
                        const barH = 14;
                        const val = weights[row][k];
                        draw.roundRect(ctx, px, py, barW * val, barH, 3, tokenColor(k));
                        draw.text(ctx, `${state.tokens[k]}: ${val.toFixed(3)}`, px + barW * val + 5, py + barH / 2, {
                            color: tokenColor(k), size: 9, align: 'left', mono: true
                        });
                        py += 20;
                    }
                }
            }
        }

        function drawQKVView() {
            const N = state.tokens.length;
            const dh = state.dModel / state.numHeads;
            const margin = 30;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, 'QKV Decomposition', W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Layout: Input → [Wq] → Q, [Wk] → K, [Wv] → V
            const matW = Math.min(120, (W - 200) / 5);
            const matH = Math.min(N * 24, H * 0.5);
            const cellH = matH / N;
            const startY = 60;

            // Input embedding matrix
            const inX = margin;
            drawMatrixBlock(inX, startY, matW, matH, state.embeddings, N, Math.min(8, state.dModel),
                'X (Input)', colors.white, phase);

            // Arrow
            const arrowX = inX + matW + 10;
            draw.arrow(ctx, arrowX, startY + matH / 2, arrowX + 30, startY + matH / 2, colors.muted, 2);

            // Q, K, V matrices side by side
            const labels = ['Q', 'K', 'V'];
            const matColors = [colors.cyan, colors.magenta, colors.yellow];
            const matrices = [state.Q[state.currentHead], state.K[state.currentHead], state.V[state.currentHead]];

            const qkvStartX = arrowX + 50;
            const qkvW = Math.min(100, (W - qkvStartX - margin) / 3 - 15);

            for (let m = 0; m < 3; m++) {
                const mx = qkvStartX + m * (qkvW + 15);

                // Weight matrix label
                draw.text(ctx, `W${labels[m].toLowerCase()}`, mx + qkvW / 2, startY - 15, {
                    color: matColors[m], size: 10, mono: true, weight: '600'
                });

                drawMatrixBlock(mx, startY, qkvW, matH, matrices[m], N, Math.min(8, dh),
                    labels[m], matColors[m], phase);

                // Animated multiplication effect
                if (phase < 1) {
                    const scanRow = Math.floor(phase * N);
                    const ry = startY + scanRow * cellH;
                    ctx.save();
                    ctx.strokeStyle = matColors[m];
                    ctx.lineWidth = 2;
                    ctx.shadowColor = matColors[m];
                    ctx.shadowBlur = 10;
                    ctx.strokeRect(mx, ry, qkvW, cellH);
                    ctx.restore();
                }
            }

            // Show attention computation below
            const compY = startY + matH + 40;
            draw.text(ctx, 'Attention Score Matrix  (Q · K^T / √d_k)', W / 2, compY, {
                color: colors.purple, size: 13, weight: '600'
            });

            const weights = state.attentionWeights[state.currentHead];
            const hmSize = Math.min(35, (W - 100) / N, (H - compY - 60) / N);
            const hmX = (W - N * hmSize) / 2;
            const hmY = compY + 25;

            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    const fadeVal = (i + j) / (2 * N);
                    const show = phase > fadeVal ? 1 : 0;
                    if (show) {
                        draw.heatmapCell(ctx, hmX + j * hmSize, hmY + i * hmSize,
                            hmSize - 1, hmSize - 1, weights[i][j], { colormap: 'plasma', border: true });
                    }
                }
                // Row label
                draw.text(ctx, state.tokens[i], hmX - 6, hmY + i * hmSize + hmSize / 2, {
                    color: tokenColor(i), size: 9, align: 'right', mono: true
                });
            }
        }

        function drawMatrixBlock(x, y, w, h, matrix, rows, cols, label, color, phase) {
            draw.roundRect(ctx, x - 2, y - 2, w + 4, h + 4, 4, 'rgba(12,12,36,0.8)', color);

            const cellW = w / cols;
            const cellH = h / rows;

            for (let i = 0; i < rows; i++) {
                for (let j = 0; j < cols; j++) {
                    if (!matrix[i] || matrix[i][j] === undefined) continue;
                    const val = math.clamp((matrix[i][j] + 2) / 4, 0, 1);
                    const show = phase >= (i * cols + j) / (rows * cols);
                    if (show) {
                        const cx = x + j * cellW;
                        const cy = y + i * cellH;
                        draw.heatmapCell(ctx, cx, cy, cellW - 0.5, cellH - 0.5, val, { colormap: 'coolwarm' });
                    }
                }
            }

            draw.text(ctx, label, x + w / 2, y + h + 14, {
                color, size: 11, weight: '700', mono: true
            });
        }

        function drawPositionalView() {
            const N = state.tokens.length;
            const d = state.dModel;
            const margin = 40;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, 'Positional Encoding', W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Show sinusoidal waves
            const waveY = 55;
            const waveH = Math.min(150, H * 0.25);
            const waveW = W - margin * 2;
            const numDims = Math.min(8, d);
            const waveGap = waveH / numDims;

            draw.text(ctx, 'Sinusoidal waves for different dimensions', W / 2, waveY - 10, {
                color: colors.muted, size: 10
            });

            for (let dim = 0; dim < numDims; dim++) {
                const baseY = waveY + dim * waveGap + waveGap / 2;
                const dimColor = tokenColors[dim % tokenColors.length];
                const freq = 1 / Math.pow(10000, (2 * Math.floor(dim / 2)) / d);
                const useSin = dim % 2 === 0;

                // Draw wave
                ctx.beginPath();
                ctx.strokeStyle = dimColor;
                ctx.lineWidth = 1.5;
                ctx.globalAlpha = 0.6;
                for (let px = 0; px <= waveW; px++) {
                    const pos = (px / waveW) * N;
                    const angle = pos * freq * 100;
                    const val = useSin ? Math.sin(angle) : Math.cos(angle);
                    const sy = baseY + val * (waveGap * 0.35);
                    const sx = margin + px;
                    const drawPhase = px / waveW;
                    if (drawPhase > phase) break;
                    if (px === 0) ctx.moveTo(sx, sy);
                    else ctx.lineTo(sx, sy);
                }
                ctx.stroke();
                ctx.globalAlpha = 1;

                // Dimension label
                draw.text(ctx, `d=${dim}`, margin - 5, baseY, {
                    color: dimColor, size: 8, align: 'right', mono: true
                });
            }

            // Token positions
            for (let i = 0; i < N; i++) {
                const tx = margin + (i / (N - 1)) * waveW;
                draw.line(ctx, tx, waveY, tx, waveY + waveH, 'rgba(255,255,255,0.08)', 1, [3, 3]);
                draw.text(ctx, state.tokens[i], tx, waveY + waveH + 12, {
                    color: tokenColor(i), size: 9, mono: true
                });
            }

            // Positional encoding heatmap
            const peY = waveY + waveH + 40;
            draw.text(ctx, 'Positional Encoding Matrix', W / 2, peY - 5, {
                color: colors.yellow, size: 12, weight: '600'
            });

            const showDims = Math.min(32, d);
            const peCellW = Math.min(16, (W - margin * 2 - 60) / showDims);
            const peCellH = Math.min(28, (H - peY - 60) / N);
            const peX = (W - showDims * peCellW) / 2;
            const peStartY = peY + 15;

            for (let i = 0; i < N; i++) {
                draw.text(ctx, state.tokens[i], peX - 6, peStartY + i * peCellH + peCellH / 2, {
                    color: tokenColor(i), size: 9, align: 'right', mono: true
                });
                for (let j = 0; j < showDims; j++) {
                    const val = (state.posEncoding[i][j] + 1) / 2; // normalize to 0-1
                    const revealed = phase > (i * showDims + j) / (N * showDims);
                    if (revealed) {
                        draw.heatmapCell(ctx, peX + j * peCellW, peStartY + i * peCellH,
                            peCellW - 0.5, peCellH - 0.5, val, { colormap: 'coolwarm', border: true });
                    }
                }
            }

            // Dimension indices
            for (let j = 0; j < showDims; j += 4) {
                draw.text(ctx, j.toString(), peX + j * peCellW + peCellW / 2, peStartY + N * peCellH + 10, {
                    color: colors.muted, size: 7, mono: true
                });
            }
        }

        function drawBlockDiagram() {
            const margin = 40;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, 'Transformer Block Architecture', W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Block diagram: vertical flow
            const bw = Math.min(240, W * 0.35);
            const bh = 44;
            const gap = 16;
            const cx = W * 0.35;
            let by = 60;

            const blocks = [
                { label: 'Input Embeddings', color: colors.white, key: 'input' },
                { label: '+ Positional Encoding', color: colors.yellow, key: 'pos' },
                { label: 'Multi-Head Attention', color: colors.cyan, key: 'mha' },
                { label: 'Add & Layer Norm', color: colors.green, key: 'addnorm1' },
                { label: 'Feed-Forward Network', color: colors.magenta, key: 'ffn' },
                { label: 'Add & Layer Norm', color: colors.green, key: 'addnorm2' },
                { label: 'Output', color: colors.purple, key: 'output' }
            ];

            const blockPositions = [];
            for (let i = 0; i < blocks.length; i++) {
                const b = blocks[i];
                const reveal = phase > i / blocks.length;
                const alpha = reveal ? 1 : 0.15;
                const isSelected = state.selectedGate === b.key;

                ctx.globalAlpha = alpha;
                ctx.save();
                if (isSelected) {
                    ctx.shadowColor = b.color;
                    ctx.shadowBlur = 20;
                }
                draw.roundRect(ctx, cx - bw / 2, by, bw, bh, 8,
                    isSelected ? 'rgba(20,20,50,0.95)' : 'rgba(12,12,36,0.9)', b.color);
                ctx.restore();

                draw.text(ctx, b.label, cx, by + bh / 2, {
                    color: b.color, size: 12, weight: '600'
                });
                ctx.globalAlpha = 1;

                blockPositions.push({ x: cx, y: by, w: bw, h: bh, key: b.key, color: b.color });

                // Arrow to next
                if (i < blocks.length - 1) {
                    const arrowAlpha = phase > (i + 0.5) / blocks.length ? 1 : 0.15;
                    ctx.globalAlpha = arrowAlpha;
                    draw.arrow(ctx, cx, by + bh + 2, cx, by + bh + gap - 2, b.color, 1.5, 6);
                    ctx.globalAlpha = 1;
                }

                by += bh + gap;
            }

            // Residual connections (curved arrows)
            const drawResidual = (fromIdx, toIdx, side) => {
                const from = blockPositions[fromIdx];
                const to = blockPositions[toIdx];
                const offset = side === 'left' ? -bw / 2 - 25 : bw / 2 + 25;

                ctx.save();
                ctx.strokeStyle = colors.green;
                ctx.lineWidth = 1.5;
                ctx.globalAlpha = 0.4;
                ctx.setLineDash([4, 4]);
                ctx.beginPath();
                ctx.moveTo(from.x + (side === 'left' ? -bw / 2 : bw / 2), from.y + from.h / 2);
                ctx.quadraticCurveTo(
                    from.x + offset, (from.y + to.y + to.h) / 2,
                    to.x + (side === 'left' ? -bw / 2 : bw / 2), to.y + to.h / 2
                );
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.restore();

                draw.text(ctx, 'residual', from.x + offset + (side === 'left' ? -10 : 10),
                    (from.y + to.y + to.h) / 2, {
                        color: 'rgba(0,230,118,0.5)', size: 8, mono: true
                    });
            };

            drawResidual(1, 3, 'left');   // input to add&norm1
            drawResidual(3, 5, 'right');  // after MHA to add&norm2

            // Animated data pulse
            const pulseIdx = Math.floor((state.animTime * 0.3) % blocks.length);
            const pulseBlock = blockPositions[pulseIdx];
            if (pulseBlock) {
                ctx.save();
                ctx.shadowColor = pulseBlock.color;
                ctx.shadowBlur = 20;
                ctx.strokeStyle = pulseBlock.color;
                ctx.lineWidth = 2;
                ctx.globalAlpha = 0.6 + 0.4 * Math.sin(state.animTime * 3);
                ctx.strokeRect(pulseBlock.x - bw / 2 - 2, pulseBlock.y - 2, bw + 4, bh + 4);
                ctx.restore();
            }

            // Detail panel on right
            const detailX = cx + bw / 2 + 50;
            const detailW = W - detailX - margin;
            const detailY = 60;

            if (detailW > 150 && state.selectedGate) {
                drawBlockDetail(detailX, detailY, detailW, state.selectedGate);
            }

            state._blockPositions = blockPositions;
        }

        function drawBlockDetail(x, y, w, key) {
            draw.roundRect(ctx, x, y, w, H - y - 40, 8, 'rgba(12,12,36,0.95)', 'rgba(255,255,255,0.08)');

            const px = x + 15;
            let py = y + 25;
            const maxW = w - 30;

            const details = {
                input: {
                    title: 'Input Embeddings',
                    lines: [
                        { text: 'Token → Vector lookup', color: colors.white },
                        { text: `d_model = ${state.dModel}`, color: colors.yellow },
                        { text: `Tokens: ${state.tokens.length}`, color: colors.cyan },
                        { text: 'Each token mapped to a', color: colors.muted },
                        { text: 'dense vector representation', color: colors.muted }
                    ]
                },
                pos: {
                    title: 'Positional Encoding',
                    lines: [
                        { text: 'PE(pos,2i) = sin(pos/10000^(2i/d))', color: colors.yellow },
                        { text: 'PE(pos,2i+1) = cos(pos/10000^(2i/d))', color: colors.yellow },
                        { text: 'Adds position information', color: colors.muted },
                        { text: 'to order-agnostic attention', color: colors.muted }
                    ]
                },
                mha: {
                    title: 'Multi-Head Attention',
                    lines: [
                        { text: `Heads: ${state.numHeads}`, color: colors.cyan },
                        { text: `d_k = d_v = ${state.dModel / state.numHeads}`, color: colors.green },
                        { text: 'Attn(Q,K,V) = softmax(QK^T/√d_k)V', color: colors.magenta },
                        { text: 'Concat all heads, project', color: colors.muted }
                    ]
                },
                addnorm1: {
                    title: 'Add & Layer Norm',
                    lines: [
                        { text: 'LayerNorm(x + Sublayer(x))', color: colors.green },
                        { text: 'Residual connection prevents', color: colors.muted },
                        { text: 'degradation in deep networks', color: colors.muted },
                        { text: 'LayerNorm stabilizes training', color: colors.muted }
                    ]
                },
                ffn: {
                    title: 'Feed-Forward Network',
                    lines: [
                        { text: 'FFN(x) = max(0, xW1+b1)W2+b2', color: colors.magenta },
                        { text: `Inner dim: ${state.dModel * 4}`, color: colors.yellow },
                        { text: 'Position-wise, same across', color: colors.muted },
                        { text: 'all token positions', color: colors.muted }
                    ]
                },
                addnorm2: {
                    title: 'Add & Layer Norm',
                    lines: [
                        { text: 'LayerNorm(x + FFN(x))', color: colors.green },
                        { text: 'Second residual connection', color: colors.muted },
                        { text: 'in the transformer block', color: colors.muted }
                    ]
                },
                output: {
                    title: 'Block Output',
                    lines: [
                        { text: 'Contextualized representations', color: colors.purple },
                        { text: 'Each token now encodes', color: colors.muted },
                        { text: 'information about all other', color: colors.muted },
                        { text: 'tokens via self-attention', color: colors.muted }
                    ]
                }
            };

            const d = details[key];
            if (!d) return;

            draw.text(ctx, d.title, px, py, {
                color: colors.cyan, size: 13, weight: '700', align: 'left'
            });
            py += 28;

            d.lines.forEach(line => {
                draw.text(ctx, line.text, px, py, {
                    color: line.color, size: 11, align: 'left', mono: true
                });
                py += 20;
            });
        }

        // ---- Main render ----
        function render(time) {
            state.animTime = time * 0.001;
            if (state.playing) {
                state.animPhase = math.clamp(state.animPhase + 0.008, 0, 1.5);
            }

            draw.clear(ctx);
            draw.grid(ctx, W, H, 50, 'rgba(255,255,255,0.015)');

            switch (state.view) {
                case 'attention': drawAttentionView(); break;
                case 'qkv': drawQKVView(); break;
                case 'positional': drawPositionalView(); break;
                case 'block': drawBlockDiagram(); break;
            }
        }

        // ---- Mouse interaction ----
        function getMousePos(e) {
            const rect = canvas.getBoundingClientRect();
            return { x: e.clientX - rect.left, y: e.clientY - rect.top };
        }

        canvas.addEventListener('mousemove', (e) => {
            const { x, y } = getMousePos(e);
            const N = state.tokens.length;

            // Check token hover (for attention arches)
            if (state.view === 'attention') {
                state.hoveredToken = -1;
                const margin = 30;
                const topY = 20;
                const hmY = topY + 80;
                const cellMax = Math.min(55, (W - margin * 2 - 80) / N, (H * 0.42) / N);
                const cellSize = Math.max(20, cellMax);
                const hmH = cellSize * N;
                const archY = hmY + hmH + 40;
                const boxW = Math.min(70, (W - margin * 2 - 10) / N);
                const totalW = N * (boxW + 4) - 4;
                const startX = margin + ((W - margin * 2) - totalW) / 2;

                for (let i = 0; i < N; i++) {
                    const bx = startX + i * (boxW + 4);
                    if (x >= bx && x <= bx + boxW && y >= archY && y <= archY + 32) {
                        state.hoveredToken = i;
                        break;
                    }
                }
            }
        });

        canvas.addEventListener('click', (e) => {
            const { x, y } = getMousePos(e);
            const N = state.tokens.length;

            if (state.view === 'attention') {
                // Check heatmap click
                const margin = 30;
                const hmX = margin + 60;
                const hmY = 20 + 25 + 55;
                const cellMax = Math.min(55, (W - margin * 2 - 80) / N, (H * 0.42) / N);
                const cellSize = Math.max(20, cellMax);

                const col = Math.floor((x - hmX) / cellSize);
                const row = Math.floor((y - hmY) / cellSize);

                if (row >= 0 && row < N && col >= 0 && col < N) {
                    state.selectedCell = { row, col };
                    const weights = state.attentionWeights[state.currentHead];
                    const dh = state.dModel / state.numHeads;
                    tooltip.show(e.clientX, e.clientY,
                        `${state.tokens[row]} → ${state.tokens[col]}`,
                        `\\text{score} = \\frac{Q_{${row}} \\cdot K_{${col}}^T}{\\sqrt{d_k}} \\xrightarrow{\\text{softmax}} ${weights[row][col].toFixed(3)}`
                    );
                } else {
                    state.selectedCell = null;
                    tooltip.hide();
                }
            }

            if (state.view === 'block' && state._blockPositions) {
                state.selectedGate = null;
                for (const bp of state._blockPositions) {
                    if (x >= bp.x - bp.w / 2 && x <= bp.x + bp.w / 2 &&
                        y >= bp.y && y <= bp.y + bp.h) {
                        state.selectedGate = bp.key;
                        break;
                    }
                }
            }
        });

        canvas.addEventListener('mouseleave', () => {
            state.hoveredToken = -1;
            tooltip.hide();
        });

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewBtns = ui.buttonGroup([
            ui.button('Attention', { onClick: () => { state.view = 'attention'; state.animPhase = 0; }, variant: 'primary' }),
            ui.button('QKV', { onClick: () => { state.view = 'qkv'; state.animPhase = 0; } }),
            ui.button('Position', { onClick: () => { state.view = 'positional'; state.animPhase = 0; } }),
            ui.button('Block', { onClick: () => { state.view = 'block'; state.animPhase = 0; } })
        ]);
        viewSection.appendChild(viewBtns);
        controls.appendChild(viewSection);

        const inputSection = ui.section('Input');
        // Text input for tokens
        const inputWrap = document.createElement('div');
        inputWrap.className = 'ctrl-row';
        inputWrap.style.flexDirection = 'column';
        inputWrap.style.alignItems = 'stretch';
        const inputLabel = document.createElement('span');
        inputLabel.className = 'ctrl-label';
        inputLabel.textContent = 'Tokens';
        const inputField = document.createElement('input');
        inputField.type = 'text';
        inputField.value = state.tokens.join(' ');
        inputField.style.cssText = 'background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);color:#e8e8f0;padding:6px 10px;border-radius:6px;font-family:"JetBrains Mono",monospace;font-size:12px;width:100%;box-sizing:border-box;margin-top:4px;';
        inputField.addEventListener('change', () => {
            const newTokens = inputField.value.trim().split(/\s+/).filter(t => t.length > 0);
            if (newTokens.length >= 2 && newTokens.length <= 10) {
                state.tokens = newTokens;
                initModel();
            }
        });
        inputWrap.append(inputLabel, inputField);
        inputSection.appendChild(inputWrap);
        controls.appendChild(inputSection);

        const paramSection = ui.section('Parameters');
        paramSection.appendChild(ui.select('Heads', {
            options: [
                { label: '1 Head', value: '1' },
                { label: '2 Heads', value: '2' },
                { label: '4 Heads', value: '4' },
                { label: '8 Heads', value: '8' }
            ],
            value: '4',
            onChange: v => { state.numHeads = parseInt(v); state.currentHead = 0; initModel(); }
        }));
        paramSection.appendChild(ui.select('d_model', {
            options: [
                { label: '32', value: '32' },
                { label: '64', value: '64' },
                { label: '128', value: '128' }
            ],
            value: '64',
            onChange: v => { state.dModel = parseInt(v); initModel(); }
        }));
        paramSection.appendChild(ui.slider('Temperature', {
            min: 0.1, max: 5, value: 1.0, step: 0.1,
            onChange: v => { state.temperature = v; initModel(); }
        }));
        paramSection.appendChild(ui.slider('Attention Head', {
            min: 0, max: state.numHeads - 1, value: 0, step: 1,
            onChange: v => { state.currentHead = Math.round(v); }
        }));
        controls.appendChild(paramSection);

        const playSection = ui.section('Playback');
        const playback = ui.playback({
            onPlay: () => { state.playing = true; },
            onPause: () => { state.playing = false; },
            onStep: () => { state.animPhase = math.clamp(state.animPhase + 0.1, 0, 1.5); },
            onReset: () => { state.animPhase = 0; initModel(); }
        });
        playSection.appendChild(playback);
        controls.appendChild(playSection);

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Scaled Dot-Product Attention',
            '\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)\\!V',
            'Q, K, V are query, key, value matrices. Scaling by √d_k prevents dot products from growing too large.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Multi-Head Attention',
            '\\text{MultiHead}(Q,K,V) = \\text{Concat}(\\text{head}_1,...,\\text{head}_h)W^O',
            'Each head independently attends to different parts of the representation.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Per-Head Projection',
            '\\text{head}_i = \\text{Attention}(XW_i^Q, XW_i^K, XW_i^V)',
            'Input X is projected into separate Q, K, V spaces for each head.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Positional Encoding',
            'PE_{(pos,2i)} = \\sin\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right)',
            'Sinusoidal encoding captures relative position through trigonometric properties.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Layer Normalization',
            '\\text{LN}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\cdot \\gamma + \\beta',
            'Normalizes activations across the feature dimension for stable training.'
        ));

        // ---- Info Panel ----
        info.appendChild(ui.info(
            'The <strong>Transformer</strong> architecture revolutionized NLP and AI by replacing recurrence with <em>self-attention</em>, enabling parallel processing of sequences.', [
                {
                    title: 'Why Self-Attention?',
                    list: [
                        'Every token can directly attend to every other token — no sequential bottleneck',
                        'Captures long-range dependencies in O(1) path length vs O(n) for RNNs',
                        'Fully parallelizable — dramatically faster training on GPUs'
                    ]
                },
                {
                    title: 'Multi-Head Attention',
                    content: 'Multiple attention heads allow the model to jointly attend to information from different representation subspaces. One head might capture syntax, another semantics, another coreference.'
                },
                {
                    title: 'Positional Encoding',
                    content: 'Since attention is permutation-equivariant, positional encodings inject sequence order. Sinusoidal encodings allow the model to extrapolate to longer sequences.'
                },
                {
                    title: 'Comparison to RNNs',
                    list: [
                        'RNNs: O(n) sequential steps, prone to vanishing gradients',
                        'Transformers: O(1) sequential steps, O(n²) computation per layer',
                        'Transformers dominate at scale — GPT, BERT, and all modern LLMs'
                    ]
                },
                {
                    title: 'Computational Complexity',
                    content: 'Self-attention is O(n²·d) per layer where n is sequence length and d is model dimension. This quadratic cost in n motivates efficient attention variants (linear attention, sparse attention, FlashAttention).'
                }
            ]
        ));

        // ---- Animation ----
        const stopAnim = animate(render);

        return { stopAnim };
    },

    destroy() {
        if (this._stopAnim) this._stopAnim();
        NeuroViz.tooltip.hide();
    },

    resize() {
        // handled in render loop via createCanvas
    }
});
