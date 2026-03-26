/* ============================================
   NeuroViz — Backpropagation Visualization
   Computational graph, forward/backward pass,
   chain rule breakdown, gradient analysis
   ============================================ */

NeuroViz.register({
    id: 'backpropagation',
    name: 'Backpropagation',
    category: 'core-concepts',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;
        let time = 0;

        // Mode: 'graph' (computational graph), 'vanishing' (gradient demo)
        let viewMode = 'graph';

        // Forward / backward pass
        let passDirection = 'forward'; // 'forward' | 'backward'
        let animating = false;
        let animProgress = 0;
        let animSpeed = 0.008;
        let stepMode = false;
        let currentStep = 0;
        let totalSteps = 0;

        // Input values
        let inputX = 1.5;
        let inputW = 0.8;
        let inputB = -0.2;

        // Activation function for the graph
        let activationType = 'sigmoid';

        // Selected node for chain rule
        let selectedNodeId = null;

        // Vanishing gradient demo
        let networkDepth = 6;
        let vanishingActivation = 'sigmoid';
        let gradientBars = [];

        // Computational graph nodes
        let nodes = [];
        let edges = [];

        // ---- Activation helpers ----
        const activations = {
            sigmoid: x => 1 / (1 + Math.exp(-math.clamp(x, -50, 50))),
            relu: x => Math.max(0, x),
            tanh: x => Math.tanh(x)
        };
        const activationDerivs = {
            sigmoid: x => { const s = activations.sigmoid(x); return s * (1 - s); },
            relu: x => x > 0 ? 1 : 0,
            tanh: x => 1 - Math.tanh(x) ** 2
        };

        // ---- Build computational graph ----
        function buildGraph() {
            const x = inputX, w = inputW, b = inputB;

            // Nodes: input, mul, add, activation, loss
            // Forward: x -> mul(x,w) -> add(mul,b) -> sigma -> loss(sigma, target=1)
            const z1 = x * w;
            const z2 = z1 + b;
            const a = activations[activationType](z2);
            const target = 1.0;
            const loss = -Math.log(Math.max(a, 1e-8));

            // Backward pass: chain rule
            const dL_da = -1 / Math.max(a, 1e-8);
            const da_dz2 = activationDerivs[activationType](z2);
            const dL_dz2 = dL_da * da_dz2;
            const dz2_dz1 = 1;
            const dz2_db = 1;
            const dL_dz1 = dL_dz2 * dz2_dz1;
            const dL_db = dL_dz2 * dz2_db;
            const dz1_dw = x;
            const dz1_dx = w;
            const dL_dw = dL_dz1 * dz1_dw;
            const dL_dx = dL_dz1 * dz1_dx;

            nodes = [
                { id: 'x', label: 'x', type: 'input', value: x, grad: dL_dx, col: 0, row: 0 },
                { id: 'w', label: 'w', type: 'input', value: w, grad: dL_dw, col: 0, row: 2 },
                { id: 'b', label: 'b', type: 'input', value: b, grad: dL_db, col: 0, row: 4 },
                {
                    id: 'mul', label: '×', type: 'op', value: z1, grad: dL_dz1, col: 1, row: 1,
                    localGradDesc: [`∂(x·w)/∂x = w = ${w.toFixed(3)}`, `∂(x·w)/∂w = x = ${x.toFixed(3)}`]
                },
                {
                    id: 'add', label: '+', type: 'op', value: z2, grad: dL_dz2, col: 2, row: 2,
                    localGradDesc: ['∂(z1+b)/∂z1 = 1', '∂(z1+b)/∂b = 1']
                },
                {
                    id: 'act', label: 'σ', type: 'op', value: a, grad: dL_da, col: 3, row: 2,
                    localGradDesc: [`∂σ/∂z = σ(z)(1-σ(z)) = ${da_dz2.toFixed(4)}`]
                },
                {
                    id: 'loss', label: 'L', type: 'output', value: loss, grad: 1.0, col: 4, row: 2,
                    localGradDesc: [`∂L/∂a = -1/a = ${dL_da.toFixed(3)}`]
                }
            ];

            if (activationType === 'relu') {
                nodes[5].label = 'ReLU';
                nodes[5].localGradDesc = [`∂ReLU/∂z = ${da_dz2.toFixed(1)}`];
            } else if (activationType === 'tanh') {
                nodes[5].label = 'tanh';
                nodes[5].localGradDesc = [`∂tanh/∂z = 1-tanh²(z) = ${da_dz2.toFixed(4)}`];
            }

            edges = [
                { from: 'x', to: 'mul', fwdValue: x, grad: dL_dx, localGrad: w },
                { from: 'w', to: 'mul', fwdValue: w, grad: dL_dw, localGrad: x },
                { from: 'mul', to: 'add', fwdValue: z1, grad: dL_dz1, localGrad: 1 },
                { from: 'b', to: 'add', fwdValue: b, grad: dL_db, localGrad: 1 },
                { from: 'add', to: 'act', fwdValue: z2, grad: dL_dz2, localGrad: da_dz2 },
                { from: 'act', to: 'loss', fwdValue: a, grad: dL_da, localGrad: dL_da }
            ];

            // Compute numerical gradients for comparison
            const eps = 1e-5;
            const fLoss = (xx, ww, bb) => {
                const zz1 = xx * ww;
                const zz2 = zz1 + bb;
                const aa = activations[activationType](zz2);
                return -Math.log(Math.max(aa, 1e-8));
            };
            nodes[0].numGrad = (fLoss(x + eps, w, b) - fLoss(x - eps, w, b)) / (2 * eps);
            nodes[1].numGrad = (fLoss(x, w + eps, b) - fLoss(x, w, b - eps + eps) - fLoss(x, w - eps, b)) / (2 * eps);
            // Fix: proper numerical gradient for w
            nodes[1].numGrad = (fLoss(x, w + eps, b) - fLoss(x, w - eps, b)) / (2 * eps);
            nodes[2].numGrad = (fLoss(x, w, b + eps) - fLoss(x, w, b - eps)) / (2 * eps);

            totalSteps = nodes.length;
        }

        // ---- Node screen positions ----
        function getNodePos(node) {
            const marginX = 100;
            const marginY = 80;
            const spacingX = (W - 2 * marginX) / 4;
            const spacingY = 55;
            const centerY = H * 0.45;
            const offsetY = (node.row - 2) * spacingY;
            return {
                x: marginX + node.col * spacingX,
                y: centerY + offsetY
            };
        }

        // ---- Vanishing gradient computation ----
        function computeVanishingGradients() {
            gradientBars = [];
            const actFn = activations[vanishingActivation];
            const actDeriv = activationDerivs[vanishingActivation];

            let grad = 1.0;
            const layers = [];
            // Forward pass through deep network
            let val = 0.5;
            for (let i = 0; i < networkDepth; i++) {
                const w = 1.0; // unit weight for simplicity
                const z = val * w;
                val = actFn(z);
                layers.push({ z, a: val, w });
            }

            // Backward pass
            for (let i = networkDepth - 1; i >= 0; i--) {
                const localGrad = actDeriv(layers[i].z) * layers[i].w;
                grad *= localGrad;
                gradientBars.unshift({ layer: i, gradient: grad, localGrad });
            }
        }

        // ---- Drawing: Computational Graph ----
        function drawComputationalGraph() {
            // Draw edges
            for (let i = 0; i < edges.length; i++) {
                const edge = edges[i];
                const fromNode = nodes.find(n => n.id === edge.from);
                const toNode = nodes.find(n => n.id === edge.to);
                const p1 = getNodePos(fromNode);
                const p2 = getNodePos(toNode);

                const nodeRadius = 28;
                const dx = p2.x - p1.x;
                const dy = p2.y - p1.y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                const nx = dx / dist, ny = dy / dist;

                const x1 = p1.x + nx * nodeRadius;
                const y1 = p1.y + ny * nodeRadius;
                const x2 = p2.x - nx * nodeRadius;
                const y2 = p2.y - ny * nodeRadius;

                // Edge color based on direction
                let edgeColor, edgeAlpha;
                if (passDirection === 'forward') {
                    edgeColor = colors.cyan;
                    edgeAlpha = 0.6;
                } else {
                    edgeColor = colors.magenta;
                    edgeAlpha = 0.6;
                }

                // Draw edge line
                draw.line(ctx, x1, y1, x2, y2, edgeColor + '80', 2);

                // Animated pulse
                if (animating) {
                    const pulseT = passDirection === 'forward'
                        ? math.clamp((animProgress - i * 0.12), 0, 1)
                        : math.clamp((animProgress - (edges.length - 1 - i) * 0.12), 0, 1);

                    if (pulseT > 0 && pulseT < 1) {
                        const eased = ease.easeInOut(pulseT);
                        const px = math.lerp(passDirection === 'forward' ? x1 : x2, passDirection === 'forward' ? x2 : x1, eased);
                        const py = math.lerp(passDirection === 'forward' ? y1 : y2, passDirection === 'forward' ? y2 : y1, eased);
                        const pulseColor = passDirection === 'forward' ? colors.cyan : colors.magenta;
                        draw.glowCircle(ctx, px, py, 5, pulseColor, 1, 15);

                        // Draw value label near pulse
                        const labelVal = passDirection === 'forward' ? edge.fwdValue : edge.grad;
                        draw.text(ctx, labelVal.toFixed(3), px, py - 16, {
                            color: pulseColor, size: 10, mono: true
                        });
                    }
                }

                // Arrow head
                const arrowDir = passDirection === 'forward' ? 1 : -1;
                const ax = passDirection === 'forward' ? x2 : x1;
                const ay = passDirection === 'forward' ? y2 : y1;
                const anx = arrowDir * nx;
                const any_ = arrowDir * ny;
                draw.arrow(ctx, ax - anx * 12, ay - any_ * 12, ax, ay, edgeColor + 'cc', 2);

                // Edge labels (static)
                if (!animating || animProgress > 0.8) {
                    const midX = (x1 + x2) / 2;
                    const midY = (y1 + y2) / 2 - 14;
                    if (passDirection === 'forward') {
                        draw.text(ctx, edge.fwdValue.toFixed(3), midX, midY, {
                            color: colors.cyan + 'aa', size: 9, mono: true
                        });
                    } else {
                        draw.text(ctx, `∂=${edge.grad.toFixed(3)}`, midX, midY, {
                            color: colors.magenta + 'aa', size: 9, mono: true
                        });
                    }
                }
            }

            // Draw nodes
            for (let i = 0; i < nodes.length; i++) {
                const node = nodes[i];
                const pos = getNodePos(node);
                const radius = 28;

                // Node reveal based on animation
                let nodeAlpha = 1;
                if (animating) {
                    if (passDirection === 'forward') {
                        nodeAlpha = math.clamp((animProgress - node.col * 0.18) * 4, 0, 1);
                    } else {
                        nodeAlpha = math.clamp((animProgress - (4 - node.col) * 0.18) * 4, 0, 1);
                    }
                }

                // Node color
                let nodeColor;
                if (node.type === 'input') nodeColor = colors.cyan;
                else if (node.type === 'output') nodeColor = colors.magenta;
                else nodeColor = colors.yellow;

                // Highlight selected
                const isSelected = selectedNodeId === node.id;

                ctx.save();
                ctx.globalAlpha = nodeAlpha;

                // Glow for selected
                if (isSelected) {
                    ctx.shadowColor = nodeColor;
                    ctx.shadowBlur = 25;
                }

                // Circle background
                ctx.beginPath();
                ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
                ctx.fillStyle = isSelected ? nodeColor + '40' : '#0a0a1a';
                ctx.fill();
                ctx.strokeStyle = nodeColor;
                ctx.lineWidth = isSelected ? 3 : 2;
                ctx.stroke();

                ctx.shadowBlur = 0;

                // Node label
                draw.text(ctx, node.label, pos.x, pos.y - 2, {
                    color: nodeColor, size: 14, weight: 'bold'
                });

                // Value below
                const displayVal = passDirection === 'forward' ? node.value : node.grad;
                const valLabel = passDirection === 'forward'
                    ? `= ${node.value.toFixed(3)}`
                    : `∂L = ${node.grad.toFixed(3)}`;
                draw.text(ctx, valLabel, pos.x, pos.y + radius + 16, {
                    color: '#aaa', size: 10, mono: true
                });

                // Node name above
                draw.text(ctx, node.id, pos.x, pos.y - radius - 12, {
                    color: nodeColor + 'bb', size: 10, mono: true
                });

                ctx.restore();
            }

            // Chain rule breakdown for selected node
            if (selectedNodeId) {
                drawChainRuleBreakdown();
            }

            // Numerical vs Analytical panel
            drawGradientComparison();
        }

        // ---- Chain Rule Breakdown Panel ----
        function drawChainRuleBreakdown() {
            const node = nodes.find(n => n.id === selectedNodeId);
            if (!node) return;

            const panelX = 20;
            const panelY = H - 210;
            const panelW = W * 0.45;
            const panelH = 200;

            // Background
            draw.roundRect(ctx, panelX, panelY, panelW, panelH, 10, 'rgba(6,6,20,0.92)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'CHAIN RULE BREAKDOWN', panelX + panelW / 2, panelY + 18, {
                color: colors.magenta, size: 11, weight: '600', mono: true
            });

            draw.text(ctx, `Selected: ${node.id}`, panelX + panelW / 2, panelY + 36, {
                color: '#aaa', size: 10, mono: true
            });

            // Build chain from loss to this node
            const chainColors = [colors.cyan, colors.yellow, colors.green, colors.orange, colors.purple];
            const chainParts = getChainToNode(node.id);

            let yOff = panelY + 58;
            draw.text(ctx, `∂L/∂${node.id} = `, panelX + 20, yOff, {
                color: colors.magenta, size: 12, mono: true, align: 'left'
            });

            let xOff = panelX + 90;
            for (let i = 0; i < chainParts.length; i++) {
                const part = chainParts[i];
                const cc = chainColors[i % chainColors.length];
                const txt = `${part.label}`;
                if (i > 0) {
                    draw.text(ctx, ' · ', xOff, yOff, { color: '#888', size: 12, mono: true, align: 'left' });
                    xOff += 20;
                }
                draw.text(ctx, txt, xOff, yOff, { color: cc, size: 12, mono: true, align: 'left' });
                xOff += ctx.measureText(txt).width + 8;
            }

            // Show numerical values
            yOff += 26;
            xOff = panelX + 90;
            draw.text(ctx, `        = `, panelX + 20, yOff, {
                color: colors.magenta, size: 12, mono: true, align: 'left'
            });
            for (let i = 0; i < chainParts.length; i++) {
                const part = chainParts[i];
                const cc = chainColors[i % chainColors.length];
                const val = `${part.value.toFixed(4)}`;
                if (i > 0) {
                    draw.text(ctx, ' × ', xOff, yOff, { color: '#888', size: 12, mono: true, align: 'left' });
                    xOff += 20;
                }
                draw.text(ctx, val, xOff, yOff, { color: cc, size: 12, mono: true, align: 'left' });
                xOff += ctx.measureText(val).width + 8;
            }

            yOff += 26;
            draw.text(ctx, `        = ${node.grad.toFixed(6)}`, panelX + 20, yOff, {
                color: colors.magenta, size: 13, mono: true, align: 'left', weight: 'bold'
            });

            // Local gradient descriptions
            if (node.localGradDesc) {
                yOff += 30;
                draw.text(ctx, 'Local gradients:', panelX + 20, yOff, {
                    color: colors.yellow + 'cc', size: 10, mono: true, align: 'left'
                });
                for (let i = 0; i < node.localGradDesc.length; i++) {
                    yOff += 18;
                    draw.text(ctx, node.localGradDesc[i], panelX + 30, yOff, {
                        color: '#999', size: 10, mono: true, align: 'left'
                    });
                }
            }
        }

        function getChainToNode(nodeId) {
            // Build chain rule factors from loss -> nodeId
            const paths = {
                'loss': [{ label: '∂L/∂L', value: 1.0 }],
                'act': [
                    { label: '∂L/∂a', value: nodes.find(n => n.id === 'loss').grad !== undefined ? -1 / Math.max(activations[activationType](nodes.find(n => n.id === 'add').value), 1e-8) : 1 }
                ],
                'add': [
                    { label: '∂L/∂a', value: -1 / Math.max(nodes.find(n => n.id === 'act').value, 1e-8) },
                    { label: '∂a/∂z₂', value: activationDerivs[activationType](nodes.find(n => n.id === 'add').value) }
                ],
                'mul': [
                    { label: '∂L/∂a', value: -1 / Math.max(nodes.find(n => n.id === 'act').value, 1e-8) },
                    { label: '∂a/∂z₂', value: activationDerivs[activationType](nodes.find(n => n.id === 'add').value) },
                    { label: '∂z₂/∂z₁', value: 1 }
                ],
                'w': [
                    { label: '∂L/∂a', value: -1 / Math.max(nodes.find(n => n.id === 'act').value, 1e-8) },
                    { label: '∂a/∂z₂', value: activationDerivs[activationType](nodes.find(n => n.id === 'add').value) },
                    { label: '∂z₂/∂z₁', value: 1 },
                    { label: '∂z₁/∂w', value: inputX }
                ],
                'x': [
                    { label: '∂L/∂a', value: -1 / Math.max(nodes.find(n => n.id === 'act').value, 1e-8) },
                    { label: '∂a/∂z₂', value: activationDerivs[activationType](nodes.find(n => n.id === 'add').value) },
                    { label: '∂z₂/∂z₁', value: 1 },
                    { label: '∂z₁/∂x', value: inputW }
                ],
                'b': [
                    { label: '∂L/∂a', value: -1 / Math.max(nodes.find(n => n.id === 'act').value, 1e-8) },
                    { label: '∂a/∂z₂', value: activationDerivs[activationType](nodes.find(n => n.id === 'add').value) },
                    { label: '∂z₂/∂b', value: 1 }
                ]
            };
            return paths[nodeId] || [];
        }

        // ---- Numerical vs Analytical Gradient Panel ----
        function drawGradientComparison() {
            const panelX = W * 0.55;
            const panelY = H - 210;
            const panelW = W * 0.42;
            const panelH = 200;

            draw.roundRect(ctx, panelX, panelY, panelW, panelH, 10, 'rgba(6,6,20,0.92)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'NUMERICAL vs ANALYTICAL GRADIENT', panelX + panelW / 2, panelY + 18, {
                color: colors.green, size: 11, weight: '600', mono: true
            });

            const inputNodes = nodes.filter(n => n.type === 'input');
            let yOff = panelY + 44;

            // Headers
            draw.text(ctx, 'Param', panelX + 30, yOff, { color: '#888', size: 10, mono: true, align: 'left' });
            draw.text(ctx, 'Analytical', panelX + panelW * 0.35, yOff, { color: colors.cyan, size: 10, mono: true });
            draw.text(ctx, 'Numerical', panelX + panelW * 0.62, yOff, { color: colors.yellow, size: 10, mono: true });
            draw.text(ctx, 'Diff', panelX + panelW * 0.87, yOff, { color: '#888', size: 10, mono: true });

            yOff += 8;
            ctx.strokeStyle = 'rgba(255,255,255,0.1)';
            ctx.beginPath();
            ctx.moveTo(panelX + 15, yOff);
            ctx.lineTo(panelX + panelW - 15, yOff);
            ctx.stroke();
            yOff += 16;

            for (const node of inputNodes) {
                const analytical = node.grad;
                const numerical = node.numGrad || 0;
                const diff = Math.abs(analytical - numerical);
                const match = diff < 0.01;

                draw.text(ctx, `∂L/∂${node.id}`, panelX + 30, yOff, {
                    color: '#ccc', size: 11, mono: true, align: 'left'
                });
                draw.text(ctx, analytical.toFixed(6), panelX + panelW * 0.35, yOff, {
                    color: colors.cyan, size: 11, mono: true
                });
                draw.text(ctx, numerical.toFixed(6), panelX + panelW * 0.62, yOff, {
                    color: colors.yellow, size: 11, mono: true
                });
                draw.text(ctx, diff.toFixed(8), panelX + panelW * 0.87, yOff, {
                    color: match ? colors.green : colors.magenta, size: 10, mono: true
                });

                // Match indicator
                if (match) {
                    draw.text(ctx, '✓', panelX + panelW - 18, yOff, {
                        color: colors.green, size: 12
                    });
                }

                yOff += 28;
            }

            // Note about numerical gradient
            yOff += 10;
            draw.text(ctx, 'ε = 10⁻⁵   f\'(x) ≈ [f(x+ε) - f(x-ε)] / 2ε', panelX + panelW / 2, yOff, {
                color: '#666', size: 9, mono: true
            });
        }

        // ---- Drawing: Vanishing/Exploding Gradient Demo ----
        function drawVanishingGradients() {
            computeVanishingGradients();

            const marginX = 60;
            const marginY = 60;
            const graphH = H * 0.35;
            const graphW = W - 2 * marginX;
            const graphY = marginY;

            // Title
            draw.text(ctx, 'GRADIENT MAGNITUDE THROUGH LAYERS', W / 2, 30, {
                color: colors.yellow, size: 13, weight: '600', mono: true
            });

            // Subtitle showing activation
            const actLabel = vanishingActivation.charAt(0).toUpperCase() + vanishingActivation.slice(1);
            draw.text(ctx, `Activation: ${actLabel}   |   Depth: ${networkDepth} layers`, W / 2, 50, {
                color: '#888', size: 10, mono: true
            });

            // Draw bar chart of gradient magnitudes
            if (gradientBars.length === 0) return;

            const maxGrad = Math.max(...gradientBars.map(g => Math.abs(g.gradient)), 1);
            const barWidth = Math.min(graphW / networkDepth - 8, 60);
            const barSpacing = graphW / networkDepth;

            for (let i = 0; i < gradientBars.length; i++) {
                const bar = gradientBars[i];
                const mag = Math.abs(bar.gradient);
                const logMag = mag > 0 ? Math.log10(mag + 1e-20) : -20;
                const normalizedH = math.clamp(math.map(logMag, -10, Math.log10(maxGrad + 1e-20), 0, graphH), 2, graphH);

                const bx = marginX + i * barSpacing + (barSpacing - barWidth) / 2;
                const by = graphY + graphH - normalizedH;

                // Color based on health
                let barColor;
                if (mag < 0.01) barColor = colors.magenta; // vanishing
                else if (mag > 10) barColor = colors.orange; // exploding
                else barColor = colors.green; // healthy

                // Glow bar
                ctx.save();
                ctx.shadowColor = barColor;
                ctx.shadowBlur = 12;
                ctx.fillStyle = barColor + '60';
                ctx.fillRect(bx, by, barWidth, normalizedH);
                ctx.fillStyle = barColor;
                ctx.fillRect(bx + 2, by + 2, barWidth - 4, normalizedH - 4);
                ctx.shadowBlur = 0;
                ctx.restore();

                // Label
                draw.text(ctx, `L${i + 1}`, bx + barWidth / 2, graphY + graphH + 18, {
                    color: '#aaa', size: 10, mono: true
                });

                // Value
                const valStr = mag < 0.0001 ? mag.toExponential(1) : mag.toFixed(4);
                draw.text(ctx, valStr, bx + barWidth / 2, by - 12, {
                    color: barColor, size: 9, mono: true
                });
            }

            // Axis
            ctx.strokeStyle = 'rgba(255,255,255,0.2)';
            ctx.beginPath();
            ctx.moveTo(marginX - 10, graphY + graphH);
            ctx.lineTo(marginX + graphW + 10, graphY + graphH);
            ctx.stroke();

            draw.text(ctx, '|∂L/∂layer| (log scale)', marginX - 30, graphY + graphH / 2, {
                color: '#666', size: 10, mono: true, angle: -Math.PI / 2
            });

            // ---- Comparison: three activations side by side ----
            const compY = graphY + graphH + 60;
            const compH = H - compY - 40;
            const compW = (W - 2 * marginX - 40) / 3;

            const compActs = ['sigmoid', 'relu', 'tanh'];
            const compLabels = ['Sigmoid (vanishing)', 'ReLU (healthy)', 'Tanh (moderate)'];
            const compColors = [colors.magenta, colors.green, colors.yellow];

            for (let a = 0; a < 3; a++) {
                const cx = marginX + a * (compW + 20);
                const cy = compY;

                // Panel background
                draw.roundRect(ctx, cx, cy, compW, compH, 8, 'rgba(6,6,20,0.85)', compColors[a] + '30');

                draw.text(ctx, compLabels[a], cx + compW / 2, cy + 18, {
                    color: compColors[a], size: 10, weight: '600', mono: true
                });

                // Compute gradients for this activation
                let grad = 1.0;
                let val = 0.5;
                const miniGrads = [];
                for (let i = 0; i < networkDepth; i++) {
                    const z = val;
                    val = activations[compActs[a]](z);
                    grad *= activationDerivs[compActs[a]](z);
                    miniGrads.push(Math.abs(grad));
                }

                // Mini bar chart
                const miniBarW = Math.min((compW - 20) / networkDepth - 2, 20);
                const miniBarSpacing = (compW - 20) / networkDepth;
                const miniMaxGrad = Math.max(...miniGrads, 0.001);
                const miniH = compH - 50;

                for (let i = 0; i < miniGrads.length; i++) {
                    const mg = miniGrads[i];
                    const logMg = mg > 0 ? Math.log10(mg + 1e-20) : -20;
                    const bh = math.clamp(math.map(logMg, -10, Math.log10(miniMaxGrad + 1e-20), 0, miniH), 2, miniH);

                    const bx = cx + 10 + i * miniBarSpacing + (miniBarSpacing - miniBarW) / 2;
                    const by = cy + compH - 15 - bh;

                    ctx.fillStyle = compColors[a] + '90';
                    ctx.fillRect(bx, by, miniBarW, bh);
                }

                // Final gradient value
                const finalGrad = miniGrads[miniGrads.length - 1] || 0;
                draw.text(ctx, `Final: ${finalGrad < 0.0001 ? finalGrad.toExponential(2) : finalGrad.toFixed(4)}`, cx + compW / 2, cy + compH - 4, {
                    color: compColors[a], size: 9, mono: true
                });
            }
        }

        // ---- Main render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            if (viewMode === 'graph') {
                // Title
                const dirLabel = passDirection === 'forward' ? 'FORWARD PASS' : 'BACKWARD PASS';
                const dirColor = passDirection === 'forward' ? colors.cyan : colors.magenta;
                draw.text(ctx, `COMPUTATIONAL GRAPH — ${dirLabel}`, W / 2, 24, {
                    color: dirColor, size: 13, weight: '600', mono: true
                });

                drawComputationalGraph();

                // Update animation
                if (animating) {
                    animProgress += animSpeed;
                    if (animProgress > 1.5) {
                        if (!stepMode) {
                            animProgress = 0;
                        } else {
                            animating = false;
                        }
                    }
                }
            } else {
                drawVanishingGradients();
            }
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
        }

        // ---- Canvas interaction ----
        canvas.addEventListener('click', (e) => {
            if (viewMode !== 'graph') return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check if clicked on a node
            for (const node of nodes) {
                const pos = getNodePos(node);
                if (math.dist(mx, my, pos.x, pos.y) < 32) {
                    selectedNodeId = selectedNodeId === node.id ? null : node.id;

                    if (selectedNodeId) {
                        const valLabel = `Value: ${node.value.toFixed(4)}`;
                        const gradLabel = `∂L/∂${node.id} = ${node.grad.toFixed(4)}`;
                        tooltip.show(e.clientX, e.clientY, node.label,
                            `${valLabel}\\\\${gradLabel}`
                        );
                    } else {
                        tooltip.hide();
                    }
                    return;
                }
            }
            selectedNodeId = null;
            tooltip.hide();
        });

        canvas.addEventListener('mousemove', (e) => {
            if (viewMode !== 'graph') return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            let overNode = false;
            for (const node of nodes) {
                const pos = getNodePos(node);
                if (math.dist(mx, my, pos.x, pos.y) < 32) {
                    canvas.style.cursor = 'pointer';
                    overNode = true;

                    if (!selectedNodeId) {
                        tooltip.show(e.clientX, e.clientY, `${node.id}: ${node.label}`,
                            `\\text{val} = ${node.value.toFixed(4)},\\; \\partial L = ${node.grad.toFixed(4)}`
                        );
                    }
                    break;
                }
            }
            if (!overNode) {
                canvas.style.cursor = 'default';
                if (!selectedNodeId) tooltip.hide();
            }
        });

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewSelect = ui.buttonGroup([
            ui.button('Comp Graph', {
                onClick: () => { viewMode = 'graph'; },
                variant: 'primary'
            }),
            ui.button('Vanishing Grad', {
                onClick: () => { viewMode = 'vanishing'; },
                variant: 'default'
            })
        ]);
        viewSection.append(viewSelect);

        const passSection = ui.section('Pass Direction');
        const dirGroup = ui.buttonGroup([
            ui.button('Forward', {
                onClick: () => { passDirection = 'forward'; animProgress = 0; },
                variant: 'primary'
            }),
            ui.button('Backward', {
                onClick: () => { passDirection = 'backward'; animProgress = 0; },
                variant: 'default'
            })
        ]);
        passSection.append(dirGroup);

        const paramSection = ui.section('Parameters');
        const xSlider = ui.slider('Input x', {
            min: -3, max: 3, value: inputX, step: 0.1,
            onChange: v => { inputX = v; buildGraph(); }
        });
        const wSlider = ui.slider('Weight w', {
            min: -3, max: 3, value: inputW, step: 0.1,
            onChange: v => { inputW = v; buildGraph(); }
        });
        const bSlider = ui.slider('Bias b', {
            min: -3, max: 3, value: inputB, step: 0.1,
            onChange: v => { inputB = v; buildGraph(); }
        });
        paramSection.append(xSlider, wSlider, bSlider);

        const actSection = ui.section('Activation');
        const actSelect = ui.select('Function', {
            options: [
                { value: 'sigmoid', label: 'Sigmoid' },
                { value: 'relu', label: 'ReLU' },
                { value: 'tanh', label: 'Tanh' }
            ],
            value: activationType,
            onChange: v => { activationType = v; buildGraph(); }
        });
        actSection.append(actSelect);

        const animSection = ui.section('Animation');
        const playback = ui.playback({
            onPlay: () => { animating = true; stepMode = false; animProgress = 0; },
            onPause: () => { animating = false; },
            onStep: () => { animating = true; stepMode = true; animProgress = 0; },
            onReset: () => { animating = false; animProgress = 0; selectedNodeId = null; }
        });
        const speedSlider = ui.slider('Speed', {
            min: 0.002, max: 0.03, value: animSpeed, step: 0.001,
            onChange: v => { animSpeed = v; }
        });
        animSection.append(playback, speedSlider);

        const vanishSection = ui.section('Vanishing Gradient');
        const depthSlider = ui.slider('Network Depth', {
            min: 2, max: 20, value: networkDepth, step: 1,
            onChange: v => { networkDepth = v; }
        });
        const vanishActSelect = ui.select('Activation', {
            options: [
                { value: 'sigmoid', label: 'Sigmoid' },
                { value: 'relu', label: 'ReLU' },
                { value: 'tanh', label: 'Tanh' }
            ],
            value: vanishingActivation,
            onChange: v => { vanishingActivation = v; }
        });
        vanishSection.append(depthSlider, vanishActSelect);

        controls.append(viewSection, passSection, paramSection, actSection, animSection, vanishSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Backpropagation</strong> is the fundamental algorithm for training neural networks. It efficiently computes gradients by applying the chain rule backward through a computational graph.',
            [
                {
                    title: 'Computational Graph',
                    content: 'Every neural network computation can be represented as a directed acyclic graph (DAG). Each node is an operation (multiply, add, activate), and edges carry values forward and gradients backward.'
                },
                {
                    title: 'Forward vs Reverse Mode',
                    list: [
                        'Forward mode: compute derivatives w.r.t. one input at a time',
                        'Reverse mode (backprop): compute derivatives of one output w.r.t. all inputs',
                        'Backprop is efficient because loss is a single scalar — one backward pass gives ALL gradients'
                    ]
                },
                {
                    title: 'Chain Rule',
                    content: 'The chain rule decomposes ∂L/∂w into a product of local gradients along the path from L to w. Each node only needs to know its own local derivative.'
                },
                {
                    title: 'Automatic Differentiation',
                    content: 'Modern frameworks (PyTorch, JAX) implement backprop as automatic differentiation — recording operations on the forward pass and replaying gradients backward. This is why we define computational graphs.'
                },
                {
                    title: 'Vanishing/Exploding Gradients',
                    list: [
                        'Sigmoid saturates: derivative → 0 for large |z|, gradients shrink exponentially with depth',
                        'ReLU fixes vanishing gradients (derivative is 0 or 1) but can have "dead neurons"',
                        'Unbounded activations can cause gradients to explode',
                        'Solutions: careful initialization, batch normalization, residual connections, gradient clipping'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click any node to see its chain rule breakdown',
                        'Toggle forward/backward pass to see data vs gradient flow',
                        'Adjust input values and watch gradients change',
                        'Switch to Vanishing Gradient view to see depth effects'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Chain Rule',
            '\\frac{\\partial L}{\\partial w} = \\frac{\\partial L}{\\partial y} \\cdot \\frac{\\partial y}{\\partial z} \\cdot \\frac{\\partial z}{\\partial w}',
            'The gradient of the loss with respect to any parameter is the product of local gradients along the path.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Multiply Gate',
            '\\frac{\\partial(x \\cdot w)}{\\partial x} = w, \\quad \\frac{\\partial(x \\cdot w)}{\\partial w} = x',
            'The multiply gate swaps: the gradient with respect to each input is the other input.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Add Gate',
            '\\frac{\\partial(a + b)}{\\partial a} = 1, \\quad \\frac{\\partial(a + b)}{\\partial b} = 1',
            'The add gate distributes: both inputs receive the same upstream gradient.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Sigmoid Gradient',
            '\\sigma\'(z) = \\sigma(z)(1 - \\sigma(z))',
            'Maximum 0.25 at z=0, rapidly approaches 0 for large |z| — causing vanishing gradients.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'ReLU Gradient',
            '\\text{ReLU}\'(z) = \\begin{cases} 1 & z > 0 \\\\ 0 & z \\leq 0 \\end{cases}',
            'Gradient is either 0 or 1 — no vanishing gradient for positive inputs, but dead neurons for negative.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Numerical Gradient',
            '\\frac{\\partial f}{\\partial x} \\approx \\frac{f(x + \\varepsilon) - f(x - \\varepsilon)}{2\\varepsilon}',
            'Central differences give O(ε²) accuracy. Used to verify analytical gradients (gradient checking).'
        ));

        // ---- Init ----
        buildGraph();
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
