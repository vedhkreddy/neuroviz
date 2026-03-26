/* ============================================
   NeuroViz — Graph Neural Network Visualization
   Interactive message passing, neighborhood
   aggregation, and node classification on graphs
   ============================================ */

NeuroViz.register({
    id: 'gnn',
    name: 'Graph Neural Network',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, animate } = NeuroViz;

        // ---- Canvas ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;

        // ---- Constants ----
        const FEATURE_DIM = 4;
        const NUM_CLASSES = 4;
        const CLASS_COLORS = [colors.cyan, colors.magenta, colors.yellow, colors.green];
        const SPRING_K = 0.003;
        const REPULSION = 8000;
        const DAMPING = 0.92;
        const NODE_RADIUS = 22;

        // ---- State ----
        let nodes = [];
        let edges = [];
        let selectedNode = null;
        let hoveredNode = null;
        let dragNode = null;
        let dragOffsetX = 0, dragOffsetY = 0;
        let edgeSourceNode = null; // for right-click edge creation
        let numRounds = 2;
        let aggregationFn = 'mean';
        let showReceptiveField = true;
        let kHop = 1;
        let animating = false;
        let playing = false;
        let currentRound = 0;
        let messagePassPhase = 'idle'; // 'idle','sending','aggregating','updating','classified','done'
        let phaseProgress = 0;
        let phaseSpeed = 0.008;
        let messagePulses = []; // { fromIdx, toIdx, progress, color }
        let classificationDone = false;
        let time = 0;

        // ---- Node / Edge creation ----
        function makeFeatures() {
            const f = [];
            for (let i = 0; i < FEATURE_DIM; i++) f.push(Math.random());
            return f;
        }

        function createNode(x, y) {
            return {
                x, y, vx: 0, vy: 0,
                features: makeFeatures(),
                origFeatures: null,
                prevFeatures: null,
                classIdx: -1,
                glowIntensity: 0,
                updateAnim: 0
            };
        }

        function addEdge(a, b) {
            if (a === b) return;
            for (const e of edges) {
                if ((e.a === a && e.b === b) || (e.a === b && e.b === a)) return;
            }
            edges.push({ a, b });
        }

        function getNeighbors(nodeIdx) {
            const nbrs = [];
            for (const e of edges) {
                if (e.a === nodeIdx) nbrs.push(e.b);
                else if (e.b === nodeIdx) nbrs.push(e.a);
            }
            return nbrs;
        }

        function getKHopNeighborhood(nodeIdx, k) {
            const layers = [new Set([nodeIdx])];
            const visited = new Set([nodeIdx]);
            for (let hop = 0; hop < k; hop++) {
                const frontier = new Set();
                for (const n of layers[hop]) {
                    for (const nb of getNeighbors(n)) {
                        if (!visited.has(nb)) {
                            frontier.add(nb);
                            visited.add(nb);
                        }
                    }
                }
                layers.push(frontier);
            }
            return layers; // layers[0] = center, layers[1] = 1-hop, etc.
        }

        // ---- Generate initial graph ----
        function generateGraph() {
            nodes = [];
            edges = [];
            selectedNode = null;
            edgeSourceNode = null;
            classificationDone = false;
            currentRound = 0;
            messagePassPhase = 'idle';
            messagePulses = [];

            const numNodes = 12;
            const cx = W / 2, cy = H / 2;
            const radius = Math.min(W, H) * 0.3;

            // Place nodes in a rough circle with some randomness
            for (let i = 0; i < numNodes; i++) {
                const angle = (i / numNodes) * Math.PI * 2 + (Math.random() - 0.5) * 0.4;
                const r = radius * (0.5 + Math.random() * 0.5);
                const x = cx + Math.cos(angle) * r;
                const y = cy + Math.sin(angle) * r;
                const node = createNode(x, y);
                node.origFeatures = [...node.features];
                nodes.push(node);
            }

            // Create edges: ensure connected graph, then add some random edges
            // First: a spanning path
            for (let i = 0; i < numNodes - 1; i++) {
                addEdge(i, i + 1);
            }
            // Close a cycle
            addEdge(numNodes - 1, 0);

            // Add random extra edges for interesting structure
            for (let i = 0; i < numNodes; i++) {
                const numExtra = Math.floor(Math.random() * 2) + 1;
                for (let j = 0; j < numExtra; j++) {
                    const target = Math.floor(Math.random() * numNodes);
                    if (Math.abs(target - i) > 1) addEdge(i, target);
                }
            }
        }

        // ---- Force-directed layout ----
        function applyForces() {
            for (let i = 0; i < nodes.length; i++) {
                const n = nodes[i];
                if (n === dragNode) continue;

                let fx = 0, fy = 0;

                // Repulsion between all node pairs
                for (let j = 0; j < nodes.length; j++) {
                    if (i === j) continue;
                    const o = nodes[j];
                    let dx = n.x - o.x;
                    let dy = n.y - o.y;
                    let dist = Math.sqrt(dx * dx + dy * dy) || 1;
                    const force = REPULSION / (dist * dist);
                    fx += (dx / dist) * force;
                    fy += (dy / dist) * force;
                }

                // Spring attraction along edges
                for (const e of edges) {
                    let otherIdx = -1;
                    if (e.a === i) otherIdx = e.b;
                    else if (e.b === i) otherIdx = e.a;
                    if (otherIdx < 0) continue;

                    const o = nodes[otherIdx];
                    let dx = o.x - n.x;
                    let dy = o.y - n.y;
                    let dist = Math.sqrt(dx * dx + dy * dy) || 1;
                    const idealDist = 120;
                    const displacement = dist - idealDist;
                    fx += (dx / dist) * displacement * SPRING_K;
                    fy += (dy / dist) * displacement * SPRING_K;
                }

                // Gravity toward center
                fx += (W / 2 - n.x) * 0.0002;
                fy += (H / 2 - n.y) * 0.0002;

                // Keep nodes in bounds
                const margin = 40;
                if (n.x < margin) fx += 2;
                if (n.x > W - margin) fx -= 2;
                if (n.y < margin) fy += 2;
                if (n.y > H - margin) fy -= 2;

                n.vx = (n.vx + fx) * DAMPING;
                n.vy = (n.vy + fy) * DAMPING;
                n.x += n.vx;
                n.y += n.vy;
            }
        }

        // ---- Aggregation functions ----
        function aggregate(neighborFeatures, fn) {
            if (neighborFeatures.length === 0) return new Array(FEATURE_DIM).fill(0);
            const result = new Array(FEATURE_DIM).fill(0);
            for (let d = 0; d < FEATURE_DIM; d++) {
                const vals = neighborFeatures.map(f => f[d]);
                if (fn === 'sum') {
                    result[d] = vals.reduce((a, b) => a + b, 0);
                } else if (fn === 'mean') {
                    result[d] = vals.reduce((a, b) => a + b, 0) / vals.length;
                } else if (fn === 'max') {
                    result[d] = Math.max(...vals);
                }
            }
            return result;
        }

        // Simple learned transform (simulated)
        function transform(features) {
            const out = [];
            for (let d = 0; d < FEATURE_DIM; d++) {
                out.push(math.sigmoid(features[d] * 1.5 - 0.3 + (features[(d + 1) % FEATURE_DIM] * 0.5)));
            }
            return out;
        }

        function classifyNode(features) {
            // Simple: argmax of features determines class
            let maxVal = -Infinity, maxIdx = 0;
            for (let d = 0; d < FEATURE_DIM; d++) {
                if (features[d] > maxVal) {
                    maxVal = features[d];
                    maxIdx = d;
                }
            }
            return maxIdx % NUM_CLASSES;
        }

        // ---- Message passing animation ----
        function startMessagePassing() {
            if (animating) return;
            animating = true;
            currentRound = 0;
            classificationDone = false;

            // Save original features
            for (const n of nodes) {
                n.origFeatures = [...n.features];
                n.classIdx = -1;
                n.glowIntensity = 0;
                n.updateAnim = 0;
            }

            startNextRound();
        }

        function startNextRound() {
            if (currentRound >= numRounds) {
                // Classification phase
                messagePassPhase = 'classified';
                phaseProgress = 0;
                for (const n of nodes) {
                    n.classIdx = classifyNode(n.features);
                }
                return;
            }

            messagePassPhase = 'sending';
            phaseProgress = 0;
            messagePulses = [];

            // Create pulses for all edges
            for (const e of edges) {
                // Both directions
                const cA = featureColor(nodes[e.a].features);
                const cB = featureColor(nodes[e.b].features);
                messagePulses.push({ fromIdx: e.a, toIdx: e.b, progress: 0, color: cA, delay: Math.random() * 0.15 });
                messagePulses.push({ fromIdx: e.b, toIdx: e.a, progress: 0, color: cB, delay: Math.random() * 0.15 });
            }
        }

        function stepMessagePassing() {
            if (messagePassPhase === 'idle' || messagePassPhase === 'done') {
                startMessagePassing();
                return;
            }

            // Force advance to next phase
            phaseProgress = 1.0;
        }

        function updateMessagePassingAnimation() {
            if (messagePassPhase === 'idle' || messagePassPhase === 'done') return;

            phaseProgress += phaseSpeed;

            if (messagePassPhase === 'sending') {
                // Animate pulses along edges
                for (const p of messagePulses) {
                    p.progress = math.clamp(phaseProgress - p.delay, 0, 1);
                }

                if (phaseProgress >= 1.2) {
                    // Move to aggregation
                    messagePassPhase = 'aggregating';
                    phaseProgress = 0;
                    for (const n of nodes) n.glowIntensity = 0;
                }
            } else if (messagePassPhase === 'aggregating') {
                // Glow nodes as they aggregate
                for (const n of nodes) {
                    n.glowIntensity = math.clamp(phaseProgress * 2, 0, 1);
                }

                if (phaseProgress >= 0.8) {
                    messagePassPhase = 'updating';
                    phaseProgress = 0;

                    // Actually compute the GNN update
                    const newFeatures = [];
                    for (let i = 0; i < nodes.length; i++) {
                        const nbrs = getNeighbors(i);
                        const nbrFeats = nbrs.map(j => nodes[j].features);
                        // Include self in aggregation (GCN-style)
                        nbrFeats.push(nodes[i].features);
                        const agg = aggregate(nbrFeats, aggregationFn);
                        newFeatures.push(transform(agg));
                    }

                    // Store previous and set new
                    for (let i = 0; i < nodes.length; i++) {
                        nodes[i].prevFeatures = [...nodes[i].features];
                        nodes[i].features = newFeatures[i];
                        nodes[i].updateAnim = 0;
                    }
                }
            } else if (messagePassPhase === 'updating') {
                // Animate feature transition
                for (const n of nodes) {
                    n.updateAnim = math.clamp(phaseProgress * 1.5, 0, 1);
                    n.glowIntensity = math.clamp(1 - phaseProgress * 1.5, 0, 1);
                }

                if (phaseProgress >= 1.0) {
                    currentRound++;
                    messagePulses = [];
                    startNextRound();
                }
            } else if (messagePassPhase === 'classified') {
                // Classification glow
                for (const n of nodes) {
                    n.glowIntensity = math.clamp(phaseProgress * 1.5, 0, 1);
                }

                if (phaseProgress >= 1.0) {
                    messagePassPhase = 'done';
                    classificationDone = true;
                    animating = false;
                }
            }
        }

        // ---- Drawing helpers ----
        function featureColor(features) {
            const r = Math.round(features[0] * 180 + 50);
            const g = Math.round(features[1] * 180 + 50);
            const b = Math.round(features[2] * 180 + 50);
            return `rgb(${r},${g},${b})`;
        }

        function lerpFeatureColor(prev, curr, t) {
            const r = Math.round(math.lerp(prev[0], curr[0], t) * 180 + 50);
            const g = Math.round(math.lerp(prev[1], curr[1], t) * 180 + 50);
            const b = Math.round(math.lerp(prev[2], curr[2], t) * 180 + 50);
            return `rgb(${r},${g},${b})`;
        }

        function drawFeatureBars(x, y, features, width, height) {
            const barW = width / FEATURE_DIM;
            for (let d = 0; d < FEATURE_DIM; d++) {
                const barH = features[d] * height;
                const hue = (d / FEATURE_DIM) * 300;
                ctx.fillStyle = `hsla(${hue}, 80%, 60%, 0.8)`;
                ctx.fillRect(x + d * barW, y + height - barH, barW - 1, barH);
            }
            // Border
            ctx.strokeStyle = 'rgba(255,255,255,0.15)';
            ctx.lineWidth = 0.5;
            ctx.strokeRect(x, y, width, height);
        }

        function drawEdges() {
            for (const e of edges) {
                const a = nodes[e.a], b = nodes[e.b];
                const isHovered = (hoveredNode !== null || selectedNode !== null) && false; // dim check below
                let alpha = 0.4;

                // Highlight edges connected to selected node
                if (selectedNode !== null) {
                    const sel = nodes.indexOf(selectedNode);
                    if (e.a === sel || e.b === sel) {
                        alpha = 0.9;
                    } else {
                        alpha = 0.12;
                    }
                }

                // If in k-hop view, dim non-neighborhood edges
                if (selectedNode !== null && showReceptiveField) {
                    const selIdx = nodes.indexOf(selectedNode);
                    const layers = getKHopNeighborhood(selIdx, kHop);
                    const allInNeighborhood = new Set();
                    for (const layer of layers) for (const n of layer) allInNeighborhood.add(n);
                    if (allInNeighborhood.has(e.a) && allInNeighborhood.has(e.b)) {
                        alpha = 0.8;
                    } else {
                        alpha = 0.06;
                    }
                }

                ctx.save();
                ctx.globalAlpha = alpha;
                draw.glowLine(ctx, a.x, a.y, b.x, b.y, 'rgba(255,255,255,0.5)', 1.5, 8);
                ctx.restore();
            }
        }

        function drawMessagePulses() {
            for (const p of messagePulses) {
                if (p.progress <= 0 || p.progress >= 1) continue;
                const from = nodes[p.fromIdx];
                const to = nodes[p.toIdx];
                const t = ease.easeInOutCubic ? ease.easeInOutCubic(p.progress) : p.progress;
                const px = math.lerp(from.x, to.x, t);
                const py = math.lerp(from.y, to.y, t);

                // Glowing pulse
                draw.glowCircle(ctx, px, py, 6, p.color, 20);
                draw.circle(ctx, px, py, 3, p.color);
            }
        }

        function drawNodes() {
            for (let i = 0; i < nodes.length; i++) {
                const n = nodes[i];
                const isSelected = selectedNode === n;
                const isHovered = hoveredNode === n;
                const isEdgeSource = edgeSourceNode === i;

                // Receptive field rings
                if (isSelected && showReceptiveField) {
                    const layers = getKHopNeighborhood(i, kHop);
                    for (let hop = layers.length - 1; hop >= 1; hop--) {
                        const hopAlpha = 0.06 + (1 - hop / (kHop + 1)) * 0.12;
                        for (const nIdx of layers[hop]) {
                            const hn = nodes[nIdx];
                            const ringRadius = NODE_RADIUS + 8 + hop * 4;
                            ctx.save();
                            ctx.globalAlpha = hopAlpha;
                            const hopColor = hop === 1 ? colors.cyan : hop === 2 ? colors.yellow : colors.purple;
                            draw.glowCircle(ctx, hn.x, hn.y, ringRadius, hopColor, 25);
                            ctx.restore();
                        }
                    }
                }

                // Glow for aggregation / classification
                if (n.glowIntensity > 0) {
                    ctx.save();
                    ctx.globalAlpha = n.glowIntensity * 0.6;
                    const glowColor = classificationDone || messagePassPhase === 'classified'
                        ? (n.classIdx >= 0 ? CLASS_COLORS[n.classIdx] : colors.cyan)
                        : colors.yellow;
                    draw.glowCircle(ctx, n.x, n.y, NODE_RADIUS + 15, glowColor, 35);
                    ctx.restore();
                }

                // Node body
                let fillColor;
                if (classificationDone && n.classIdx >= 0) {
                    fillColor = CLASS_COLORS[n.classIdx];
                } else if (n.prevFeatures && n.updateAnim < 1 && messagePassPhase === 'updating') {
                    fillColor = lerpFeatureColor(n.prevFeatures, n.features, n.updateAnim);
                } else {
                    fillColor = featureColor(n.features);
                }

                // Outer ring
                const ringColor = isSelected ? colors.cyan : isEdgeSource ? colors.magenta : isHovered ? colors.yellow : 'rgba(255,255,255,0.3)';
                ctx.beginPath();
                ctx.arc(n.x, n.y, NODE_RADIUS + 2, 0, Math.PI * 2);
                ctx.strokeStyle = ringColor;
                ctx.lineWidth = isSelected || isEdgeSource ? 3 : 1.5;
                ctx.stroke();

                // Filled node
                const grad = ctx.createRadialGradient(n.x - 4, n.y - 4, 2, n.x, n.y, NODE_RADIUS);
                grad.addColorStop(0, fillColor);
                grad.addColorStop(1, 'rgba(4,4,16,0.7)');
                ctx.beginPath();
                ctx.arc(n.x, n.y, NODE_RADIUS, 0, Math.PI * 2);
                ctx.fillStyle = grad;
                ctx.fill();

                // Node index label
                draw.text(ctx, `${i}`, n.x, n.y - 1, { color: '#fff', size: 11, weight: '700', align: 'center' });

                // Feature bars below node
                drawFeatureBars(n.x - 16, n.y + NODE_RADIUS + 4, n.features, 32, 12);

                // Class label if classified
                if (classificationDone && n.classIdx >= 0) {
                    draw.text(ctx, `C${n.classIdx}`, n.x, n.y - NODE_RADIUS - 10, {
                        color: CLASS_COLORS[n.classIdx], size: 9, weight: '700', mono: true
                    });
                }
            }
        }

        function drawSelectedNodeInfo() {
            if (selectedNode === null) return;
            const idx = nodes.indexOf(selectedNode);
            const n = selectedNode;
            const nbrs = getNeighbors(idx);

            // Info box
            const bx = 12, by = 12, bw = 220, bh = 130 + (showReceptiveField ? 25 : 0);
            draw.roundRect(ctx, bx, by, bw, bh, 10, 'rgba(6,6,20,0.92)', 'rgba(0,229,255,0.2)');

            draw.text(ctx, `Node ${idx}`, bx + bw / 2, by + 18, { color: colors.cyan, size: 12, weight: '700', mono: true });
            draw.text(ctx, `Neighbors: [${nbrs.join(', ')}]`, bx + bw / 2, by + 36, { color: '#aaa', size: 10, mono: true });
            draw.text(ctx, `Degree: ${nbrs.length}`, bx + bw / 2, by + 52, { color: '#aaa', size: 10, mono: true });

            // Feature values
            draw.text(ctx, `Features:`, bx + bw / 2, by + 72, { color: colors.yellow, size: 10, mono: true });
            const fStr = n.features.map(f => f.toFixed(2)).join(', ');
            draw.text(ctx, `[${fStr}]`, bx + bw / 2, by + 88, { color: '#ccc', size: 9, mono: true });

            // Aggregation info
            draw.text(ctx, `AGG(${aggregationFn.toUpperCase()})`, bx + bw / 2, by + 108, { color: colors.orange, size: 10, weight: '600', mono: true });

            if (showReceptiveField) {
                draw.text(ctx, `Receptive field: ${kHop}-hop`, bx + bw / 2, by + 126, { color: colors.purple, size: 10, mono: true });
            }
        }

        function drawRoundIndicator() {
            const bx = W - 200, by = 12, bw = 188, bh = 60;
            draw.roundRect(ctx, bx, by, bw, bh, 10, 'rgba(6,6,20,0.88)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'MESSAGE PASSING', bx + bw / 2, by + 16, { color: colors.muted || '#666', size: 9, weight: '600', mono: true });

            // Round indicators
            for (let r = 0; r < numRounds; r++) {
                const cx = bx + 30 + r * 36;
                const cy = by + 40;
                const active = r < currentRound;
                const current = r === currentRound && messagePassPhase !== 'idle' && messagePassPhase !== 'done' && messagePassPhase !== 'classified';
                const circColor = active ? colors.green : current ? colors.yellow : 'rgba(255,255,255,0.2)';
                draw.circle(ctx, cx, cy, 10, circColor);
                draw.text(ctx, `${r + 1}`, cx, cy - 1, { color: active || current ? '#fff' : '#555', size: 10, weight: '700' });
            }

            // Phase label
            let phaseLabel = messagePassPhase.toUpperCase();
            if (messagePassPhase === 'idle') phaseLabel = 'READY';
            const phaseColor = messagePassPhase === 'done' ? colors.green : messagePassPhase === 'idle' ? '#555' : colors.yellow;
            draw.text(ctx, phaseLabel, bx + bw - 25, by + 40, { color: phaseColor, size: 9, weight: '600', mono: true });
        }

        function drawAggregationLegend() {
            const bx = W - 200, by = 78, bw = 188, bh = 32;
            draw.roundRect(ctx, bx, by, bw, bh, 8, 'rgba(6,6,20,0.8)', 'rgba(255,255,255,0.06)');
            draw.text(ctx, `Aggregation: ${aggregationFn.toUpperCase()}`, bx + bw / 2, by + 17, {
                color: colors.orange, size: 10, weight: '600', mono: true
            });
        }

        function drawClassLegend() {
            if (!classificationDone) return;
            const bx = W - 200, by = 116, bw = 188, bh = 28 + NUM_CLASSES * 18;
            draw.roundRect(ctx, bx, by, bw, bh, 8, 'rgba(6,6,20,0.85)', 'rgba(255,255,255,0.06)');
            draw.text(ctx, 'NODE CLASSES', bx + bw / 2, by + 15, { color: '#aaa', size: 9, weight: '600', mono: true });
            for (let c = 0; c < NUM_CLASSES; c++) {
                const cy = by + 32 + c * 18;
                draw.circle(ctx, bx + 20, cy, 5, CLASS_COLORS[c]);
                const count = nodes.filter(n => n.classIdx === c).length;
                draw.text(ctx, `Class ${c}: ${count} nodes`, bx + 50, cy, { color: '#bbb', size: 10, mono: true, align: 'left' });
            }
        }

        function drawInstructions() {
            if (messagePassPhase !== 'idle') return;
            const bx = 12, by = H - 70, bw = 320, bh = 58;
            draw.roundRect(ctx, bx, by, bw, bh, 8, 'rgba(6,6,20,0.85)', 'rgba(255,255,255,0.06)');
            draw.text(ctx, 'Click: select node  |  Drag: move node', bx + bw / 2, by + 18, { color: '#777', size: 10, mono: true });
            draw.text(ctx, 'Dbl-click: add node  |  Right-click: link nodes', bx + bw / 2, by + 36, { color: '#777', size: 10, mono: true });
        }

        // ---- Main render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            applyForces();

            if (playing || animating) {
                updateMessagePassingAnimation();
            }

            drawEdges();
            drawMessagePulses();
            drawNodes();
            drawSelectedNodeInfo();
            drawRoundIndicator();
            drawAggregationLegend();
            drawClassLegend();
            drawInstructions();

            // Edge source indicator
            if (edgeSourceNode !== null) {
                const n = nodes[edgeSourceNode];
                draw.text(ctx, `Linking from node ${edgeSourceNode}...`, W / 2, H - 20, {
                    color: colors.magenta, size: 12, weight: '600', mono: true
                });
                // Animated ring
                const pulse = 0.5 + 0.5 * Math.sin(time * 4);
                ctx.save();
                ctx.globalAlpha = 0.3 + pulse * 0.4;
                ctx.beginPath();
                ctx.arc(n.x, n.y, NODE_RADIUS + 8 + pulse * 4, 0, Math.PI * 2);
                ctx.strokeStyle = colors.magenta;
                ctx.lineWidth = 2;
                ctx.stroke();
                ctx.restore();
            }
        }

        // ---- Interaction ----
        function getNodeAt(mx, my) {
            for (let i = nodes.length - 1; i >= 0; i--) {
                const n = nodes[i];
                if (math.dist(mx, my, n.x, n.y) < NODE_RADIUS + 4) return i;
            }
            return -1;
        }

        canvas.addEventListener('mousedown', (e) => {
            if (e.button !== 0) return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const idx = getNodeAt(mx, my);
            if (idx >= 0) {
                dragNode = nodes[idx];
                dragOffsetX = mx - dragNode.x;
                dragOffsetY = my - dragNode.y;
                dragNode.vx = 0;
                dragNode.vy = 0;
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (dragNode) {
                dragNode.x = mx - dragOffsetX;
                dragNode.y = my - dragOffsetY;
                dragNode.vx = 0;
                dragNode.vy = 0;
                canvas.style.cursor = 'grabbing';
                return;
            }

            const idx = getNodeAt(mx, my);
            if (idx >= 0) {
                hoveredNode = nodes[idx];
                canvas.style.cursor = 'grab';
                const n = nodes[idx];
                const nbrs = getNeighbors(idx);
                tooltip.show(e.clientX, e.clientY, `Node ${idx}`,
                    `h_${idx} = [${n.features.map(f => f.toFixed(2)).join(', ')}],\\; deg=${nbrs.length}`
                );
            } else {
                hoveredNode = null;
                canvas.style.cursor = 'crosshair';
                tooltip.hide();
            }
        });

        canvas.addEventListener('mouseup', (e) => {
            dragNode = null;
            canvas.style.cursor = 'default';
        });

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const idx = getNodeAt(mx, my);

            if (idx >= 0) {
                selectedNode = selectedNode === nodes[idx] ? null : nodes[idx];
            }
        });

        canvas.addEventListener('dblclick', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const idx = getNodeAt(mx, my);

            if (idx < 0) {
                // Add new node
                const node = createNode(mx, my);
                node.origFeatures = [...node.features];
                nodes.push(node);

                // Connect to nearest node
                if (nodes.length > 1) {
                    let minDist = Infinity, minIdx = 0;
                    for (let i = 0; i < nodes.length - 1; i++) {
                        const d = math.dist(mx, my, nodes[i].x, nodes[i].y);
                        if (d < minDist) { minDist = d; minIdx = i; }
                    }
                    addEdge(nodes.length - 1, minIdx);
                }
            }
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const idx = getNodeAt(mx, my);

            if (idx >= 0) {
                if (edgeSourceNode === null) {
                    edgeSourceNode = idx;
                } else {
                    addEdge(edgeSourceNode, idx);
                    edgeSourceNode = null;
                }
            } else {
                edgeSourceNode = null;
            }
        });

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
        }

        // ---- Controls ----
        const graphSection = ui.section('Graph');
        const roundsSlider = ui.slider('Message Passing Rounds', {
            min: 1, max: 5, value: numRounds, step: 1,
            onChange: v => { numRounds = v; }
        });
        const kHopSlider = ui.slider('Neighborhood (k-hop)', {
            min: 1, max: 3, value: kHop, step: 1,
            onChange: v => { kHop = v; }
        });
        graphSection.append(roundsSlider, kHopSlider);

        const aggSection = ui.section('Aggregation');
        const aggSelect = ui.select('Function', {
            options: [
                { value: 'mean', label: 'MEAN' },
                { value: 'sum', label: 'SUM' },
                { value: 'max', label: 'MAX' }
            ],
            value: aggregationFn,
            onChange: v => { aggregationFn = v; }
        });
        const fieldToggle = ui.toggle('Show Receptive Field', {
            value: showReceptiveField,
            onChange: v => { showReceptiveField = v; }
        });
        aggSection.append(aggSelect, fieldToggle);

        const trainSection = ui.section('Animation');
        const playback = ui.playback({
            onPlay: () => {
                playing = true;
                if (messagePassPhase === 'idle' || messagePassPhase === 'done') startMessagePassing();
            },
            onPause: () => { playing = false; },
            onStep: () => { stepMessagePassing(); },
            onReset: () => {
                playing = false;
                animating = false;
                messagePassPhase = 'idle';
                messagePulses = [];
                currentRound = 0;
                classificationDone = false;
                playback._setPlaying(false);
                for (const n of nodes) {
                    if (n.origFeatures) n.features = [...n.origFeatures];
                    n.classIdx = -1;
                    n.glowIntensity = 0;
                    n.updateAnim = 0;
                }
            }
        });
        const speedSlider = ui.slider('Animation Speed', {
            min: 0.002, max: 0.03, value: phaseSpeed, step: 0.001,
            onChange: v => { phaseSpeed = v; }
        });
        trainSection.append(playback, speedSlider);

        const graphActionsSection = ui.section('Graph Actions');
        const resetBtn = ui.button('Reset Graph', {
            onClick: () => {
                playing = false;
                animating = false;
                messagePassPhase = 'idle';
                messagePulses = [];
                playback._setPlaying(false);
                generateGraph();
            },
            variant: 'danger'
        });
        const removeNodeBtn = ui.button('Remove Selected Node', {
            onClick: () => {
                if (selectedNode === null) return;
                const idx = nodes.indexOf(selectedNode);
                // Remove edges involving this node
                edges = edges.filter(e => e.a !== idx && e.b !== idx);
                // Remap edge indices
                edges = edges.map(e => ({
                    a: e.a > idx ? e.a - 1 : e.a,
                    b: e.b > idx ? e.b - 1 : e.b
                }));
                nodes.splice(idx, 1);
                selectedNode = null;
                edgeSourceNode = null;
            },
            variant: 'default'
        });
        graphActionsSection.append(ui.buttonGroup([resetBtn, removeNodeBtn]));

        controls.append(graphSection, aggSection, trainSection, graphActionsSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            'A <strong>Graph Neural Network (GNN)</strong> learns representations for nodes, edges, or entire graphs by iteratively passing messages between neighbors in a graph structure.',
            [
                {
                    title: 'Why Graphs?',
                    content: 'Many real-world data are naturally graphs: social networks, molecules, knowledge graphs, citation networks, road networks. GNNs can learn from this relational structure directly.'
                },
                {
                    title: 'Message Passing Framework',
                    list: [
                        'Each node has a feature vector (embedding)',
                        'Nodes send their features to neighbors as "messages"',
                        'Each node aggregates received messages (SUM, MEAN, or MAX)',
                        'Node features are updated using the aggregated messages',
                        'This repeats for multiple rounds (layers)'
                    ]
                },
                {
                    title: 'GCN vs GAT vs GraphSAGE',
                    list: [
                        'GCN: normalizes by neighbor degree, symmetric aggregation',
                        'GAT: learns attention weights for each neighbor',
                        'GraphSAGE: samples neighbors, supports inductive learning'
                    ]
                },
                {
                    title: 'Receptive Field',
                    content: 'After k rounds of message passing, each node\'s representation captures information from its k-hop neighborhood. 1 layer = 1-hop, 2 layers = 2-hop, etc.'
                },
                {
                    title: 'Aggregation Functions',
                    list: [
                        'SUM: preserves structural info (distinguishes nodes by neighbor count)',
                        'MEAN: normalizes by degree, good for homogeneous neighborhoods',
                        'MAX: captures the most salient neighbor feature'
                    ]
                },
                {
                    title: 'Applications',
                    list: [
                        'Molecular property prediction (drug discovery)',
                        'Social network analysis (community detection)',
                        'Knowledge graph reasoning',
                        'Traffic forecasting on road networks',
                        'Recommendation systems'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click a node to select it and see its neighborhood',
                        'Drag nodes to reposition them',
                        'Double-click empty space to add a node',
                        'Right-click two nodes to create an edge between them',
                        'Use Play to watch message passing animation'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'GNN Update Rule',
            'h_v^{(l+1)} = \\sigma\\left(W^{(l)} \\cdot \\text{AGG}\\left(\\{h_u^{(l)} : u \\in \\mathcal{N}(v)\\}\\right) + b^{(l)}\\right)',
            'Each node updates its features by aggregating neighbor features, applying a learned linear transform, and a nonlinearity.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'GCN Layer',
            'H^{(l+1)} = \\sigma\\left(\\hat{D}^{-\\frac{1}{2}} \\hat{A} \\hat{D}^{-\\frac{1}{2}} H^{(l)} W^{(l)}\\right)',
            'Graph Convolutional Network normalizes by degree. A-hat includes self-loops: A-hat = A + I.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'GAT Attention',
            '\\alpha_{ij} = \\frac{\\exp\\left(\\text{LeakyReLU}\\left(a^T [W h_i \\| W h_j]\\right)\\right)}{\\sum_{k \\in \\mathcal{N}(i)} \\exp\\left(\\text{LeakyReLU}\\left(a^T [W h_i \\| W h_k]\\right)\\right)}',
            'Graph Attention Networks learn how much to attend to each neighbor.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Aggregation Functions',
            '\\text{AGG} = \\begin{cases} \\text{SUM:} & \\sum_{u \\in \\mathcal{N}(v)} h_u \\\\ \\text{MEAN:} & \\frac{1}{|\\mathcal{N}(v)|} \\sum_{u \\in \\mathcal{N}(v)} h_u \\\\ \\text{MAX:} & \\max_{u \\in \\mathcal{N}(v)} h_u \\end{cases}',
            'Different aggregation functions capture different structural information.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Graph-Level Readout',
            'h_G = \\text{READOUT}\\left(\\{h_v^{(L)} : v \\in G\\}\\right)',
            'For graph-level tasks, node embeddings are pooled into a single graph embedding.'
        ));

        // ---- Init ----
        doResize();
        generateGraph();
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
