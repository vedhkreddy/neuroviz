/* ============================================
   NeuroViz — Core Application Framework
   ============================================ */

window.NeuroViz = (() => {
    // ---- Registry ----
    const visualizations = new Map();
    const visited = new Set(JSON.parse(localStorage.getItem('nv-visited') || '[]'));
    let currentViz = null;
    let animationFrameId = null;

    // ---- Categories ----
    const categories = [
        {
            id: 'neural-networks',
            name: 'Neural Networks',
            icon: 'NN',
            description: 'Deep learning architectures from perceptrons to transformers',
            color: '#00e5ff'
        },
        {
            id: 'classical-ml',
            name: 'Classical ML',
            icon: 'ML',
            description: 'Foundational machine learning algorithms',
            color: '#00e676'
        },
        {
            id: 'computer-vision',
            name: 'Computer Vision',
            icon: 'CV',
            description: 'Image processing and visual recognition techniques',
            color: '#ff2d78'
        },
        {
            id: 'core-concepts',
            name: 'Core Concepts',
            icon: 'CC',
            description: 'Fundamental building blocks of AI/ML',
            color: '#ffc72c'
        }
    ];

    // ---- Color Palette ----
    const colors = {
        cyan: '#00e5ff',
        magenta: '#ff2d78',
        yellow: '#ffc72c',
        green: '#00e676',
        purple: '#b388ff',
        orange: '#ff9100',
        blue: '#448aff',
        red: '#ff5252',
        white: '#e8e8f0',
        muted: '#55557a',
        bg: '#06060f',
        surface: '#0c0c24',
        // Class colors for data visualization
        classColors: ['#00e5ff', '#ff2d78', '#ffc72c', '#00e676', '#b388ff', '#ff9100'],
        classColorsRGB: [
            [0, 229, 255], [255, 45, 120], [255, 199, 44],
            [0, 230, 118], [179, 136, 255], [255, 145, 0]
        ]
    };

    // ---- Easing Functions ----
    const ease = {
        linear: t => t,
        inQuad: t => t * t,
        outQuad: t => t * (2 - t),
        inOutQuad: t => t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t,
        inCubic: t => t * t * t,
        outCubic: t => (--t) * t * t + 1,
        inOutCubic: t => t < 0.5 ? 4 * t * t * t : (t - 1) * (2 * t - 2) * (2 * t - 2) + 1,
        outBack: t => { const s = 1.70158; return (t -= 1) * t * ((s + 1) * t + s) + 1; },
        outElastic: t => {
            if (t === 0 || t === 1) return t;
            return Math.pow(2, -10 * t) * Math.sin((t - 0.1) * 5 * Math.PI) + 1;
        },
        spring: (t, tension = 0.5) => {
            return 1 - Math.cos(t * 4.5 * Math.PI) * Math.exp(-t * 6 * tension);
        }
    };

    // ---- Math Helpers ----
    const math = {
        lerp: (a, b, t) => a + (b - a) * t,
        clamp: (v, min, max) => Math.max(min, Math.min(max, v)),
        map: (v, inMin, inMax, outMin, outMax) => outMin + (outMax - outMin) * ((v - inMin) / (inMax - inMin)),
        dist: (x1, y1, x2, y2) => Math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2),
        sigmoid: x => 1 / (1 + Math.exp(-x)),
        tanh: x => Math.tanh(x),
        relu: x => Math.max(0, x),
        leakyRelu: (x, alpha = 0.01) => x > 0 ? x : alpha * x,
        gelu: x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))),
        swish: x => x * (1 / (1 + Math.exp(-x))),
        softmax: arr => {
            const max = Math.max(...arr);
            const exps = arr.map(x => Math.exp(x - max));
            const sum = exps.reduce((a, b) => a + b, 0);
            return exps.map(e => e / sum);
        },
        gaussianRandom: () => {
            let u = 0, v = 0;
            while (u === 0) u = Math.random();
            while (v === 0) v = Math.random();
            return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
        },
        dot: (a, b) => a.reduce((s, v, i) => s + v * b[i], 0),
        matMul: (A, B) => {
            const rows = A.length, cols = B[0].length, n = B.length;
            const C = Array.from({ length: rows }, () => new Array(cols).fill(0));
            for (let i = 0; i < rows; i++)
                for (let j = 0; j < cols; j++)
                    for (let k = 0; k < n; k++)
                        C[i][j] += A[i][k] * B[k][j];
            return C;
        },
        transpose: M => M[0].map((_, i) => M.map(row => row[i])),
        // Numerical gradient (for visualization)
        numericalGradient: (f, x, h = 1e-5) => (f(x + h) - f(x - h)) / (2 * h)
    };

    // ---- Data Generators ----
    const data = {
        spiral: (n = 100, classes = 2, noise = 0.3) => {
            const points = [];
            for (let c = 0; c < classes; c++) {
                for (let i = 0; i < n; i++) {
                    const r = (i / n) * 1;
                    const t = (c * 4 + (i / n) * 4) + math.gaussianRandom() * noise;
                    points.push({
                        x: r * Math.cos(t),
                        y: r * Math.sin(t),
                        label: c
                    });
                }
            }
            return points;
        },
        circles: (n = 100, noise = 0.1) => {
            const points = [];
            for (let i = 0; i < n; i++) {
                const angle = Math.random() * Math.PI * 2;
                const r = 0.3 + math.gaussianRandom() * noise;
                points.push({ x: r * Math.cos(angle), y: r * Math.sin(angle), label: 0 });
            }
            for (let i = 0; i < n; i++) {
                const angle = Math.random() * Math.PI * 2;
                const r = 0.8 + math.gaussianRandom() * noise;
                points.push({ x: r * Math.cos(angle), y: r * Math.sin(angle), label: 1 });
            }
            return points;
        },
        moons: (n = 100, noise = 0.1) => {
            const points = [];
            for (let i = 0; i < n; i++) {
                const angle = Math.PI * (i / n);
                points.push({
                    x: Math.cos(angle) + math.gaussianRandom() * noise,
                    y: Math.sin(angle) + math.gaussianRandom() * noise,
                    label: 0
                });
                points.push({
                    x: 1 - Math.cos(angle) + math.gaussianRandom() * noise,
                    y: 0.5 - Math.sin(angle) + math.gaussianRandom() * noise,
                    label: 1
                });
            }
            return points;
        },
        blobs: (n = 50, centers = [[0.3, 0.3], [-0.3, -0.3], [0.3, -0.3]], std = 0.15) => {
            const points = [];
            centers.forEach((c, label) => {
                for (let i = 0; i < n; i++) {
                    points.push({
                        x: c[0] + math.gaussianRandom() * std,
                        y: c[1] + math.gaussianRandom() * std,
                        label
                    });
                }
            });
            return points;
        },
        xor: (n = 50, noise = 0.1) => {
            const points = [];
            for (let i = 0; i < n; i++) {
                const quadrant = i % 4;
                const x = (quadrant < 2 ? -0.5 : 0.5) + math.gaussianRandom() * noise;
                const y = (quadrant % 2 === 0 ? -0.5 : 0.5) + math.gaussianRandom() * noise;
                points.push({ x, y, label: (quadrant === 0 || quadrant === 3) ? 0 : 1 });
            }
            return points;
        },
        linear: (n = 100, noise = 0.15) => {
            const points = [];
            for (let i = 0; i < n; i++) {
                const x = (Math.random() - 0.5) * 2;
                const y = (Math.random() - 0.5) * 2;
                const label = y > 0.3 * x + math.gaussianRandom() * noise ? 1 : 0;
                points.push({ x, y, label });
            }
            return points;
        }
    };

    // ---- Canvas Drawing Utilities ----
    const draw = {
        clear: (ctx, color = '#040410') => {
            ctx.fillStyle = color;
            ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
        },

        circle: (ctx, x, y, r, fill, stroke = null, lineWidth = 1) => {
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            if (fill) { ctx.fillStyle = fill; ctx.fill(); }
            if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke(); }
        },

        glowCircle: (ctx, x, y, r, color, glowSize = 15, alpha = 0.4) => {
            ctx.save();
            ctx.shadowColor = color;
            ctx.shadowBlur = glowSize;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.globalAlpha = alpha;
            ctx.fill();
            ctx.globalAlpha = 1;
            ctx.fill();
            ctx.restore();
        },

        line: (ctx, x1, y1, x2, y2, color, width = 1, dash = null) => {
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            if (dash) ctx.setLineDash(dash);
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            if (dash) ctx.setLineDash([]);
        },

        glowLine: (ctx, x1, y1, x2, y2, color, width = 2, glow = 10) => {
            ctx.save();
            ctx.shadowColor = color;
            ctx.shadowBlur = glow;
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            ctx.restore();
        },

        arrow: (ctx, x1, y1, x2, y2, color, width = 2, headSize = 8) => {
            const angle = Math.atan2(y2 - y1, x2 - x1);
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();
            ctx.beginPath();
            ctx.fillStyle = color;
            ctx.moveTo(x2, y2);
            ctx.lineTo(x2 - headSize * Math.cos(angle - 0.4), y2 - headSize * Math.sin(angle - 0.4));
            ctx.lineTo(x2 - headSize * Math.cos(angle + 0.4), y2 - headSize * Math.sin(angle + 0.4));
            ctx.closePath();
            ctx.fill();
        },

        roundRect: (ctx, x, y, w, h, r, fill, stroke = null) => {
            ctx.beginPath();
            ctx.moveTo(x + r, y);
            ctx.arcTo(x + w, y, x + w, y + h, r);
            ctx.arcTo(x + w, y + h, x, y + h, r);
            ctx.arcTo(x, y + h, x, y, r);
            ctx.arcTo(x, y, x + w, y, r);
            ctx.closePath();
            if (fill) { ctx.fillStyle = fill; ctx.fill(); }
            if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
        },

        text: (ctx, text, x, y, { color = '#e8e8f0', size = 12, font = 'Inter', align = 'center', baseline = 'middle', weight = '400', mono = false } = {}) => {
            ctx.fillStyle = color;
            ctx.font = `${weight} ${size}px ${mono ? "'JetBrains Mono'" : font}`;
            ctx.textAlign = align;
            ctx.textBaseline = baseline;
            ctx.fillText(text, x, y);
        },

        grid: (ctx, w, h, spacing = 40, color = 'rgba(255,255,255,0.03)') => {
            ctx.strokeStyle = color;
            ctx.lineWidth = 1;
            for (let x = 0; x <= w; x += spacing) {
                ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
            }
            for (let y = 0; y <= h; y += spacing) {
                ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
            }
        },

        axes: (ctx, cx, cy, w, h, { color = 'rgba(255,255,255,0.15)', labelColor = '#55557a', xLabel = 'x', yLabel = 'y', ticks = true, tickCount = 5, range = [-1, 1] } = {}) => {
            // Axes lines
            draw.line(ctx, cx - w / 2, cy, cx + w / 2, cy, color, 1);
            draw.line(ctx, cx, cy - h / 2, cx, cy + h / 2, color, 1);
            // Labels
            draw.text(ctx, xLabel, cx + w / 2 + 16, cy, { color: labelColor, size: 11, mono: true });
            draw.text(ctx, yLabel, cx, cy - h / 2 - 14, { color: labelColor, size: 11, mono: true });
            // Ticks
            if (ticks) {
                for (let i = 0; i <= tickCount; i++) {
                    const t = i / tickCount;
                    const val = math.lerp(range[0], range[1], t).toFixed(1);
                    const x = cx - w / 2 + t * w;
                    const y = cy + h / 2 - t * h;
                    draw.line(ctx, x, cy - 3, x, cy + 3, color, 1);
                    draw.text(ctx, val, x, cy + 14, { color: labelColor, size: 9, mono: true });
                    draw.line(ctx, cx - 3, y, cx + 3, y, color, 1);
                    draw.text(ctx, val, cx - 18, y, { color: labelColor, size: 9, mono: true });
                }
            }
        },

        dataPoint: (ctx, x, y, label, { radius = 5, colors: cols = null, glow = false, alpha = 1 } = {}) => {
            const c = (cols || colors.classColors)[label % 6];
            ctx.globalAlpha = alpha;
            if (glow) {
                draw.glowCircle(ctx, x, y, radius, c, 12, 0.3);
            }
            draw.circle(ctx, x, y, radius, c, 'rgba(0,0,0,0.3)', 1.5);
            ctx.globalAlpha = 1;
        },

        neuron: (ctx, x, y, radius = 16, { activation = 0, color = null, label = '', glow = false, selected = false } = {}) => {
            const baseColor = color || colors.cyan;
            const intensity = Math.abs(activation);
            const alpha = 0.2 + intensity * 0.8;

            if (glow || selected) {
                ctx.save();
                ctx.shadowColor = baseColor;
                ctx.shadowBlur = selected ? 25 : 15;
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                ctx.fillStyle = baseColor;
                ctx.globalAlpha = 0.2;
                ctx.fill();
                ctx.restore();
            }

            // Background
            ctx.beginPath();
            ctx.arc(x, y, radius, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(12, 12, 36, 0.9)`;
            ctx.fill();

            // Border with activation intensity
            ctx.beginPath();
            ctx.arc(x, y, radius, 0, Math.PI * 2);
            ctx.strokeStyle = baseColor;
            ctx.globalAlpha = alpha;
            ctx.lineWidth = selected ? 2.5 : 1.5;
            ctx.stroke();
            ctx.globalAlpha = 1;

            // Inner fill based on activation
            if (activation !== 0) {
                ctx.beginPath();
                ctx.arc(x, y, radius - 2, 0, Math.PI * 2);
                ctx.fillStyle = activation > 0 ? baseColor : colors.magenta;
                ctx.globalAlpha = intensity * 0.3;
                ctx.fill();
                ctx.globalAlpha = 1;
            }

            // Label
            if (label) {
                draw.text(ctx, label, x, y, { size: Math.min(10, radius * 0.8), mono: true, color: 'rgba(255,255,255,0.7)' });
            }
        },

        connection: (ctx, x1, y1, x2, y2, { weight = 0, color = null, pulse = false, pulseProgress = 0, selected = false } = {}) => {
            const w = Math.abs(weight);
            const c = color || (weight >= 0 ? colors.cyan : colors.magenta);
            const alpha = Math.max(0.08, Math.min(0.8, w));
            const lineWidth = Math.max(0.5, Math.min(3, w * 2));

            ctx.globalAlpha = selected ? 1 : alpha;
            draw.line(ctx, x1, y1, x2, y2, c, selected ? lineWidth + 1 : lineWidth);
            ctx.globalAlpha = 1;

            // Pulse animation (data flowing through)
            if (pulse && pulseProgress >= 0 && pulseProgress <= 1) {
                const px = math.lerp(x1, x2, pulseProgress);
                const py = math.lerp(y1, y2, pulseProgress);
                draw.glowCircle(ctx, px, py, 4, c, 15, 0.8);
            }
        },

        // Heatmap cell
        heatmapCell: (ctx, x, y, w, h, value, { colormap = 'viridis', border = false } = {}) => {
            const color = draw.colormapValue(value, colormap);
            ctx.fillStyle = color;
            ctx.fillRect(x, y, w, h);
            if (border) {
                ctx.strokeStyle = 'rgba(255,255,255,0.1)';
                ctx.lineWidth = 0.5;
                ctx.strokeRect(x, y, w, h);
            }
        },

        colormapValue: (t, name = 'viridis') => {
            t = math.clamp(t, 0, 1);
            const maps = {
                viridis: [
                    [68, 1, 84], [72, 36, 117], [65, 68, 135], [53, 95, 141],
                    [42, 120, 142], [33, 145, 140], [34, 168, 132], [68, 191, 112],
                    [122, 209, 81], [189, 223, 38], [253, 231, 37]
                ],
                magma: [
                    [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129],
                    [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 140],
                    [254, 248, 213]
                ],
                coolwarm: [
                    [59, 76, 192], [98, 130, 234], [141, 176, 254], [184, 208, 249],
                    [221, 221, 221], [245, 196, 173], [244, 154, 123], [222, 96, 77],
                    [180, 4, 38]
                ],
                plasma: [
                    [13, 8, 135], [75, 3, 161], [125, 3, 168], [168, 34, 150],
                    [203, 70, 121], [229, 107, 93], [248, 148, 65], [253, 195, 40],
                    [240, 249, 33]
                ]
            };
            const map = maps[name] || maps.viridis;
            const idx = t * (map.length - 1);
            const lo = Math.floor(idx);
            const hi = Math.min(lo + 1, map.length - 1);
            const f = idx - lo;
            const r = Math.round(math.lerp(map[lo][0], map[hi][0], f));
            const g = Math.round(math.lerp(map[lo][1], map[hi][1], f));
            const b = Math.round(math.lerp(map[lo][2], map[hi][2], f));
            return `rgb(${r},${g},${b})`;
        },

        // Draw a function curve
        curve: (ctx, fn, xMin, xMax, { toScreenX, toScreenY, color = colors.cyan, width = 2, glow = false, steps = 200 } = {}) => {
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            if (glow) { ctx.shadowColor = color; ctx.shadowBlur = 10; }
            for (let i = 0; i <= steps; i++) {
                const x = xMin + (xMax - xMin) * (i / steps);
                const y = fn(x);
                const sx = toScreenX(x);
                const sy = toScreenY(y);
                if (i === 0) ctx.moveTo(sx, sy);
                else ctx.lineTo(sx, sy);
            }
            ctx.stroke();
            if (glow) { ctx.shadowBlur = 0; }
        },

        // Loss chart / mini chart
        miniChart: (ctx, data, { width, height, color = colors.cyan, label = '', bgColor = 'rgba(4,4,16,0.8)' } = {}) => {
            if (data.length < 2) return;
            ctx.fillStyle = bgColor;
            ctx.fillRect(0, 0, width, height);
            const maxVal = Math.max(...data) * 1.1 || 1;
            const minVal = Math.min(0, Math.min(...data));
            const pad = { top: 20, right: 10, bottom: 8, left: 8 };
            const chartW = width - pad.left - pad.right;
            const chartH = height - pad.top - pad.bottom;

            // Fill gradient
            ctx.beginPath();
            ctx.moveTo(pad.left, pad.top + chartH);
            for (let i = 0; i < data.length; i++) {
                const x = pad.left + (i / (data.length - 1)) * chartW;
                const y = pad.top + (1 - (data[i] - minVal) / (maxVal - minVal)) * chartH;
                ctx.lineTo(x, y);
            }
            ctx.lineTo(pad.left + chartW, pad.top + chartH);
            ctx.closePath();
            const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + chartH);
            grad.addColorStop(0, color.replace(')', ',0.15)').replace('rgb', 'rgba'));
            grad.addColorStop(1, 'transparent');
            ctx.fillStyle = grad;
            ctx.fill();

            // Line
            ctx.beginPath();
            for (let i = 0; i < data.length; i++) {
                const x = pad.left + (i / (data.length - 1)) * chartW;
                const y = pad.top + (1 - (data[i] - minVal) / (maxVal - minVal)) * chartH;
                if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5;
            ctx.stroke();

            // Label
            if (label) {
                draw.text(ctx, label, pad.left + 2, 10, { color: '#55557a', size: 9, weight: '600', align: 'left', mono: true });
            }
            // Value
            draw.text(ctx, data[data.length - 1].toFixed(4), width - pad.right - 2, 10, { color, size: 9, align: 'right', mono: true });
        }
    };

    // ---- UI Component Builders ----
    const ui = {
        slider: (label, { min = 0, max = 1, value = 0.5, step = 0.01, onChange = () => {} } = {}) => {
            const wrap = document.createElement('div');
            wrap.className = 'ctrl-row';
            wrap.style.flexDirection = 'column';
            wrap.style.alignItems = 'stretch';

            const header = document.createElement('div');
            header.style.cssText = 'display:flex;justify-content:space-between;align-items:center;';

            const lbl = document.createElement('span');
            lbl.className = 'ctrl-label';
            lbl.textContent = label;

            const val = document.createElement('span');
            val.className = 'ctrl-value';
            val.textContent = Number(value).toFixed(step < 1 ? Math.max(0, -Math.floor(Math.log10(step))) : 0);

            header.append(lbl, val);

            const input = document.createElement('input');
            input.type = 'range';
            input.min = min;
            input.max = max;
            input.value = value;
            input.step = step;
            input.addEventListener('input', () => {
                const v = parseFloat(input.value);
                val.textContent = v.toFixed(step < 1 ? Math.max(0, -Math.floor(Math.log10(step))) : 0);
                onChange(v);
            });

            wrap.append(header, input);
            wrap._input = input;
            wrap._setValue = (v) => {
                input.value = v;
                val.textContent = Number(v).toFixed(step < 1 ? Math.max(0, -Math.floor(Math.log10(step))) : 0);
            };
            return wrap;
        },

        button: (label, { onClick = () => {}, variant = 'default', icon = '' } = {}) => {
            const btn = document.createElement('button');
            btn.className = `ctrl-btn ${variant}`;
            btn.innerHTML = icon ? `${icon} ${label}` : label;
            btn.addEventListener('click', onClick);
            return btn;
        },

        buttonGroup: (buttons) => {
            const group = document.createElement('div');
            group.className = 'ctrl-btn-group';
            buttons.forEach(b => group.appendChild(b));
            return group;
        },

        select: (label, { options = [], value = '', onChange = () => {} } = {}) => {
            const wrap = document.createElement('div');
            wrap.className = 'ctrl-row';

            const lbl = document.createElement('span');
            lbl.className = 'ctrl-label';
            lbl.textContent = label;

            const sel = document.createElement('select');
            sel.className = 'ctrl-select';
            options.forEach(opt => {
                const o = document.createElement('option');
                o.value = typeof opt === 'string' ? opt : opt.value;
                o.textContent = typeof opt === 'string' ? opt : opt.label;
                if (o.value === value) o.selected = true;
                sel.appendChild(o);
            });
            sel.addEventListener('change', () => onChange(sel.value));

            wrap.append(lbl, sel);
            wrap._select = sel;
            return wrap;
        },

        toggle: (label, { value = false, onChange = () => {} } = {}) => {
            const wrap = document.createElement('div');
            wrap.className = 'ctrl-row';

            const lbl = document.createElement('span');
            lbl.className = 'ctrl-label';
            lbl.textContent = label;

            const tog = document.createElement('div');
            tog.className = `ctrl-toggle ${value ? 'active' : ''}`;
            tog.addEventListener('click', () => {
                tog.classList.toggle('active');
                onChange(tog.classList.contains('active'));
            });

            wrap.append(lbl, tog);
            wrap._toggle = tog;
            return wrap;
        },

        section: (title) => {
            const div = document.createElement('div');
            div.className = 'ctrl-group';
            if (title) {
                const h = document.createElement('div');
                h.className = 'ctrl-group-title';
                h.textContent = title;
                div.appendChild(h);
            }
            return div;
        },

        playback: ({ onPlay = () => {}, onPause = () => {}, onStep = () => {}, onReset = () => {} } = {}) => {
            const wrap = document.createElement('div');
            wrap.className = 'playback-controls';
            let playing = false;

            const playBtn = document.createElement('button');
            playBtn.className = 'playback-btn';
            playBtn.innerHTML = '&#9654;';
            playBtn.title = 'Play / Pause';
            playBtn.addEventListener('click', () => {
                playing = !playing;
                playBtn.classList.toggle('playing', playing);
                playBtn.innerHTML = playing ? '&#9646;&#9646;' : '&#9654;';
                if (playing) onPlay(); else onPause();
            });

            const stepBtn = document.createElement('button');
            stepBtn.className = 'playback-btn';
            stepBtn.innerHTML = '&#9654;|';
            stepBtn.title = 'Step';
            stepBtn.addEventListener('click', onStep);

            const resetBtn = document.createElement('button');
            resetBtn.className = 'playback-btn';
            resetBtn.innerHTML = '&#8634;';
            resetBtn.title = 'Reset';
            resetBtn.addEventListener('click', () => {
                playing = false;
                playBtn.classList.remove('playing');
                playBtn.innerHTML = '&#9654;';
                onReset();
            });

            wrap.append(resetBtn, playBtn, stepBtn);
            wrap._isPlaying = () => playing;
            wrap._setPlaying = (v) => {
                playing = v;
                playBtn.classList.toggle('playing', v);
                playBtn.innerHTML = v ? '&#9646;&#9646;' : '&#9654;';
            };
            return wrap;
        },

        info: (description, sections = []) => {
            const frag = document.createDocumentFragment();
            const desc = document.createElement('p');
            desc.className = 'info-description';
            desc.innerHTML = description;
            frag.appendChild(desc);

            sections.forEach(s => {
                const sec = document.createElement('div');
                sec.className = 'info-section';
                const h = document.createElement('h4');
                h.textContent = s.title;
                sec.appendChild(h);
                if (s.content) {
                    const p = document.createElement('p');
                    p.innerHTML = s.content;
                    sec.appendChild(p);
                }
                if (s.list) {
                    const ul = document.createElement('ul');
                    s.list.forEach(item => {
                        const li = document.createElement('li');
                        li.innerHTML = item;
                        ul.appendChild(li);
                    });
                    sec.appendChild(ul);
                }
                frag.appendChild(sec);
            });
            return frag;
        },

        mathBlock: (title, latex, explanation = '') => {
            const block = document.createElement('div');
            block.className = 'math-block';
            if (title) {
                const t = document.createElement('div');
                t.className = 'math-block-title';
                t.textContent = title;
                block.appendChild(t);
            }
            const mathDiv = document.createElement('div');
            try {
                katex.render(latex, mathDiv, { displayMode: true, throwOnError: false, trust: true });
            } catch (e) {
                mathDiv.textContent = latex;
            }
            block.appendChild(mathDiv);

            if (explanation) {
                const exp = document.createElement('div');
                exp.className = 'math-explanation';
                exp.innerHTML = explanation;
                block.appendChild(exp);
            }
            return block;
        }
    };

    // ---- Math Tooltip ----
    const tooltip = {
        el: null,
        show: (x, y, label, latex) => {
            if (!tooltip.el) tooltip.el = document.getElementById('math-tooltip');
            tooltip.el.innerHTML = '';
            if (label) {
                const lbl = document.createElement('div');
                lbl.className = 'tooltip-label';
                lbl.textContent = label;
                tooltip.el.appendChild(lbl);
            }
            const mathDiv = document.createElement('div');
            try {
                katex.render(latex, mathDiv, { displayMode: false, throwOnError: false });
            } catch (e) {
                mathDiv.textContent = latex;
            }
            tooltip.el.appendChild(mathDiv);

            // Position
            const rect = tooltip.el.getBoundingClientRect();
            tooltip.el.style.left = Math.min(x + 12, window.innerWidth - 420) + 'px';
            tooltip.el.style.top = Math.max(8, y - 40) + 'px';
            tooltip.el.classList.add('visible');
        },
        hide: () => {
            if (tooltip.el) tooltip.el.classList.remove('visible');
        }
    };

    // ---- Canvas Setup Helper ----
    function createCanvas(container, { id = 'viz-canvas', dpr = true } = {}) {
        const canvas = document.createElement('canvas');
        canvas.id = id;
        container.appendChild(canvas);

        const resize = () => {
            const rect = container.getBoundingClientRect();
            const ratio = dpr ? (window.devicePixelRatio || 1) : 1;
            canvas.width = rect.width * ratio;
            canvas.height = rect.height * ratio;
            canvas.style.width = rect.width + 'px';
            canvas.style.height = rect.height + 'px';
            const ctx = canvas.getContext('2d');
            ctx.scale(ratio, ratio);
            return { width: rect.width, height: rect.height, ratio };
        };

        const dims = resize();
        const ctx = canvas.getContext('2d');

        return { canvas, ctx, resize, ...dims };
    }

    // ---- Coordinate Transform Helper ----
    function createTransform(canvasWidth, canvasHeight, { xRange = [-1, 1], yRange = [-1, 1], padding = 60 } = {}) {
        const plotW = canvasWidth - padding * 2;
        const plotH = canvasHeight - padding * 2;
        return {
            toScreenX: x => padding + (x - xRange[0]) / (xRange[1] - xRange[0]) * plotW,
            toScreenY: y => padding + (1 - (y - yRange[0]) / (yRange[1] - yRange[0])) * plotH,
            toDataX: sx => xRange[0] + (sx - padding) / plotW * (xRange[1] - xRange[0]),
            toDataY: sy => yRange[0] + (1 - (sy - padding) / plotH) * (yRange[1] - yRange[0]),
            plotW, plotH, padding,
            xRange, yRange
        };
    }

    // ---- Home Page Background ----
    function initHomeCanvas() {
        const canvas = document.getElementById('home-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const nodes = [];
        const numNodes = 80;

        function resize() {
            canvas.width = canvas.parentElement ? window.innerWidth - 280 : window.innerWidth;
            canvas.height = window.innerHeight;
        }
        resize();
        window.addEventListener('resize', resize);

        for (let i = 0; i < numNodes; i++) {
            nodes.push({
                x: Math.random() * canvas.width,
                y: Math.random() * canvas.height,
                vx: (Math.random() - 0.5) * 0.5,
                vy: (Math.random() - 0.5) * 0.5,
                radius: 2 + Math.random() * 3,
                color: colors.classColors[Math.floor(Math.random() * 4)]
            });
        }

        function animate() {
            ctx.fillStyle = 'rgba(4, 4, 16, 0.15)';
            ctx.fillRect(0, 0, canvas.width, canvas.height);

            nodes.forEach(n => {
                n.x += n.vx;
                n.y += n.vy;
                if (n.x < 0 || n.x > canvas.width) n.vx *= -1;
                if (n.y < 0 || n.y > canvas.height) n.vy *= -1;
            });

            // Connections
            for (let i = 0; i < nodes.length; i++) {
                for (let j = i + 1; j < nodes.length; j++) {
                    const d = math.dist(nodes[i].x, nodes[i].y, nodes[j].x, nodes[j].y);
                    if (d < 150) {
                        const alpha = (1 - d / 150) * 0.12;
                        ctx.strokeStyle = `rgba(0, 229, 255, ${alpha})`;
                        ctx.lineWidth = 0.5;
                        ctx.beginPath();
                        ctx.moveTo(nodes[i].x, nodes[i].y);
                        ctx.lineTo(nodes[j].x, nodes[j].y);
                        ctx.stroke();
                    }
                }
            }

            // Nodes
            nodes.forEach(n => {
                ctx.beginPath();
                ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
                ctx.fillStyle = n.color;
                ctx.globalAlpha = 0.6;
                ctx.fill();
                ctx.globalAlpha = 1;
            });

            homeAnimId = requestAnimationFrame(animate);
        }

        animate();
    }

    let homeAnimId = null;

    // ---- Logo Canvas ----
    function initLogoCanvas() {
        const canvas = document.getElementById('logo-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        canvas.width = 36 * dpr;
        canvas.height = 36 * dpr;
        ctx.scale(dpr, dpr);

        // Draw a mini neural network
        ctx.fillStyle = '#0c0c24';
        ctx.fillRect(0, 0, 36, 36);

        const layers = [[18, 8], [18, 18], [18, 28]];
        const cols = [8, 18, 28];

        [[0,0,1,0],[0,0,1,1],[0,1,1,0],[0,1,1,1],[1,0,2,0],[1,0,2,1],[1,1,2,0],[1,1,2,1]].forEach(([cl, ci, nl, ni]) => {
            ctx.strokeStyle = 'rgba(0, 229, 255, 0.3)';
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(cols[cl], layers[cl === 0 ? 0 : cl === 1 ? 0 : 1][ci]);
            ctx.lineTo(cols[nl], layers[nl === 1 ? 0 : 1][ni]);
            ctx.stroke();
        });

        // Nodes
        [[cols[0], 8], [cols[0], 28], [cols[1], 13], [cols[1], 23], [cols[2], 18]].forEach(([x, y], i) => {
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fillStyle = [colors.cyan, colors.cyan, colors.purple, colors.purple, colors.magenta][i];
            ctx.fill();
        });
    }

    // ---- Navigation ----
    function buildNav() {
        const navList = document.getElementById('nav-list');
        const homeCats = document.getElementById('home-categories');
        navList.innerHTML = '';
        homeCats.innerHTML = '';

        categories.forEach(cat => {
            const vizs = [...visualizations.values()].filter(v => v.category === cat.id);
            if (vizs.length === 0) return;

            // Sidebar category
            const catDiv = document.createElement('div');
            catDiv.className = 'nav-category';
            catDiv.dataset.category = cat.id;

            const header = document.createElement('div');
            header.className = 'nav-category-header';
            header.innerHTML = `<span class="nav-category-icon">${cat.icon}</span> ${cat.name}`;
            catDiv.appendChild(header);

            const list = document.createElement('ul');
            list.className = 'nav-items';
            vizs.forEach(v => {
                const li = document.createElement('li');
                li.className = `nav-item ${visited.has(v.id) ? 'visited' : ''}`;
                li.dataset.id = v.id;
                li.innerHTML = `${v.name} <span class="item-status"></span>`;
                li.addEventListener('click', () => navigateTo(v.id));
                list.appendChild(li);
            });
            catDiv.appendChild(list);
            navList.appendChild(catDiv);

            // Home category card
            const card = document.createElement('div');
            card.className = 'home-category-card';
            card.dataset.category = cat.id;
            card.innerHTML = `
                <h3>${cat.name}</h3>
                <p>${cat.description}</p>
                <div class="category-algo-list">
                    ${vizs.map(v => `<span class="algo-tag" data-id="${v.id}">${v.name}</span>`).join('')}
                </div>
            `;
            card.querySelectorAll('.algo-tag').forEach(tag => {
                tag.addEventListener('click', (e) => {
                    e.stopPropagation();
                    navigateTo(tag.dataset.id);
                });
            });
            homeCats.appendChild(card);
        });

        // Update counts
        document.getElementById('total-count').textContent = visualizations.size;
        document.getElementById('home-algo-count').textContent = visualizations.size;
        document.getElementById('explored-count').textContent = visited.size;
        updateProgress();
    }

    function updateProgress() {
        const pct = visualizations.size > 0 ? (visited.size / visualizations.size) * 100 : 0;
        document.getElementById('explore-progress').style.width = pct + '%';
        document.getElementById('explored-count').textContent = visited.size;
        document.getElementById('total-count').textContent = visualizations.size;
    }

    // ---- Search ----
    function initSearch() {
        const input = document.getElementById('search');
        input.addEventListener('input', () => {
            const q = input.value.toLowerCase().trim();
            document.querySelectorAll('.nav-item').forEach(item => {
                const match = !q || item.textContent.toLowerCase().includes(q);
                item.style.display = match ? '' : 'none';
            });
            document.querySelectorAll('.nav-category').forEach(cat => {
                const hasVisible = cat.querySelector('.nav-item:not([style*="display: none"])');
                cat.style.display = hasVisible ? '' : 'none';
            });
        });
    }

    // ---- Navigation / Routing ----
    function navigateTo(vizId) {
        if (currentViz && currentViz.destroy) {
            currentViz.destroy();
        }
        currentViz = null;

        const viz = visualizations.get(vizId);
        if (!viz) return;

        // Mark visited
        visited.add(vizId);
        localStorage.setItem('nv-visited', JSON.stringify([...visited]));
        updateProgress();

        // Update nav active state
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.toggle('active', item.dataset.id === vizId);
            if (item.dataset.id === vizId) item.classList.add('visited');
        });

        // Switch page
        document.getElementById('home-page').classList.remove('active');
        const vizPage = document.getElementById('viz-page');
        vizPage.classList.add('active');
        vizPage.style.display = 'flex';

        // Set header
        document.getElementById('viz-title').textContent = viz.name;
        const badge = document.getElementById('viz-category');
        const cat = categories.find(c => c.id === viz.category);
        badge.textContent = cat ? cat.name : viz.category;
        badge.dataset.category = viz.category;

        // Clear panels
        const container = document.getElementById('viz-container');
        const controlsPanel = document.getElementById('panel-controls');
        const infoPanel = document.getElementById('panel-info');
        const mathPanel = document.getElementById('panel-math');
        container.innerHTML = '';
        controlsPanel.innerHTML = '';
        infoPanel.innerHTML = '';
        mathPanel.innerHTML = '';

        // Cancel any existing animation
        if (animationFrameId) cancelAnimationFrame(animationFrameId);

        // Initialize visualization
        currentViz = viz;
        if (viz.init) {
            viz.init({
                container,
                controls: controlsPanel,
                info: infoPanel,
                math: mathPanel
            });
        }

        // Update hash
        window.location.hash = vizId;

        // Close mobile sidebar
        document.getElementById('sidebar').classList.remove('open');
    }

    function navigateHome() {
        if (currentViz && currentViz.destroy) {
            currentViz.destroy();
        }
        currentViz = null;
        if (animationFrameId) cancelAnimationFrame(animationFrameId);

        document.getElementById('viz-page').classList.remove('active');
        document.getElementById('viz-page').style.display = 'none';
        document.getElementById('home-page').classList.add('active');
        document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
        window.location.hash = '';
    }

    // ---- Panel Tabs ----
    function initPanelTabs() {
        document.querySelectorAll('.panel-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.panel-tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.panel-content').forEach(c => c.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById(`panel-${tab.dataset.tab}`).classList.add('active');
            });
        });
    }

    // ---- Panel Toggle ----
    function initPanelToggle() {
        const btn = document.getElementById('toggle-panel');
        const panel = document.getElementById('viz-panel');
        btn.addEventListener('click', () => {
            panel.classList.toggle('collapsed');
            btn.classList.toggle('active');
        });
    }

    // ---- Fullscreen ----
    function initFullscreen() {
        document.getElementById('viz-fullscreen').addEventListener('click', () => {
            const container = document.getElementById('viz-container');
            if (document.fullscreenElement) {
                document.exitFullscreen();
            } else {
                container.requestFullscreen().catch(() => {});
            }
        });
    }

    // ---- Initialization ----
    function init() {
        initLogoCanvas();
        initHomeCanvas();
        buildNav();
        initSearch();
        initPanelTabs();
        initPanelToggle();
        initFullscreen();

        // Back button
        document.getElementById('back-btn').addEventListener('click', navigateHome);

        // Mobile menu
        document.getElementById('menu-toggle').addEventListener('click', () => {
            document.getElementById('sidebar').classList.toggle('open');
        });

        // Hash routing
        const hash = window.location.hash.slice(1);
        if (hash && visualizations.has(hash)) {
            navigateTo(hash);
        }

        // Handle resize
        window.addEventListener('resize', () => {
            if (currentViz && currentViz.resize) currentViz.resize();
        });

        console.log(`%c NeuroViz %c ${visualizations.size} algorithms loaded`, 'background:#00e5ff;color:#000;padding:2px 8px;border-radius:3px;font-weight:bold;', 'color:#888;');
    }

    // ---- Public API ----
    return {
        init,
        register: (config) => {
            visualizations.set(config.id, config);
        },
        navigateTo,
        navigateHome,
        // Expose utilities for visualization modules
        colors,
        ease,
        math,
        data,
        draw,
        ui,
        tooltip,
        createCanvas,
        createTransform,
        // Animation loop helper
        animate: (callback) => {
            function loop(time) {
                animationFrameId = requestAnimationFrame(loop);
                callback(time);
            }
            animationFrameId = requestAnimationFrame(loop);
            return () => cancelAnimationFrame(animationFrameId);
        }
    };
})();
