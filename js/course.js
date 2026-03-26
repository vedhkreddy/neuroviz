/* ============================================
   NeuroViz — Course System
   Guided learning path with step-by-step lessons
   ============================================ */

(function () {
    const progress = JSON.parse(localStorage.getItem('nv-course-progress') || '{}');
    let currentLesson = null;
    let currentStepIdx = 0;
    let courseMode = false;

    // ---- Curriculum Structure ----
    const curriculum = [
        {
            phase: 1,
            title: 'Foundations',
            description: 'Core building blocks every AI/ML concept depends on',
            color: '#00e5ff',
            lessons: [
                { id: 'L01', vizId: 'activations', title: 'Activation Functions', subtitle: 'Why neural networks need nonlinearity', minutes: 12, steps: [] },
                { id: 'L02', vizId: 'loss-functions', title: 'Loss Functions', subtitle: 'How machines measure their mistakes', minutes: 15, steps: [] },
                { id: 'L03', vizId: 'gradient-descent', title: 'Gradient Descent', subtitle: 'Finding the bottom of the hill', minutes: 15, steps: [] },
                { id: 'L04', vizId: 'backpropagation', title: 'Backpropagation', subtitle: 'How neural networks actually learn', minutes: 18, steps: [] },
            ]
        },
        {
            phase: 2,
            title: 'Your First Neural Networks',
            description: 'From a single neuron to deep networks that learn',
            color: '#00e676',
            lessons: [
                { id: 'L05', vizId: 'perceptron', title: 'The Perceptron', subtitle: 'The simplest possible neural network', minutes: 12, steps: [] },
                { id: 'L06', vizId: 'mlp', title: 'Multi-Layer Perceptron', subtitle: 'Stacking neurons to learn anything', minutes: 18, steps: [] },
            ]
        },
        {
            phase: 3,
            title: 'Classical Machine Learning',
            description: 'Powerful algorithms that don\'t need neural networks',
            color: '#ffc72c',
            lessons: [
                { id: 'L07', vizId: 'knn', title: 'K-Nearest Neighbors', subtitle: 'The simplest idea in ML — just ask your neighbors', minutes: 12, steps: [] },
                { id: 'L08', vizId: 'kmeans', title: 'K-Means Clustering', subtitle: 'Finding groups nobody told you about', minutes: 12, steps: [] },
                { id: 'L09', vizId: 'pca', title: 'PCA', subtitle: 'Squeezing high-dimensional data into fewer dimensions', minutes: 14, steps: [] },
                { id: 'L10', vizId: 'svm', title: 'Support Vector Machines', subtitle: 'Drawing the best possible dividing line', minutes: 15, steps: [] },
                { id: 'L11', vizId: 'decision-tree', title: 'Decision Trees', subtitle: 'A flowchart that learns from data', minutes: 12, steps: [] },
            ]
        },
        {
            phase: 4,
            title: 'Deep Learning Architectures',
            description: 'Specialized networks for images, sequences, and language',
            color: '#ff2d78',
            lessons: [
                { id: 'L12', vizId: 'conv-ops', title: 'Convolution Operations', subtitle: 'How computers see edges and patterns', minutes: 10, steps: [] },
                { id: 'L13', vizId: 'cnn', title: 'Convolutional Neural Networks', subtitle: 'Teaching neural networks to see', minutes: 18, steps: [] },
                { id: 'L14', vizId: 'rnn-lstm', title: 'RNNs and LSTMs', subtitle: 'Networks with memory for sequential data', minutes: 18, steps: [] },
                { id: 'L15', vizId: 'transformer', title: 'The Transformer', subtitle: 'Attention is all you need', minutes: 20, steps: [] },
            ]
        },
        {
            phase: 5,
            title: 'Generative Models',
            description: 'AI that creates — images, music, data, and more',
            color: '#b388ff',
            lessons: [
                { id: 'L16', vizId: 'autoencoder', title: 'Autoencoders & VAEs', subtitle: 'Compressing data and generating new samples', minutes: 15, steps: [] },
                { id: 'L17', vizId: 'gan', title: 'GANs', subtitle: 'Two networks competing to create art', minutes: 15, steps: [] },
                { id: 'L18', vizId: 'diffusion', title: 'Diffusion Models', subtitle: 'Creating by learning to undo noise', minutes: 16, steps: [] },
            ]
        },
        {
            phase: 6,
            title: 'Frontier Topics',
            description: 'Cutting-edge architectures pushing AI forward',
            color: '#ff9100',
            lessons: [
                { id: 'L19', vizId: 'gnn', title: 'Graph Neural Networks', subtitle: 'Learning on networks and relationships', minutes: 15, steps: [] },
                { id: 'L20', vizId: 'pinn', title: 'Physics-Informed Neural Networks', subtitle: 'Neural networks that obey the laws of physics', minutes: 14, steps: [] },
            ]
        }
    ];

    // ---- Lesson content will be added by addLessons() ----
    const lessonContent = {};

    function addLessons(content) {
        Object.assign(lessonContent, content);
        // Assign steps to curriculum
        curriculum.forEach(phase => {
            phase.lessons.forEach(lesson => {
                if (lessonContent[lesson.id]) {
                    lesson.steps = lessonContent[lesson.id];
                }
            });
        });
    }

    // ---- Get all lessons flat ----
    function getAllLessons() {
        const all = [];
        curriculum.forEach(phase => {
            phase.lessons.forEach(lesson => {
                all.push({ ...lesson, phase: phase.phase, phaseTitle: phase.title, phaseColor: phase.color });
            });
        });
        return all;
    }

    function getLessonById(id) {
        return getAllLessons().find(l => l.id === id);
    }

    function getNextLesson(currentId) {
        const all = getAllLessons();
        const idx = all.findIndex(l => l.id === currentId);
        return idx < all.length - 1 ? all[idx + 1] : null;
    }

    // ---- Render Course Roadmap ----
    function renderRoadmap() {
        const container = document.getElementById('course-roadmap');
        if (!container) return;
        container.innerHTML = '';

        let lessonNum = 0;
        const completedCount = Object.values(progress).filter(p => p.completed).length;
        const totalCount = getAllLessons().length;

        document.getElementById('course-completed').textContent = completedCount;
        document.getElementById('course-total').textContent = totalCount;
        document.getElementById('course-progress-fill').style.width = (totalCount > 0 ? (completedCount / totalCount) * 100 : 0) + '%';

        // Find next incomplete lesson
        const allLessons = getAllLessons();
        const nextLesson = allLessons.find(l => !progress[l.id]?.completed);

        curriculum.forEach(phase => {
            const phaseDiv = document.createElement('div');
            phaseDiv.className = 'course-phase';
            phaseDiv.dataset.phase = phase.phase;

            // Phase header
            const header = document.createElement('div');
            header.className = 'course-phase-header';
            header.innerHTML = `
                <span class="course-phase-number">${phase.phase}</span>
                <div>
                    <div class="course-phase-title">${phase.title}</div>
                    <div class="course-phase-desc">${phase.description}</div>
                </div>
            `;
            phaseDiv.appendChild(header);

            // Lesson cards
            const lessonsDiv = document.createElement('div');
            lessonsDiv.className = 'course-lessons';

            phase.lessons.forEach(lesson => {
                lessonNum++;
                const isCompleted = progress[lesson.id]?.completed;
                const isCurrent = nextLesson && nextLesson.id === lesson.id;
                const stepCount = lesson.steps?.length || 0;

                const card = document.createElement('div');
                card.className = `course-lesson-card ${isCompleted ? 'completed' : ''} ${isCurrent ? 'current' : ''}`;
                card.innerHTML = `
                    <div class="lesson-card-num">${isCompleted ? '&#10003;' : lessonNum}</div>
                    <div class="lesson-card-info">
                        <div class="lesson-card-title">${lesson.title}</div>
                        <div class="lesson-card-subtitle">${lesson.subtitle}</div>
                    </div>
                    <div class="lesson-card-meta">
                        <span class="lesson-card-time">${lesson.minutes} min</span>
                        <span class="lesson-card-steps">${stepCount} steps</span>
                    </div>
                `;
                card.addEventListener('click', () => startLesson(lesson.id));
                lessonsDiv.appendChild(card);
            });

            phaseDiv.appendChild(lessonsDiv);
            container.appendChild(phaseDiv);
        });
    }

    // ---- Start a Lesson ----
    function startLesson(lessonId) {
        const lesson = getLessonById(lessonId);
        if (!lesson || !lesson.steps || lesson.steps.length === 0) {
            // No content yet — fall back to regular viz
            NeuroViz.navigateTo(lesson.vizId);
            return;
        }

        currentLesson = lesson;
        currentStepIdx = progress[lessonId]?.lastStep || 0;
        if (currentStepIdx >= lesson.steps.length) currentStepIdx = 0;
        courseMode = true;

        // Navigate to the visualization
        NeuroViz.navigateTo(lesson.vizId);

        // Show lesson panel floating over canvas (viz-panel stays visible with controls)
        const lessonPanel = document.getElementById('lesson-panel');
        lessonPanel.classList.add('active');
        lessonPanel.classList.remove('minimized');

        // Make sure the viz-panel is open and showing controls tab
        const vizPanel = document.getElementById('viz-panel');
        vizPanel.classList.remove('collapsed');
        document.getElementById('toggle-panel').classList.add('active');
        // Switch to controls tab
        document.querySelectorAll('.panel-tab').forEach(t => t.classList.toggle('active', t.dataset.tab === 'controls'));
        document.querySelectorAll('.panel-content').forEach(c => c.classList.remove('active'));
        const controlsPanel = document.getElementById('panel-controls');
        if (controlsPanel) controlsPanel.classList.add('active');

        // Set header info
        document.getElementById('lesson-phase-badge').textContent = `Phase ${lesson.phase}: ${lesson.phaseTitle}`;
        document.getElementById('lesson-phase-badge').style.background = `${lesson.phaseColor}20`;
        document.getElementById('lesson-phase-badge').style.color = lesson.phaseColor;
        document.getElementById('lesson-title').textContent = lesson.title;
        document.getElementById('lesson-subtitle').textContent = lesson.subtitle;

        // Build dots
        const dotsContainer = document.getElementById('lesson-dots');
        dotsContainer.innerHTML = '';
        lesson.steps.forEach((_, i) => {
            const dot = document.createElement('div');
            dot.className = 'lesson-dot';
            dot.addEventListener('click', () => goToStep(i));
            dotsContainer.appendChild(dot);
        });

        document.getElementById('lesson-step-total').textContent = lesson.steps.length;

        // Override back button to go to course roadmap
        const backBtn = document.getElementById('back-btn');
        backBtn.onclick = () => exitLesson();

        renderStep();
    }

    function renderStep() {
        if (!currentLesson) return;
        const step = currentLesson.steps[currentStepIdx];
        if (!step) return;

        // Update step number
        document.getElementById('lesson-step-num').textContent = currentStepIdx + 1;
        const minimizedStep = document.getElementById('lesson-minimized-step');
        if (minimizedStep) minimizedStep.textContent = `Step ${currentStepIdx + 1}/${currentLesson.steps.length}`;

        // Update dots
        document.querySelectorAll('#lesson-dots .lesson-dot').forEach((dot, i) => {
            dot.classList.toggle('completed', i < currentStepIdx);
            dot.classList.toggle('active', i === currentStepIdx);
        });

        // Title
        document.getElementById('lesson-step-title').textContent = step.title || '';

        // Content
        const contentEl = document.getElementById('lesson-step-content');
        contentEl.innerHTML = step.content || '';

        // Interaction hint
        const interactEl = document.getElementById('lesson-step-interact');
        if (step.interact) {
            interactEl.classList.add('visible');
            interactEl.innerHTML = `
                <div class="lesson-step-interact-label">Try it</div>
                <div class="lesson-step-interact-text">${step.interact}</div>
            `;
        } else {
            interactEl.classList.remove('visible');
        }

        // Math
        const mathEl = document.getElementById('lesson-step-math');
        if (step.math) {
            mathEl.classList.add('visible');
            mathEl.innerHTML = '';
            if (typeof step.math === 'string') {
                const block = document.createElement('div');
                block.className = 'math-block';
                try {
                    katex.render(step.math, block, { displayMode: true, throwOnError: false });
                } catch (e) {
                    block.textContent = step.math;
                }
                mathEl.appendChild(block);
            } else if (Array.isArray(step.math)) {
                step.math.forEach(m => {
                    const block = document.createElement('div');
                    block.className = 'math-block';
                    if (m.label) {
                        const label = document.createElement('div');
                        label.className = 'math-block-title';
                        label.textContent = m.label;
                        block.appendChild(label);
                    }
                    const mathDiv = document.createElement('div');
                    try {
                        katex.render(m.tex, mathDiv, { displayMode: true, throwOnError: false });
                    } catch (e) {
                        mathDiv.textContent = m.tex;
                    }
                    block.appendChild(mathDiv);
                    if (m.note) {
                        const note = document.createElement('div');
                        note.className = 'math-explanation';
                        note.innerHTML = m.note;
                        block.appendChild(note);
                    }
                    mathEl.appendChild(block);
                });
            }
        } else {
            mathEl.classList.remove('visible');
        }

        // Update nav buttons
        const prevBtn = document.getElementById('lesson-prev');
        const nextBtn = document.getElementById('lesson-next');

        prevBtn.style.visibility = currentStepIdx === 0 ? 'hidden' : 'visible';

        if (currentStepIdx === currentLesson.steps.length - 1) {
            nextBtn.textContent = 'Complete Lesson';
            nextBtn.className = 'ctrl-btn complete';
        } else {
            nextBtn.textContent = 'Next';
            nextBtn.className = 'ctrl-btn primary';
        }

        // Save progress
        progress[currentLesson.id] = progress[currentLesson.id] || {};
        progress[currentLesson.id].lastStep = currentStepIdx;
        saveProgress();

        // Scroll lesson body to top
        document.getElementById('lesson-body').scrollTop = 0;
    }

    function goToStep(idx) {
        currentStepIdx = Math.max(0, Math.min(idx, (currentLesson?.steps?.length || 1) - 1));
        renderStep();
    }

    function nextStep() {
        if (!currentLesson) return;
        if (currentStepIdx < currentLesson.steps.length - 1) {
            currentStepIdx++;
            renderStep();
        } else {
            completeLesson();
        }
    }

    function prevStep() {
        if (currentStepIdx > 0) {
            currentStepIdx--;
            renderStep();
        }
    }

    function completeLesson() {
        if (!currentLesson) return;
        progress[currentLesson.id] = { completed: true, lastStep: 0, completedAt: Date.now() };
        saveProgress();

        const next = getNextLesson(currentLesson.id);
        if (next && next.steps && next.steps.length > 0) {
            // Auto-advance to next lesson
            startLesson(next.id);
        } else {
            exitLesson();
        }
    }

    function exitLesson() {
        courseMode = false;
        currentLesson = null;

        // Hide lesson panel
        const lessonPanel = document.getElementById('lesson-panel');
        lessonPanel.classList.remove('active');
        lessonPanel.classList.remove('minimized');

        // Restore back button
        document.getElementById('back-btn').onclick = null;

        // Go to course page
        showCoursePage();
    }

    function saveProgress() {
        localStorage.setItem('nv-course-progress', JSON.stringify(progress));
    }

    // ---- Page Navigation ----
    function showCoursePage() {
        // Destroy current viz if any
        NeuroViz.navigateHome();

        document.getElementById('home-page').classList.remove('active');
        document.getElementById('viz-page').classList.remove('active');
        document.getElementById('viz-page').style.display = 'none';
        document.getElementById('course-page').classList.add('active');

        renderRoadmap();
    }

    function showExplorePage() {
        document.getElementById('course-page').classList.remove('active');
        document.getElementById('home-page').classList.add('active');
        document.getElementById('home-categories').style.display = '';
    }

    // ---- Initialize ----
    function initCourse() {
        // "Start Learning" button on home page
        const startBtn = document.getElementById('start-course-btn');
        if (startBtn) startBtn.addEventListener('click', showCoursePage);

        // "Explore Freely" button on home page
        const exploreBtn = document.getElementById('explore-btn');
        if (exploreBtn) exploreBtn.addEventListener('click', showExplorePage);

        // Course back button
        const courseBackBtn = document.getElementById('course-back-btn');
        if (courseBackBtn) courseBackBtn.addEventListener('click', () => {
            document.getElementById('course-page').classList.remove('active');
            document.getElementById('home-page').classList.add('active');
            document.getElementById('home-categories').style.display = 'none';
        });

        // Lesson nav buttons
        const prevBtn = document.getElementById('lesson-prev');
        const nextBtn = document.getElementById('lesson-next');
        if (prevBtn) prevBtn.addEventListener('click', prevStep);
        if (nextBtn) nextBtn.addEventListener('click', nextStep);

        // Minimize/expand lesson panel
        const collapseBtn = document.getElementById('lesson-collapse-btn');
        const minimizedBar = document.getElementById('lesson-minimized');
        if (collapseBtn) {
            collapseBtn.addEventListener('click', () => {
                const panel = document.getElementById('lesson-panel');
                panel.classList.toggle('minimized');
            });
        }
        if (minimizedBar) {
            minimizedBar.addEventListener('click', () => {
                const panel = document.getElementById('lesson-panel');
                panel.classList.remove('minimized');
            });
        }
    }

    // Expose to NeuroViz
    const originalInit = NeuroViz.init;
    NeuroViz.init = function () {
        originalInit.call(NeuroViz);
        initCourse();
    };

    NeuroViz.course = {
        addLessons,
        showCoursePage,
        startLesson,
        getAllLessons,
        curriculum,
        progress
    };

    // =========================================================================
    // LESSON CONTENT — Phase 1: Foundations
    // =========================================================================

    addLessons({
        'L01': [ // Activation Functions
            {
                title: 'Welcome: What Are Activation Functions?',
                content: `<p>Imagine you're building a brain out of math. Each "neuron" in a neural network takes in numbers, multiplies them by weights, adds them up, and then... what?</p>
                <p>If we just output the sum, we have a <strong>linear function</strong>. No matter how many layers you stack, the whole network collapses into a single linear transformation. That's like trying to draw a curve using only a ruler — you can't.</p>
                <p><strong>Activation functions</strong> are the secret sauce. They introduce nonlinearity — the ability to bend, curve, and model complex patterns. Without them, neural networks would be no more powerful than simple linear regression.</p>`,
            },
            {
                title: 'The Sigmoid: The Original Activation',
                content: `<p>The <strong>sigmoid function</strong> squashes any input into a range between 0 and 1. Think of it as a "confidence meter" — very negative inputs get close to 0 (not confident), very positive inputs get close to 1 (very confident).</p>
                <p>It was the go-to activation for decades because it mimics biological neurons (which either fire or don't). But it has a critical flaw we'll discover shortly...</p>`,
                interact: `In the visualization, toggle <strong>Sigmoid</strong> on (make sure other functions are off). Hover your mouse across the plot and watch how the output smoothly transitions from 0 to 1. Notice how at x = 0, the output is exactly 0.5.`,
                math: [
                    { label: 'Sigmoid', tex: '\\sigma(x) = \\frac{1}{1 + e^{-x}}', note: 'Output range: (0, 1). At x=0, output = 0.5.' }
                ]
            },
            {
                title: 'The Vanishing Gradient Problem',
                content: `<p>Here's sigmoid's fatal flaw: look at its derivative (slope). For very large or very small inputs, the curve is almost flat — the derivative is nearly <strong>zero</strong>.</p>
                <p>Why does this matter? During training, the network uses derivatives to learn. If derivatives are near zero, the network stops learning — this is the <strong>vanishing gradient problem</strong>. In deep networks (many layers), this makes early layers essentially untrainable.</p>`,
                interact: `Toggle on <strong>Show Derivatives</strong>. See how the sigmoid derivative (dashed line) peaks at only 0.25 at x=0, and rapidly drops to near-zero for |x| > 4. Now imagine multiplying many of these tiny numbers together across layers...`,
                math: [
                    { label: 'Sigmoid Derivative', tex: "\\sigma'(x) = \\sigma(x) \\cdot (1 - \\sigma(x))", note: 'Maximum value is 0.25. In a 10-layer network, gradients shrink by ~0.25^10 = 0.000001.' }
                ]
            },
            {
                title: 'ReLU: The Game Changer',
                content: `<p><strong>ReLU</strong> (Rectified Linear Unit) changed everything. It's brutally simple: if the input is positive, pass it through unchanged. If negative, output zero.</p>
                <p>This simplicity is its strength. The derivative is either 0 or 1 — no vanishing gradients for positive inputs! ReLU is also incredibly fast to compute. It's the default activation in most modern networks.</p>
                <p>But ReLU has its own problem: <strong>dying neurons</strong>. If a neuron's input is always negative, it always outputs zero and its gradient is always zero. It's permanently dead.</p>`,
                interact: `Toggle on <strong>ReLU</strong> alongside Sigmoid. See the dramatic difference — ReLU has a constant slope of 1 for positive inputs (no vanishing!). Notice the sharp corner at x=0 where it's not differentiable (in practice, we just say the derivative is 0 or 1 there).`,
                math: [
                    { label: 'ReLU', tex: '\\text{ReLU}(x) = \\max(0, x)', note: 'Derivative: 1 if x > 0, else 0. Dead simple.' }
                ]
            },
            {
                title: 'Modern Activations: GELU and Swish',
                content: `<p>Researchers kept improving. <strong>GELU</strong> (Gaussian Error Linear Unit) is used in GPT and BERT transformers. <strong>Swish</strong> (also called SiLU) is used in many vision models.</p>
                <p>Both are smooth approximations of ReLU. Unlike ReLU's hard cutoff at zero, they allow a small amount of negative values through. This avoids dead neurons while maintaining the benefits of ReLU.</p>
                <p>The key insight: they're not just thresholding — they're <em>gating</em>. The input modulates itself, creating a soft on/off switch.</p>`,
                interact: `Toggle on <strong>GELU</strong> and <strong>Swish</strong>. Compare them to ReLU. Notice how they dip slightly below zero for small negative inputs, then follow ReLU for positive inputs. These smooth curves mean smoother gradients during training.`,
                math: [
                    { label: 'GELU', tex: '\\text{GELU}(x) = x \\cdot \\Phi(x) \\approx 0.5x\\left(1 + \\tanh\\left[\\sqrt{\\frac{2}{\\pi}}(x + 0.044715x^3)\\right]\\right)', note: 'Used in GPT, BERT, and most modern transformers.' },
                    { label: 'Swish', tex: '\\text{Swish}(x) = x \\cdot \\sigma(x) = \\frac{x}{1 + e^{-x}}', note: 'The input gates itself through a sigmoid. Used in EfficientNet, YOLOv5.' }
                ]
            },
            {
                title: 'Comparing All Activations',
                content: `<p>Let's see the full picture. Each activation function makes a different tradeoff:</p>
                <p><strong>Sigmoid/Tanh</strong>: Smooth, bounded, but vanishing gradients. Used in gates (like LSTM) where you need 0-1 range.</p>
                <p><strong>ReLU</strong>: Fast, no vanishing gradients for positives, but dying neurons. Default choice for hidden layers.</p>
                <p><strong>GELU/Swish</strong>: Smooth, no dying neurons, slightly more expensive to compute. State-of-the-art for transformers and modern architectures.</p>`,
                interact: `Toggle ALL functions on. Use the input slider (x value) and watch the bar chart at the bottom showing every function's output for that x. Notice how they all agree for large positive x, but diverge significantly for negative x.`,
            },
            {
                title: 'Why Nonlinearity Matters — The Big Picture',
                content: `<p>Here's the fundamental insight: <strong>without activation functions, a neural network of any depth is equivalent to a single linear layer</strong>. This is because composing linear functions gives you another linear function.</p>
                <p>With nonlinear activations, even a 2-layer network can approximate <em>any</em> continuous function (the Universal Approximation Theorem). The activation function is what gives neural networks their power.</p>
                <p>Every time you use ChatGPT, look at an AI-generated image, or get a recommendation on Netflix — activation functions are firing billions of times per second, bending straight lines into the complex patterns that make AI work.</p>
                <p><strong>Key takeaway</strong>: Activation functions = nonlinearity = the ability to learn complex patterns. Modern networks use GELU (transformers) or ReLU (everything else) as defaults.</p>`,
            }
        ],

        'L02': [ // Loss Functions
            {
                title: 'Welcome: How Machines Measure Mistakes',
                content: `<p>When you're learning to throw darts, you need to see <em>where</em> your dart landed relative to the bullseye. The further away, the worse your throw, and you adjust accordingly.</p>
                <p><strong>Loss functions</strong> (also called cost functions or objective functions) are how neural networks measure their mistakes. The loss is a single number that says "how wrong am I?" — and the entire goal of training is to make this number as small as possible.</p>
                <p>Different problems need different loss functions. Predicting a house price (regression) needs a different measure of "wrong" than classifying a cat vs dog (classification).</p>`,
            },
            {
                title: 'MSE: Mean Squared Error',
                content: `<p><strong>MSE</strong> is the most intuitive loss for regression (predicting numbers). For each prediction, compute the error (prediction minus actual), square it, and average across all predictions.</p>
                <p>Why square the error? Two reasons: (1) it makes all errors positive (so negative and positive errors don't cancel), and (2) it punishes large errors much more than small ones. An error of 10 is penalized 100x more than an error of 1.</p>`,
                interact: `In the visualization, look at the regression losses view. Move the error slider and watch how MSE grows quadratically — the curve bends steeply upward for large errors. Compare it to MAE (the straight line).`,
                math: [
                    { label: 'Mean Squared Error', tex: 'L_{MSE} = \\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2', note: 'y = true value, ŷ = prediction. Squaring makes large errors dominant.' }
                ]
            },
            {
                title: 'Cross-Entropy: The Classification Loss',
                content: `<p>For classification (cat vs dog, spam vs not spam), we don't predict numbers — we predict <strong>probabilities</strong>. The model outputs "80% chance this is a cat."</p>
                <p><strong>Cross-entropy</strong> measures how far your predicted probability distribution is from the true distribution. If the true label is "cat" and you predict 99% cat, the loss is tiny. But if you predict only 1% cat, the loss is enormous.</p>
                <p>This is the loss function behind virtually every classification model in deep learning, from image classifiers to language models like GPT.</p>`,
                interact: `Switch to the Binary Cross-Entropy view. Move the predicted probability slider. When y=1 (true label is positive), notice how the loss shoots to infinity as your prediction approaches 0. This severely punishes confident wrong predictions.`,
                math: [
                    { label: 'Binary Cross-Entropy', tex: 'L_{BCE} = -[y \\log(\\hat{y}) + (1-y)\\log(1-\\hat{y})]', note: 'When y=1, loss = -log(ŷ). When y=0, loss = -log(1-ŷ). Confident wrong answers get infinite loss.' }
                ]
            },
            {
                title: 'Multi-Class Cross-Entropy',
                content: `<p>Most real problems have more than two classes. Image classification might have 1,000 categories. GPT predicts the next word from 50,000+ tokens.</p>
                <p>Multi-class cross-entropy extends the binary version. The model outputs a probability for each class (using softmax to ensure they sum to 1), and we penalize based on the probability assigned to the correct class.</p>
                <p>If the correct class is "cat" and the model gives 90% to cat — low loss. If it gives 5% to cat and 95% to dog — very high loss.</p>`,
                interact: `Switch to the Multi-Class view. You'll see a bar chart of predicted probabilities for 4 classes. Try adjusting the bars. The loss is lowest when all probability mass is on the correct class (shown in the target row).`,
                math: [
                    { label: 'Cross-Entropy (multi-class)', tex: 'L_{CE} = -\\sum_{c=1}^{C} y_c \\log(\\hat{y}_c)', note: 'In practice, only the correct class contributes (y_c = 1 for correct class, 0 for others), so L = -log(ŷ_correct).' }
                ]
            },
            {
                title: 'The Loss Landscape',
                content: `<p>Here's where it gets beautiful. The loss function creates a <strong>landscape</strong> — a surface where every point represents a different set of model parameters, and the height is the loss value.</p>
                <p>Training a neural network means navigating this landscape, trying to find the lowest valley (minimum loss). Gradient descent (next lesson!) is how we walk downhill.</p>
                <p>The shape of the loss landscape depends on the loss function. MSE creates smooth, bowl-shaped landscapes. Cross-entropy creates steeper, more dramatic cliffs around wrong predictions.</p>`,
                interact: `If available, look at the Loss Landscape view. You can see the contour plot of MSE for a simple linear model. Each point is a different (slope, intercept) pair. The minimum is the bright spot at the center.`,
            },
            {
                title: 'Choosing the Right Loss',
                content: `<p>The loss function you choose shapes everything about how your model learns:</p>
                <p><strong>Regression</strong> (predicting numbers): MSE is the default. Use MAE or Huber Loss if you have outliers.</p>
                <p><strong>Classification</strong> (predicting categories): Cross-entropy is almost always the answer.</p>
                <p><strong>Generation</strong> (creating data): GANs use adversarial losses, diffusion models use simplified MSE between predicted and actual noise.</p>
                <p><strong>Key takeaway</strong>: The loss function defines what "success" means for your model. Everything in training — gradient descent, backpropagation, optimization — exists to minimize this single number.</p>`,
            }
        ],

        'L03': [ // Gradient Descent
            {
                title: 'Welcome: Finding the Bottom of the Hill',
                content: `<p>Imagine you're blindfolded on a hilly landscape and need to find the lowest valley. What would you do? Feel the slope under your feet and step downhill. Repeat until you can't go any lower.</p>
                <p>That's <strong>gradient descent</strong> — the algorithm behind virtually all of modern AI. It's how neural networks learn: start with random parameters, compute how to adjust them to reduce the loss, take a step, repeat.</p>
                <p>The "gradient" tells you the direction of steepest ascent. We go the <em>opposite</em> direction to descend.</p>`,
                interact: `You'll see a colorful contour plot showing a loss surface. The contour lines connect points of equal loss. Darker blue = lower loss = better. Click anywhere on the surface to place a starting point and watch the optimizers race to the minimum!`,
            },
            {
                title: 'The Learning Rate: Step Size Matters',
                content: `<p>The <strong>learning rate</strong> controls how big each step is. It's the single most important hyperparameter in deep learning.</p>
                <p><strong>Too small</strong>: You'll eventually get there, but it takes forever. Like taking baby steps across a football field.</p>
                <p><strong>Too large</strong>: You'll overshoot the minimum and bounce around wildly. Like trying to park a car by slamming the gas.</p>
                <p><strong>Just right</strong>: Smooth, efficient convergence to the minimum.</p>`,
                interact: `Adjust the <strong>Learning Rate</strong> slider. Set it very low (0.001) and watch the optimizer crawl. Then crank it up (0.5+) and watch it bounce and possibly diverge. Find the sweet spot where it converges smoothly.`,
                math: [
                    { label: 'SGD Update Rule', tex: '\\theta_{t+1} = \\theta_t - \\eta \\nabla L(\\theta_t)', note: 'θ = parameters, η = learning rate, ∇L = gradient of the loss. We subtract because we want to go DOWNHILL.' }
                ]
            },
            {
                title: 'Momentum: Building Up Speed',
                content: `<p>Plain gradient descent can be slow, especially in ravines (long, narrow valleys) where it zig-zags back and forth. <strong>Momentum</strong> fixes this by adding "velocity" — like a ball rolling downhill that builds up speed.</p>
                <p>Instead of just using the current gradient, momentum keeps a running average of past gradients. If the gradient consistently points in one direction, momentum accelerates. If it oscillates, momentum dampens the oscillations.</p>`,
                interact: `Toggle <strong>Show All Optimizers</strong> on and watch SGD (no momentum) versus Momentum. In ravine-shaped loss surfaces, SGD zig-zags while Momentum rolls smoothly. Click the <strong>Saddle Point</strong> loss function to see momentum power through a flat region.`,
                math: [
                    { label: 'Momentum', tex: 'v_t = \\beta v_{t-1} + \\nabla L(\\theta_t) \\quad\\quad \\theta_{t+1} = \\theta_t - \\eta v_t', note: 'β is typically 0.9. v accumulates gradient history, smoothing the path.' }
                ]
            },
            {
                title: 'Adam: The Modern Standard',
                content: `<p><strong>Adam</strong> (Adaptive Moment Estimation) is the default optimizer in most deep learning today. It combines momentum with per-parameter learning rates.</p>
                <p>The key insight: different parameters may need different step sizes. Adam tracks both the first moment (mean) and second moment (variance) of gradients for each parameter, then normalizes the update. Parameters with consistently large gradients get smaller steps; parameters with small, noisy gradients get larger steps.</p>`,
                interact: `Watch the Adam trail compared to SGD, Momentum, and RMSprop. Adam typically finds a good path quickly, adapting to the landscape shape. Try different loss functions — Adam performs consistently well across all of them.`,
                math: [
                    { label: 'Adam', tex: 'm_t = \\beta_1 m_{t-1} + (1-\\beta_1)g_t \\quad\\quad v_t = \\beta_2 v_{t-1} + (1-\\beta_2)g_t^2', note: 'm = first moment (mean), v = second moment (variance), g = gradient.' },
                    { label: 'Adam Update', tex: '\\theta_{t+1} = \\theta_t - \\frac{\\eta}{\\sqrt{\\hat{v}_t} + \\epsilon} \\hat{m}_t', note: 'The hat (^) denotes bias correction: m̂ = m/(1-β₁ᵗ). Default: β₁=0.9, β₂=0.999, ε=10⁻⁸.' }
                ]
            },
            {
                title: 'Local Minima and Saddle Points',
                content: `<p>The loss landscape of a neural network isn't a simple bowl — it's a complex, high-dimensional surface with many local minima, saddle points, and plateaus.</p>
                <p><strong>Local minimum</strong>: A valley that isn't the deepest one. Simple gradient descent can get stuck here.</p>
                <p><strong>Saddle point</strong>: A point that's a minimum in some directions but a maximum in others (like a horse saddle). In high dimensions, these are far more common than local minima and can trap SGD.</p>
                <p>Good news: momentum and Adam can escape many local minima and power through saddle points.</p>`,
                interact: `Select the <strong>Himmelblau</strong> function (it has multiple minima) or <strong>Saddle Point</strong>. Click different starting positions and watch which minimum each optimizer finds. Notice how Adam and Momentum handle saddle points better than plain SGD.`,
            },
            {
                title: 'The Big Picture',
                content: `<p>Gradient descent is the engine that powers all of AI learning. Every time a model trains:</p>
                <p>1. <strong>Forward pass</strong>: run data through the network to get a prediction</p>
                <p>2. <strong>Compute loss</strong>: measure how wrong the prediction is (previous lesson!)</p>
                <p>3. <strong>Backward pass</strong>: compute gradients via backpropagation (next lesson!)</p>
                <p>4. <strong>Update</strong>: adjust parameters using gradient descent</p>
                <p>This loop runs millions of times during training. When you hear "training a model," this is what's happening.</p>
                <p><strong>Key takeaway</strong>: Gradient descent finds the minimum of the loss function by repeatedly stepping in the direction opposite to the gradient. Adam is the modern default optimizer.</p>`,
            }
        ],

        'L04': [ // Backpropagation
            {
                title: 'Welcome: The Algorithm That Enabled Deep Learning',
                content: `<p>We know neural networks need to minimize a loss function using gradient descent. But there's a critical question: <strong>how do we compute the gradients?</strong></p>
                <p>A neural network might have millions of parameters. Computing how each one affects the loss by trial-and-error would take forever. Backpropagation solves this — it computes ALL gradients in a single backward pass through the network.</p>
                <p>Backprop is the reason deep learning works. Without it, training networks deeper than 1-2 layers would be impractical.</p>`,
            },
            {
                title: 'The Computational Graph',
                content: `<p>Every neural network computation can be drawn as a <strong>computational graph</strong> — a diagram where each node is a math operation (add, multiply, sigmoid, etc.) and edges carry values.</p>
                <p>In the forward pass, data flows left to right through the graph, computing the final loss. In the backward pass, gradients flow right to left, computing how each parameter affects the loss.</p>`,
                interact: `Look at the computational graph in the visualization. The forward pass shows values flowing left to right (cyan pulses). Each node shows its computed value. This is identical to what happens when a network makes a prediction.`,
            },
            {
                title: 'The Chain Rule: The Heart of Backprop',
                content: `<p>Backpropagation is really just the <strong>chain rule</strong> from calculus, applied systematically. The chain rule says: if y depends on z, and z depends on x, then:</p>
                <p>The rate of change of y with respect to x = (rate of change of y with respect to z) × (rate of change of z with respect to x).</p>
                <p>In a neural network, the loss depends on the output, which depends on the hidden layers, which depend on the weights. The chain rule lets us multiply local gradients along any path from loss back to any weight.</p>`,
                interact: `Click on any node in the computational graph to see the chain rule applied. You'll see the full gradient path from the loss back to that node, with each local gradient factor highlighted in a different color.`,
                math: [
                    { label: 'Chain Rule', tex: '\\frac{\\partial L}{\\partial x} = \\frac{\\partial L}{\\partial y} \\cdot \\frac{\\partial y}{\\partial z} \\cdot \\frac{\\partial z}{\\partial x}', note: 'Each factor is a "local gradient" — easy to compute at each node. Multiply them all to get the full gradient.' }
                ]
            },
            {
                title: 'Backward Pass in Action',
                content: `<p>The backward pass walks through the graph in reverse order:</p>
                <p>1. Start at the loss node. Its gradient with respect to itself is 1.</p>
                <p>2. For each node (going right to left), multiply the incoming gradient by the local gradient.</p>
                <p>3. Pass the result to all input nodes.</p>
                <p>The beauty is that each node only needs to know its own local derivative. The global gradient emerges automatically from the chain of local multiplications.</p>`,
                interact: `Watch the backward pass animation (magenta pulses flowing right to left). At each node, the incoming gradient is multiplied by the local gradient. Click any node to see the exact computation happening.`,
                math: [
                    { label: 'Weight Gradient', tex: '\\frac{\\partial L}{\\partial w} = \\frac{\\partial L}{\\partial \\hat{y}} \\cdot \\frac{\\partial \\hat{y}}{\\partial z} \\cdot \\frac{\\partial z}{\\partial w}', note: 'Each factor is computed locally at each node. This gives us ∂L/∂w — exactly what gradient descent needs!' }
                ]
            },
            {
                title: 'Vanishing and Exploding Gradients',
                content: `<p>Remember the vanishing gradient problem from activation functions? Here's where it actually happens. When we multiply many gradients together (one per layer), the product can shrink to zero or grow to infinity.</p>
                <p><strong>Vanishing</strong>: sigmoid derivatives (max 0.25) multiplied across many layers → gradients shrink exponentially → early layers can't learn.</p>
                <p><strong>Exploding</strong>: large weight gradients multiplied across many layers → gradients grow exponentially → training becomes unstable.</p>`,
                interact: `Switch to the <strong>Vanishing Gradient</strong> view. Increase the network depth. With Sigmoid activation, watch the gradient bars shrink exponentially at each layer. Switch to ReLU and see how the gradients stay healthy.`,
            },
            {
                title: 'The Complete Training Loop',
                content: `<p>Now you understand the full picture of how neural networks learn:</p>
                <p>1. <strong>Forward pass</strong>: input flows through the network → prediction → loss (this lesson: computational graph)</p>
                <p>2. <strong>Backward pass</strong>: gradients flow backward through the graph via the chain rule (this lesson: backpropagation)</p>
                <p>3. <strong>Parameter update</strong>: gradient descent adjusts weights using the computed gradients (previous lesson)</p>
                <p>This loop repeats thousands to millions of times. Each iteration, the loss decreases slightly, and the network becomes better at its task.</p>
                <p><strong>Key takeaway</strong>: Backpropagation efficiently computes gradients for all parameters in a single backward pass using the chain rule. Combined with gradient descent, it enables training of deep neural networks.</p>`,
            }
        ],

        'L05': [ // Perceptron
            {
                title: 'Welcome: The Simplest Neural Network',
                content: `<p>Meet the <strong>perceptron</strong> — the simplest possible neural network. It's just a single neuron: it takes in numbers, multiplies each by a weight, adds them up with a bias, and produces an output.</p>
                <p>Invented in 1958 by Frank Rosenblatt, the perceptron was inspired by biological neurons. Despite its simplicity, it can solve an important class of problems: it can draw a straight line to separate two groups of data points.</p>
                <p>The perceptron is your entry point to understanding everything in neural networks. Every deep learning model is made of neurons that work exactly like this.</p>`,
            },
            {
                title: 'How the Perceptron Computes',
                content: `<p>The perceptron takes two inputs (x₁ and x₂), multiplies each by a weight (w₁ and w₂), adds a bias (b), and passes the result through an activation function:</p>
                <p>1. Compute the <strong>weighted sum</strong>: z = w₁·x₁ + w₂·x₂ + b</p>
                <p>2. Apply the <strong>activation function</strong>: output = σ(z)</p>
                <p>That's it! The weights control how much each input matters. The bias shifts the decision boundary. The activation function makes the decision nonlinear.</p>`,
                interact: `Look at the neuron in the visualization. The two inputs on the left connect through weighted edges to the central neuron. Adjust the <strong>w₁</strong> and <strong>w₂</strong> sliders and watch the decision boundary line move in the scatter plot. Adjust <strong>bias</strong> to shift it.`,
                math: [
                    { label: 'Perceptron', tex: 'z = w_1 x_1 + w_2 x_2 + b \\quad\\quad y = \\sigma(z)', note: 'z is the pre-activation (weighted sum). σ is the activation function (step, sigmoid, or tanh).' }
                ]
            },
            {
                title: 'The Decision Boundary',
                content: `<p>The perceptron draws a <strong>straight line</strong> through the data space. Everything on one side is classified as class 0, everything on the other side as class 1.</p>
                <p>The equation w₁·x₁ + w₂·x₂ + b = 0 defines this line. The weights determine the line's angle, and the bias determines its position. Moving the sliders literally rotates and shifts this decision boundary.</p>
                <p>This is why the perceptron is called a <strong>linear classifier</strong> — its decision boundary is always a straight line (or hyperplane in higher dimensions).</p>`,
                interact: `Add some data points by clicking on the visualization (left-click for class 0, right-click for class 1). Try to arrange them so a straight line can separate the two classes. Then adjust the weights to find the line that does it.`,
                math: [
                    { label: 'Decision Boundary', tex: 'w_1 x_1 + w_2 x_2 + b = 0 \\quad \\Rightarrow \\quad x_2 = -\\frac{w_1}{w_2}x_1 - \\frac{b}{w_2}', note: 'Slope = -w₁/w₂. Intercept = -b/w₂. Changing weights rotates; changing bias shifts.' }
                ]
            },
            {
                title: 'Training: Learning from Data',
                content: `<p>Instead of manually tweaking weights, the perceptron can <strong>learn</strong> them from data. The learning rule is simple:</p>
                <p>1. Show the perceptron a data point</p>
                <p>2. If it classifies correctly, do nothing</p>
                <p>3. If it's wrong, adjust the weights to nudge the boundary toward the correct answer</p>
                <p>After seeing enough examples, the perceptron finds weights that correctly separate the data (if a linear boundary exists).</p>`,
                interact: `Add some linearly separable data points, then click <strong>Train</strong> (play button). Watch the decision boundary rotate and shift as the perceptron learns. Each step, a data point is checked and weights are adjusted if needed.`,
                math: [
                    { label: 'Weight Update', tex: 'w_i \\leftarrow w_i + \\eta \\cdot (y_{true} - y_{pred}) \\cdot x_i', note: 'η = learning rate. If prediction matches truth, update is zero. If wrong, weights nudge toward correct answer.' }
                ]
            },
            {
                title: 'The XOR Problem: The Perceptron\'s Limit',
                content: `<p>In 1969, Minsky and Papert showed the perceptron has a fundamental limitation: it <strong>cannot solve the XOR problem</strong>.</p>
                <p>XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0. Try to draw a single straight line separating the 1s from the 0s — it's impossible!</p>
                <p>This discovery nearly killed neural network research for a decade. The solution? Stack multiple perceptrons into layers — the <strong>Multi-Layer Perceptron</strong>, our next lesson.</p>`,
                interact: `Select the <strong>XOR</strong> dataset. Try training the perceptron — it will never converge to 100% accuracy. No matter where the line goes, at least one point is on the wrong side. This motivated the invention of deeper networks.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p>The perceptron teaches you the core mechanics of every neuron in every neural network:</p>
                <p><strong>Weighted sum</strong>: inputs × weights + bias → pre-activation z</p>
                <p><strong>Activation</strong>: pass z through a nonlinear function → output</p>
                <p><strong>Decision boundary</strong>: weights define a linear boundary in input space</p>
                <p><strong>Learning</strong>: adjust weights to reduce classification errors</p>
                <p><strong>Limitation</strong>: a single perceptron can only learn linearly separable patterns</p>
                <p>Next up: we'll stack many perceptrons into a Multi-Layer Perceptron that CAN solve XOR — and much more.</p>`,
            }
        ],

        'L06': [ // MLP
            {
                title: 'Welcome: From One Neuron to Many',
                content: `<p>The perceptron could only draw straight lines. The <strong>Multi-Layer Perceptron (MLP)</strong> stacks multiple layers of neurons, enabling it to learn complex, nonlinear decision boundaries.</p>
                <p>An MLP has an input layer, one or more hidden layers, and an output layer. Each neuron in one layer connects to every neuron in the next — this is called a "fully connected" or "dense" architecture.</p>
                <p>The Universal Approximation Theorem proves that even a single hidden layer with enough neurons can approximate <em>any</em> continuous function. In practice, deeper networks (more layers) are more parameter-efficient.</p>`,
            },
            {
                title: 'What the Visualization Shows',
                content: `<p>The visualization has three key areas:</p>
                <p><strong>Left</strong>: The network diagram. Circles are neurons, lines are connections (weights). You can see data flowing through the network.</p>
                <p><strong>Center</strong>: The 2D decision boundary. Colored regions show what the network would predict for each point in space. Data points are overlaid.</p>
                <p><strong>Bottom-right</strong>: Loss curve showing how the error decreases over training.</p>
                <p>When you hit Train, the network learns to classify the data by adjusting its weights to carve out the right decision boundary.</p>`,
                interact: `Select the <strong>Spiral</strong> dataset and click Play to train. Watch the decision boundary evolve from random to complex curves that separate the spiral arms. This is something a single perceptron could NEVER do — it requires the combined power of many neurons.`,
            },
            {
                title: 'Forward Propagation',
                content: `<p>Data flows through the network layer by layer. At each neuron:</p>
                <p>1. Multiply inputs by weights and sum them up</p>
                <p>2. Add the bias</p>
                <p>3. Apply the activation function</p>
                <p>4. Pass the result to the next layer</p>
                <p>Each layer transforms the data, creating increasingly abstract representations. The first layer might detect simple features; deeper layers combine these into complex patterns.</p>`,
                interact: `Click any <strong>neuron</strong> in the network diagram to see its activation value, bias, and pre-activation sum in a tooltip. Click any <strong>connection</strong> to see its weight. Watch the cyan forward-pass pulses flow through the network.`,
                math: [
                    { label: 'Layer Computation', tex: 'h^{(l)} = \\sigma\\left(W^{(l)} h^{(l-1)} + b^{(l)}\\right)', note: 'h⁽ˡ⁾ = activations at layer l, W = weight matrix, b = bias vector, σ = activation function.' }
                ]
            },
            {
                title: 'Backpropagation in the MLP',
                content: `<p>During training, after each forward pass, the network runs backpropagation to compute gradients, then updates all weights via gradient descent.</p>
                <p>The magenta backward-pass pulses show gradients flowing in reverse. The gradient at each weight tells us: "if I increase this weight slightly, how does the loss change?" Weights with large gradients get larger updates.</p>`,
                interact: `While training is running, watch for the magenta backward pulses. Click connections to see both the weight value AND the gradient. Large gradients (bigger numbers) mean that connection is very influential for the current prediction.`,
                math: [
                    { label: 'Weight Update', tex: 'W^{(l)} \\leftarrow W^{(l)} - \\eta \\cdot \\frac{\\partial L}{\\partial W^{(l)}}', note: 'Each weight is adjusted by the learning rate × its gradient. This happens for ALL weights simultaneously.' }
                ]
            },
            {
                title: 'Architecture Matters',
                content: `<p>The number of layers and neurons per layer dramatically affects what the network can learn:</p>
                <p><strong>More neurons per layer</strong>: The network can model more complex boundaries within each layer. Like having more crayons to draw with.</p>
                <p><strong>More layers (deeper)</strong>: The network builds hierarchical representations — combining simple features into complex ones. Each layer adds another "level of abstraction."</p>
                <p><strong>Too many neurons</strong>: The network might memorize the training data instead of learning the pattern (overfitting).</p>`,
                interact: `Try changing the <strong>Hidden Layer 1</strong> and <strong>Hidden Layer 2</strong> sliders. Start with just 2 neurons in one layer — the boundary is crude. Increase to 8-16 neurons and watch it become smooth and precise. Add a second hidden layer to see even more complex boundaries.`,
            },
            {
                title: 'Datasets and Activation Functions',
                content: `<p>Different datasets require different levels of complexity:</p>
                <p><strong>Linear</strong>: A single neuron suffices (the perceptron could do this).</p>
                <p><strong>XOR</strong>: Needs at least one hidden layer. This is the problem that stumped the perceptron!</p>
                <p><strong>Circles/Moons</strong>: Need a few neurons to create curved boundaries.</p>
                <p><strong>Spiral</strong>: The hardest — requires deep networks or many neurons to untangle.</p>
                <p>The activation function also matters. ReLU trains fastest. Sigmoid can suffer from vanishing gradients in deeper networks.</p>`,
                interact: `Try each <strong>dataset</strong> and see how many neurons/layers you need. Then switch the <strong>activation function</strong> between ReLU, Sigmoid, and Tanh. Notice how ReLU creates sharp, angular boundaries while sigmoid creates smoother curves.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p>The MLP is the foundation of deep learning:</p>
                <p><strong>Architecture</strong>: Stacked layers of neurons, each fully connected to the next.</p>
                <p><strong>Power</strong>: Can approximate any continuous function (Universal Approximation Theorem).</p>
                <p><strong>Training</strong>: Forward pass → loss → backward pass → update weights. Repeat millions of times.</p>
                <p><strong>Decision boundaries</strong>: More neurons/layers = more complex boundaries.</p>
                <p>But MLPs treat all inputs the same — they don't understand spatial structure (images) or sequential structure (language). That's why we need specialized architectures: CNNs for images, RNNs/Transformers for sequences. Those come next!</p>`,
            }
        ],

        'L07': [ // KNN
            {
                title: 'Welcome: The Simplest ML Algorithm',
                content: `<p><strong>K-Nearest Neighbors</strong> is beautifully simple: to classify a new point, look at the K closest points in your training data and take a vote. If most of your K neighbors are cats, you're probably a cat too.</p>
                <p>KNN has no training phase at all — it just memorizes the data and makes decisions at prediction time. This makes it a <strong>"lazy learner"</strong> (it does no work until asked a question).</p>
                <p>Despite its simplicity, KNN can model arbitrarily complex decision boundaries. It's a great baseline for any classification problem.</p>`,
            },
            {
                title: 'How K Changes Everything',
                content: `<p>The value of <strong>K</strong> controls the tradeoff between sensitivity and stability:</p>
                <p><strong>K = 1</strong>: Each point classifies as its single nearest neighbor. The boundary is jagged and sensitive to noise (overfitting).</p>
                <p><strong>K = large</strong>: The boundary smooths out — more neighbors means more averaging. But too large and you lose local patterns (underfitting).</p>
                <p>There's no single "right" K — it depends on your data. Odd values of K avoid ties in binary classification.</p>`,
                interact: `Adjust the <strong>K</strong> slider from 1 to 15. Watch the decision boundary: at K=1 it's hyper-detailed (every point creates its own zone). At K=15 it becomes very smooth. Find the K where the boundary captures the data pattern without being too noisy.`,
            },
            {
                title: 'Distance Metrics',
                content: `<p>KNN depends entirely on the concept of "distance." Different distance metrics change the shape of neighborhoods:</p>
                <p><strong>Euclidean</strong>: Straight-line distance. Neighborhoods are circles. Most common choice.</p>
                <p><strong>Manhattan</strong>: Sum of absolute differences along each axis. Neighborhoods are diamonds. Works well for grid-like data.</p>
                <p><strong>Chebyshev</strong>: Maximum difference along any axis. Neighborhoods are squares. Good for chess-like problems.</p>`,
                interact: `Switch the <strong>Distance Metric</strong> and hover over points to see the K nearest neighbors highlighted. Notice how the neighborhood shape changes: circle for Euclidean, diamond for Manhattan, square for Chebyshev. This changes which points are "nearest" and thus the decision boundary.`,
                math: [
                    { label: 'Euclidean', tex: 'd(p,q) = \\sqrt{\\sum_i (p_i - q_i)^2}', note: 'Straight-line distance. Default choice.' },
                    { label: 'Manhattan', tex: 'd(p,q) = \\sum_i |p_i - q_i|', note: 'Distance along grid lines.' }
                ]
            },
            {
                title: 'Strengths and Limitations',
                content: `<p><strong>Strengths</strong>: No training needed, can model any decision boundary, easy to understand.</p>
                <p><strong>Limitations</strong>: Slow at prediction time (must compare to ALL training points), suffers from the "curse of dimensionality" (distances become meaningless in very high dimensions), memory-intensive (stores all data).</p>
                <p>In practice, KNN is great for small datasets and as a baseline. For large-scale problems, neural networks or tree-based methods are more efficient.</p>`,
                interact: `Try different datasets (blobs, moons, spiral). Notice how KNN handles each one — it can learn any shape because it makes purely local decisions. But with the spiral, you'll need more data points for clean boundaries.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>KNN</strong>: Classify by majority vote of K nearest neighbors.</p>
                <p><strong>K</strong>: Low K = complex boundary (risk of overfitting), High K = smooth boundary (risk of underfitting).</p>
                <p><strong>Distance</strong>: The metric defines "nearest" — Euclidean is the default, but choice matters.</p>
                <p><strong>Trade-off</strong>: No training cost, but high prediction cost. Good baseline, not scalable to huge datasets.</p>`,
            }
        ],

        'L08': [ // K-Means
            {
                title: 'Welcome: Finding Hidden Groups',
                content: `<p>KNN needed labeled data — someone had to tell it the classes. But what if you have unlabeled data and want to discover natural groups?</p>
                <p><strong>K-Means</strong> is an <em>unsupervised</em> learning algorithm. It finds K clusters in your data without any labels. You specify how many groups (K), and the algorithm figures out where they are.</p>
                <p>K-Means is used everywhere: customer segmentation, image compression, gene expression analysis, document grouping, and more.</p>`,
            },
            {
                title: 'The Algorithm Step by Step',
                content: `<p>K-Means alternates between two steps:</p>
                <p><strong>Assignment</strong>: Each data point is assigned to the nearest centroid (cluster center). Think of it as each point choosing its closest "leader."</p>
                <p><strong>Update</strong>: Each centroid moves to the mean (average) of all points assigned to it. The leader moves to the center of its group.</p>
                <p>These two steps repeat until the centroids stop moving (convergence). It's guaranteed to converge, though not necessarily to the best solution.</p>`,
                interact: `Click <strong>Step</strong> to advance one iteration at a time. Watch: first the points get colored by nearest centroid (assignment), then the centroids glide to new positions (update). The animation shows lines from points to their centroids during assignment.`,
                math: [
                    { label: 'Assignment', tex: 'c_i = \\arg\\min_k \\| x_i - \\mu_k \\|^2', note: 'Each point x_i is assigned to the centroid μ_k that it is closest to.' },
                    { label: 'Update', tex: '\\mu_k = \\frac{1}{|C_k|} \\sum_{x_i \\in C_k} x_i', note: 'Each centroid moves to the mean of its assigned points.' }
                ]
            },
            {
                title: 'Initialization Matters',
                content: `<p>Where you place the initial centroids dramatically affects the final result. Bad initialization can lead to poor clusters.</p>
                <p><strong>K-Means++</strong> is a smart initialization strategy: place the first centroid randomly, then place each subsequent centroid far from existing ones. This spreads them out and almost always gives better results.</p>`,
                interact: `Try <strong>Reset</strong> and train multiple times with "Random" initialization — you'll get different results each time. Then switch to <strong>K-Means++</strong> initialization and notice more consistent, better results. You can also drag centroids manually to see how initial placement affects convergence.`,
            },
            {
                title: 'Choosing K: The Elbow Method',
                content: `<p>How do you choose K? The <strong>elbow method</strong>: run K-Means for K = 1, 2, 3, ... and plot the total within-cluster distance (inertia). As K increases, inertia decreases. Look for the "elbow" — the point where adding more clusters gives diminishing returns.</p>`,
                interact: `Look at the elbow chart. The current K is highlighted. Try different K values — when K matches the natural number of groups, you'll see a clear elbow in the curve.`,
                math: [
                    { label: 'Inertia (objective)', tex: 'J = \\sum_{k=1}^{K} \\sum_{x_i \\in C_k} \\| x_i - \\mu_k \\|^2', note: 'Total squared distance from each point to its centroid. K-Means minimizes this.' }
                ]
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>K-Means</strong>: Find K clusters by alternating assignment and update steps.</p>
                <p><strong>Unsupervised</strong>: No labels needed — discovers structure in data.</p>
                <p><strong>Initialization</strong>: Use K-Means++ for reliable results.</p>
                <p><strong>Choosing K</strong>: Use the elbow method or domain knowledge.</p>
                <p><strong>Limitation</strong>: Only finds convex (blob-shaped) clusters. For complex shapes, consider DBSCAN or spectral clustering.</p>`,
            }
        ],

        'L09': [ // PCA
            {
                title: 'Welcome: Reducing Dimensions',
                content: `<p>Real-world data often has hundreds or thousands of features (dimensions). Visualizing or processing high-dimensional data is hard. <strong>PCA</strong> (Principal Component Analysis) finds the most important directions in your data and projects it onto fewer dimensions.</p>
                <p>Think of it like taking a photo of a 3D object — you're projecting 3D into 2D, keeping as much visual information as possible. PCA finds the best "camera angle."</p>`,
            },
            {
                title: 'Principal Components = Directions of Maximum Variance',
                content: `<p>PCA finds the directions along which your data varies the most. The first principal component (PC1) is the direction of maximum spread. The second (PC2) is perpendicular to PC1 and captures the next-most variance.</p>
                <p>By keeping only the top few PCs, you capture most of the data's structure while dramatically reducing dimensions.</p>`,
                interact: `In the 2D view, look at the arrows overlaid on the data. The <strong>cyan arrow (PC1)</strong> points in the direction of maximum variance. The <strong>magenta arrow (PC2)</strong> is perpendicular. Try dragging data points to change the data's shape and watch the arrows update.`,
                math: [
                    { label: 'Projection', tex: 'Z = X \\cdot W', note: 'X = data matrix, W = matrix of eigenvectors (principal components), Z = projected data.' }
                ]
            },
            {
                title: 'Variance Explained',
                content: `<p>Each principal component explains a percentage of the total variance. If PC1 explains 90% and PC2 explains 8%, you can discard all other dimensions and keep 98% of the information.</p>
                <p>The scree plot shows this: tall bars mean important dimensions, short bars mean dimensions you can safely discard.</p>`,
                interact: `Look at the <strong>Scree plot</strong> showing explained variance per component. The cumulative curve shows total variance captured. In many real datasets, 2-3 components capture 90%+ of the variance.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>PCA</strong>: Finds the directions of maximum variance and projects data onto them.</p>
                <p><strong>Dimensionality reduction</strong>: Keep the top K components to compress data while preserving structure.</p>
                <p><strong>Applications</strong>: Visualization, noise reduction, compression, preprocessing for ML.</p>
                <p><strong>Limitation</strong>: Only captures linear relationships. For nonlinear data, use t-SNE or UMAP.</p>`,
            }
        ],

        'L10': [ // SVM
            {
                title: 'Welcome: The Best Possible Line',
                content: `<p>The perceptron finds <em>a</em> line that separates two classes. But there are many possible lines. The <strong>Support Vector Machine (SVM)</strong> finds the <em>best</em> one — the line with the maximum margin (largest gap) between the classes.</p>
                <p>Intuitively: if you have to draw a boundary between cats and dogs, you want it as far from both groups as possible. That gives you the best chance of classifying new, unseen data correctly.</p>`,
            },
            {
                title: 'The Margin and Support Vectors',
                content: `<p>The <strong>margin</strong> is the distance from the decision boundary to the nearest data points. SVM maximizes this margin.</p>
                <p>The data points closest to the boundary — the ones defining the margin — are called <strong>support vectors</strong>. They're the most important points; all other points could be removed without changing the boundary.</p>`,
                interact: `Look at the visualization: the solid line is the decision boundary, dashed lines mark the margin. Points with glowing halos are support vectors. Try <strong>dragging a support vector</strong> — the boundary adjusts. Drag a non-support-vector point — nothing changes!`,
                math: [
                    { label: 'SVM Objective', tex: '\\min_{w,b} \\frac{1}{2}\\|w\\|^2 \\quad \\text{s.t.} \\quad y_i(w \\cdot x_i + b) \\geq 1', note: 'Minimize ||w||² (maximize margin) subject to all points being on the correct side with margin ≥ 1.' }
                ]
            },
            {
                title: 'The Kernel Trick: Going Nonlinear',
                content: `<p>What if data isn't linearly separable? The <strong>kernel trick</strong> maps data into a higher-dimensional space where a linear separator exists.</p>
                <p>Example: two concentric circles can't be separated by a line in 2D. But if you add a third dimension (say, x² + y²), the circles separate into two planes. SVM finds the linear boundary in this high-dimensional space, which corresponds to a curved boundary in the original space.</p>`,
                interact: `Switch the kernel from <strong>Linear</strong> to <strong>RBF</strong> or <strong>Polynomial</strong>. The decision boundary becomes curved. Select the <strong>Circles</strong> dataset to see a case where the linear kernel fails but RBF succeeds beautifully.`,
                math: [
                    { label: 'RBF Kernel', tex: 'K(x_i, x_j) = \\exp\\left(-\\gamma \\|x_i - x_j\\|^2\\right)', note: 'Maps to infinite dimensions! γ controls the radius of influence of each point.' }
                ]
            },
            {
                title: 'The C Parameter: Soft Margins',
                content: `<p><strong>C</strong> controls the tradeoff between margin size and classification errors:</p>
                <p><strong>Large C</strong>: Strict — tries to classify every point correctly, even if the margin is narrow.</p>
                <p><strong>Small C</strong>: Relaxed — allows some misclassifications to get a wider margin.</p>
                <p>In noisy real-world data, a smaller C (softer margin) usually generalizes better.</p>`,
                interact: `Adjust the <strong>C</strong> slider. At C=100, the boundary twists to capture every point (overfitting). At C=0.1, some points may be misclassified but the margin is wide and smooth.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>SVM</strong>: Find the maximum-margin decision boundary.</p>
                <p><strong>Support vectors</strong>: Only the closest points to the boundary matter.</p>
                <p><strong>Kernel trick</strong>: Transform data to higher dimensions for nonlinear classification.</p>
                <p><strong>C parameter</strong>: Tradeoff between accuracy and margin width.</p>
                <p>SVMs were the dominant ML method before deep learning. They're still excellent for small datasets and high-dimensional problems (like text classification).</p>`,
            }
        ],

        'L11': [ // Decision Tree
            {
                title: 'Welcome: Learning to Ask Questions',
                content: `<p>A <strong>decision tree</strong> is exactly what it sounds like: a flowchart of yes/no questions that leads to a decision. "Is x₁ > 0.5? Yes → Is x₂ > 0.3? No → Class 0."</p>
                <p>What's remarkable is that the tree <em>learns</em> which questions to ask from data. It finds the best feature and threshold to split on at each step, building a tree that classifies the training data.</p>
                <p>Decision trees are one of the most interpretable ML models — you can literally trace the logic path for any prediction.</p>`,
            },
            {
                title: 'How Trees Split',
                content: `<p>At each node, the tree asks: "Which feature and threshold gives the best split?" It measures "best" using <strong>impurity</strong>:</p>
                <p><strong>Gini impurity</strong>: How likely are you to misclassify a random sample? Lower is better. A pure node (all one class) has Gini = 0.</p>
                <p><strong>Entropy</strong>: How much "surprise" is in the distribution? Also lower is better. A pure node has entropy = 0.</p>
                <p>The tree picks the split that reduces impurity the most — this is called <strong>information gain</strong>.</p>`,
                interact: `Click <strong>Train</strong> and watch the tree grow. Each split appears as a line in the feature space (left view) and a node in the tree (right view). Click any <strong>tree node</strong> to see the info gain calculation — how much the split reduced impurity.`,
                math: [
                    { label: 'Gini Impurity', tex: 'Gini = 1 - \\sum_{c=1}^{C} p_c^2', note: 'p_c = proportion of class c. Pure node: Gini = 0. Max impurity: Gini = 0.5 (binary).' },
                    { label: 'Information Gain', tex: 'IG = H(parent) - \\sum \\frac{|child|}{|parent|} H(child)', note: 'H = impurity (Gini or Entropy). The split that maximizes IG is chosen.' }
                ]
            },
            {
                title: 'Overfitting and Pruning',
                content: `<p>A deep tree can perfectly classify training data by creating one leaf per data point. But this memorizes noise and generalizes poorly — <strong>overfitting</strong>.</p>
                <p>We control this with <strong>max depth</strong> and <strong>min samples split</strong>. These "prune" the tree, keeping it simple enough to generalize.</p>`,
                interact: `Adjust <strong>Max Depth</strong> from 1 to 10. At depth 1, you get a single split (underfitting). At depth 10, the tree perfectly fits the data but the boundaries are overly complex. Find the sweet spot around 3-5 where the boundary captures the pattern without being noisy.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>Decision Trees</strong>: Recursive splitting based on feature thresholds.</p>
                <p><strong>Splitting criteria</strong>: Gini impurity or entropy — pick the most informative split.</p>
                <p><strong>Interpretable</strong>: You can trace every decision. Great for explainable AI.</p>
                <p><strong>Overfitting</strong>: Deep trees overfit; use max depth or min samples to control.</p>
                <p>In practice, trees are rarely used alone. <strong>Random Forests</strong> and <strong>Gradient Boosted Trees</strong> (XGBoost) combine many trees for much better performance. These are the go-to models for tabular data.</p>`,
            }
        ],

        'L12': [ // Conv Ops
            {
                title: 'Welcome: How Computers See',
                content: `<p>Before we understand Convolutional Neural Networks, we need to understand <strong>convolution</strong> — the mathematical operation they're built on.</p>
                <p>Convolution slides a small grid of numbers (called a <strong>kernel</strong> or filter) across an image. At each position, it multiplies the kernel with the underlying pixels and sums the results. This produces a new image highlighting specific features.</p>
                <p>This is the same operation used in Instagram filters, Photoshop effects, and every CNN.</p>`,
            },
            {
                title: 'Edge Detection',
                content: `<p>The most important thing convolution does is <strong>detect edges</strong>. An edge is where the image transitions from light to dark (or vice versa).</p>
                <p>The Sobel X kernel detects vertical edges (horizontal changes). Sobel Y detects horizontal edges (vertical changes). Together, they find all edges in an image.</p>
                <p>This is exactly what the first layer of a CNN learns to do — but it discovers the best kernels automatically through training!</p>`,
                interact: `Select the <strong>Sobel X</strong> preset and click Play. Watch the kernel slide across the image, computing each output pixel. Vertical edges light up bright. Switch to <strong>Sobel Y</strong> to see horizontal edges.`,
                math: [
                    { label: '2D Convolution', tex: '(I * K)[i,j] = \\sum_{m}\\sum_{n} I[i+m, j+n] \\cdot K[m,n]', note: 'For each output pixel, multiply the kernel K with the corresponding image patch and sum.' }
                ]
            },
            {
                title: 'Other Filters',
                content: `<p><strong>Gaussian Blur</strong>: Averages neighboring pixels, creating a smooth/blurry image. Used to reduce noise before edge detection.</p>
                <p><strong>Sharpen</strong>: Enhances edges and details by amplifying differences between neighboring pixels.</p>
                <p><strong>Emboss</strong>: Creates a 3D-like relief effect by emphasizing directional gradients.</p>
                <p>Each kernel is just a small grid of numbers. Different numbers = different effects.</p>`,
                interact: `Try each preset kernel: Gaussian Blur, Sharpen, Emboss, Laplacian. For each, watch the before/after. You can also click cells in the kernel grid to edit values and create your own custom filters!`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>Convolution</strong>: Slide a kernel across an image, multiply and sum at each position.</p>
                <p><strong>Kernels</strong>: Small grids of numbers. Different kernels detect different features.</p>
                <p><strong>Edge detection</strong>: The most fundamental vision operation — built on convolution.</p>
                <p>Next up: CNNs, where the network LEARNS the best kernels from data, stacking many layers to build a complete vision system.</p>`,
            }
        ],

        'L13': [ // CNN
            {
                title: 'Welcome: Neural Networks That See',
                content: `<p>A <strong>Convolutional Neural Network</strong> applies the convolution operation we just learned — but with kernels that are learned from data, not hand-designed.</p>
                <p>CNNs stack multiple convolution layers. Early layers detect simple features (edges, textures). Deeper layers combine these into complex features (eyes, wheels, text). The final layers make decisions based on these features.</p>
                <p>CNNs power image classification, object detection, face recognition, medical imaging, self-driving cars, and more.</p>`,
            },
            {
                title: 'The Convolution Layer',
                content: `<p>Each convolution layer has multiple kernels (filters), each producing a <strong>feature map</strong>. One kernel might detect vertical edges, another horizontal edges, another corners.</p>
                <p>The key insight: the same kernel is applied to every position in the image. This is called <strong>weight sharing</strong> — a vertical edge detector works the same way everywhere in the image. This dramatically reduces the number of parameters compared to fully-connected layers.</p>`,
                interact: `Watch the animated convolution: the kernel (glowing grid) slides across the input image, producing the feature map one cell at a time. Click on any cell in the feature map to highlight its <strong>receptive field</strong> — the input region it "sees."`,
                math: [
                    { label: 'Feature Map', tex: 'F_{k}[i,j] = \\text{ReLU}\\left(\\sum_{m,n} I[i+m, j+n] \\cdot K_k[m,n] + b_k\\right)', note: 'K_k = the k-th learnable kernel. Each kernel produces one feature map. ReLU adds nonlinearity.' }
                ]
            },
            {
                title: 'Pooling: Making It Robust',
                content: `<p><strong>Pooling</strong> (usually max pooling) reduces the spatial size of feature maps. It takes the maximum value from each 2×2 region, halving the width and height.</p>
                <p>This serves two purposes: (1) reduces computation for subsequent layers, and (2) adds <strong>translation invariance</strong> — the network recognizes features regardless of their exact position. A cat is a cat whether it's in the top-left or bottom-right of the image.</p>`,
                interact: `Watch the pooling operation highlight which values survive (the maximums). The feature map shrinks by half. This is why CNNs can process large images efficiently — pooling progressively reduces the spatial dimensions.`,
                math: [
                    { label: 'Max Pooling', tex: 'P[i,j] = \\max_{(m,n) \\in R_{ij}} F[m,n]', note: 'R_{ij} is a small region (typically 2×2). Only the maximum value survives.' }
                ]
            },
            {
                title: 'The Full CNN Pipeline',
                content: `<p>A typical CNN: Input → Conv + ReLU → Pool → Conv + ReLU → Pool → ... → Flatten → Dense → Output</p>
                <p>Each Conv+Pool stage extracts increasingly abstract features at decreasing spatial resolution. The final dense (MLP) layers combine all features to make the classification decision.</p>`,
                interact: `Click <strong>Run Full Pipeline</strong> to see data flow through Conv1 → Pool → Conv2 → Pool. Watch how the feature maps change at each stage — early stages show edges, later stages show more abstract patterns.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>CNN</strong>: Learned convolution kernels stacked in layers.</p>
                <p><strong>Feature hierarchy</strong>: Edges → textures → parts → objects.</p>
                <p><strong>Weight sharing</strong>: Same kernel everywhere = fewer parameters + translation invariance.</p>
                <p><strong>Pooling</strong>: Reduces spatial size and adds robustness to position.</p>
                <p>CNNs revolutionized computer vision in 2012 (AlexNet) and remain the backbone of most vision systems today, though Vision Transformers are catching up.</p>`,
            }
        ],

        'L14': [ // RNN / LSTM
            {
                title: 'Welcome: Networks with Memory',
                content: `<p>MLPs and CNNs process fixed-size inputs. But what about <strong>sequences</strong> — text, speech, music, stock prices, DNA? These have variable length and the order matters.</p>
                <p><strong>Recurrent Neural Networks (RNNs)</strong> solve this by adding a "memory" — a hidden state that gets updated at each time step. The network processes sequences one element at a time, carrying information forward through the hidden state.</p>`,
            },
            {
                title: 'The RNN: Processing Sequences',
                content: `<p>At each time step, the RNN takes two inputs: the current element (x_t) and the previous hidden state (h_{t-1}). It combines them to produce a new hidden state (h_t) and an output.</p>
                <p>The hidden state is the network's memory — it encodes everything the network has seen so far. This is how RNNs handle variable-length sequences.</p>`,
                interact: `In the <strong>Unrolled</strong> view, see the RNN unwound across time steps. Each column is a time step. Watch the animated pulses flow left-to-right — the hidden state (horizontal connections) carries information across time.`,
                math: [
                    { label: 'RNN', tex: 'h_t = \\tanh(W_h h_{t-1} + W_x x_t + b)', note: 'h_t = hidden state at time t. The same weights (W_h, W_x) are used at every time step.' }
                ]
            },
            {
                title: 'The LSTM: Solving Long-Term Memory',
                content: `<p>Basic RNNs struggle with long sequences due to vanishing gradients — information from early time steps fades away. The <strong>LSTM</strong> (Long Short-Term Memory) solves this with a brilliant gate mechanism.</p>
                <p>The LSTM has a <strong>cell state</strong> — a highway running through time that can carry information unchanged. Three gates control what gets added, removed, or read from this highway:</p>
                <p>1. <strong>Forget gate</strong>: What to erase from memory</p>
                <p>2. <strong>Input gate</strong>: What new information to store</p>
                <p>3. <strong>Output gate</strong>: What to output from memory</p>`,
                interact: `Switch to the <strong>Cell Detail</strong> view and select <strong>LSTM</strong>. See the three gates (colored circles) controlling the flow of information. Click any gate to see its equation and current values. Watch how the cell state (top highway) flows mostly unmodified.`,
                math: [
                    { label: 'Forget Gate', tex: 'f_t = \\sigma(W_f [h_{t-1}, x_t] + b_f)', note: 'Sigmoid output: 0 = forget completely, 1 = remember completely.' },
                    { label: 'Cell State Update', tex: 'C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t', note: 'Old memory × forget gate + new info × input gate. The ⊙ means element-wise multiplication.' }
                ]
            },
            {
                title: 'Gradient Flow Comparison',
                content: `<p>The LSTM's cell state acts as a gradient highway during backpropagation. Gradients can flow backwards through time without vanishing, because the cell state is only modified by addition (not multiplication by small numbers).</p>
                <p>This is why LSTMs can learn dependencies across hundreds of time steps, while basic RNNs fail beyond ~10-20 steps.</p>`,
                interact: `Switch to the <strong>Gradient</strong> view. Compare RNN vs LSTM gradient magnitude across time steps. For RNNs, the gradient bars shrink rapidly (vanishing). For LSTMs, they remain strong — the gates protect the gradient flow.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>RNN</strong>: Processes sequences with a hidden state. Same weights at every step.</p>
                <p><strong>Vanishing gradients</strong>: Basic RNNs lose long-range information.</p>
                <p><strong>LSTM</strong>: Cell state + gates enable long-term memory.</p>
                <p><strong>GRU</strong>: Simplified version of LSTM with 2 gates instead of 3.</p>
                <p>While LSTMs dominated NLP for years, they've been largely replaced by <strong>Transformers</strong> (next lesson!) which process entire sequences in parallel and handle long-range dependencies even better.</p>`,
            }
        ],

        'L15': [ // Transformer
            {
                title: 'Welcome: Attention Is All You Need',
                content: `<p>The <strong>Transformer</strong> is the architecture behind GPT, BERT, ChatGPT, Stable Diffusion, and virtually all modern AI. Published in 2017 ("Attention Is All You Need"), it replaced RNNs by processing entire sequences in parallel using a mechanism called <strong>self-attention</strong>.</p>
                <p>Instead of processing words one by one (like RNNs), the Transformer lets every word "look at" every other word simultaneously. This parallel processing is much faster and captures long-range dependencies better.</p>`,
            },
            {
                title: 'Self-Attention: Every Word Looks at Every Other',
                content: `<p>Self-attention answers: "To understand word X, which other words in the sentence should I pay attention to?"</p>
                <p>For "The cat sat on the mat", when processing "sat", the model might attend strongly to "cat" (the subject) and weakly to "the" (less relevant).</p>
                <p>Each word is transformed into three vectors: <strong>Query</strong> (what I'm looking for), <strong>Key</strong> (what I contain), and <strong>Value</strong> (what I offer). Attention is computed by matching Queries against Keys, then using the scores to weight the Values.</p>`,
                interact: `In the <strong>Attention</strong> view, see the NxN attention matrix. Each row shows which tokens a given token attends to (brighter = more attention). Click any cell to see the exact Q·K computation and softmax scores. The arched lines above the tokens show attention connections.`,
                math: [
                    { label: 'Attention', tex: '\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right) V', note: 'Q·K^T computes similarity scores. Divide by √d_k for stable gradients. Softmax normalizes to probabilities. Multiply by V to get the output.' }
                ]
            },
            {
                title: 'Multi-Head Attention',
                content: `<p>A single attention head captures one type of relationship. But language has many types of relationships — syntactic, semantic, positional, etc.</p>
                <p><strong>Multi-head attention</strong> runs multiple attention operations in parallel, each with its own Q, K, V projections. Different heads learn different relationship types. Their outputs are concatenated and projected to the final result.</p>`,
                interact: `Switch between attention heads using the <strong>Head</strong> selector. Notice how different heads capture different patterns. One head might focus on adjacent words, another on the subject-verb relationship, another on punctuation patterns. This diversity is key to the Transformer's power.`,
                math: [
                    { label: 'Multi-Head', tex: '\\text{MultiHead}(Q,K,V) = \\text{Concat}(\\text{head}_1, ..., \\text{head}_h) W^O', note: 'Each head_i = Attention(QW_i^Q, KW_i^K, VW_i^V). h is typically 8-16 heads.' }
                ]
            },
            {
                title: 'Positional Encoding',
                content: `<p>Since the Transformer processes all tokens in parallel (no sequential order like RNNs), it needs to be told about position explicitly. <strong>Positional encoding</strong> adds unique position information to each token embedding.</p>
                <p>The original Transformer uses sinusoidal functions at different frequencies — like a unique "fingerprint" for each position.</p>`,
                interact: `Switch to the <strong>Positional</strong> view. See the sinusoidal waves of different frequencies — each position gets a unique combination of sin/cos values. The heatmap shows how each position is encoded differently.`,
                math: [
                    { label: 'Positional Encoding', tex: 'PE_{(pos, 2i)} = \\sin\\left(\\frac{pos}{10000^{2i/d}}\\right) \\quad PE_{(pos, 2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/d}}\\right)', note: 'Even dimensions use sine, odd use cosine. Different frequencies for different dimensions.' }
                ]
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>Transformer</strong>: Processes sequences in parallel using self-attention.</p>
                <p><strong>Self-attention</strong>: QKV mechanism lets every token attend to every other token.</p>
                <p><strong>Multi-head</strong>: Multiple attention patterns capture different relationships.</p>
                <p><strong>Positional encoding</strong>: Injects position information since there's no sequential processing.</p>
                <p>The Transformer is the foundation of: GPT (generative text), BERT (text understanding), ViT (vision), Whisper (speech), DALL-E (image generation), and more. Understanding attention is understanding modern AI.</p>`,
            }
        ],

        'L16': [ // Autoencoder / VAE
            {
                title: 'Welcome: Learning to Compress and Generate',
                content: `<p><strong>Autoencoders</strong> learn to compress data into a compact representation and reconstruct it. The network has an hourglass shape: encoder (compress) → bottleneck (latent space) → decoder (reconstruct).</p>
                <p>The bottleneck forces the network to learn the most important features. A 28×28 image might be compressed to just 2-10 numbers that capture its essence.</p>
                <p>The <strong>VAE</strong> (Variational Autoencoder) adds probability, making the latent space smooth and enabling generation of new data.</p>`,
            },
            {
                title: 'The Latent Space',
                content: `<p>The <strong>latent space</strong> is the compressed representation. Each point in latent space corresponds to a possible data sample. Similar inputs map to nearby points.</p>
                <p>For a VAE trained on faces: one dimension might control hair color, another might control expression, another the face angle. You can generate new faces by picking any point in latent space!</p>`,
                interact: `Look at the <strong>Latent Space</strong> visualization. Points are colored by class. Click or drag in the latent space to decode different points — see what the decoder generates for each position. Walk between two points to see smooth interpolation.`,
            },
            {
                title: 'AE vs VAE',
                content: `<p><strong>Autoencoder</strong>: Learns deterministic mappings. The latent space may have "gaps" — points where no real data maps, producing garbage when decoded.</p>
                <p><strong>VAE</strong>: Encodes each input as a probability distribution (mean + variance), not a single point. The KL divergence loss encourages the latent space to be smooth and continuous. This means ANY point in latent space decodes to something reasonable.</p>`,
                interact: `Toggle between <strong>AE</strong> and <strong>VAE</strong> mode. In VAE mode, notice the ellipses showing the variance around each encoded point. The latent space is smoother — try clicking between clusters and see that VAE interpolates cleanly while AE may produce nonsense.`,
                math: [
                    { label: 'VAE Loss', tex: 'L = \\underbrace{\\|x - \\hat{x}\\|^2}_{\\text{reconstruction}} + \\underbrace{D_{KL}(q(z|x) \\| p(z))}_{\\text{regularization}}', note: 'Reconstruction loss + KL divergence. KL pushes the latent distribution toward a standard Gaussian.' }
                ]
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>Autoencoder</strong>: Compress → latent space → decompress. Learns efficient representations.</p>
                <p><strong>VAE</strong>: Adds probabilistic encoding + KL divergence for smooth, generative latent spaces.</p>
                <p><strong>Applications</strong>: Image generation, anomaly detection, data denoising, representation learning.</p>
                <p>VAEs were the first practical deep generative model, though they've been surpassed by GANs and diffusion models for image quality.</p>`,
            }
        ],

        'L17': [ // GAN
            {
                title: 'Welcome: The Art of Adversarial Training',
                content: `<p><strong>GANs</strong> (Generative Adversarial Networks) learn to generate realistic data through a clever game between two networks:</p>
                <p>The <strong>Generator</strong> creates fake data (like a forger painting copies).</p>
                <p>The <strong>Discriminator</strong> tries to tell real from fake (like an art expert detecting forgeries).</p>
                <p>As they compete, both improve. The generator creates increasingly realistic fakes, and the discriminator gets better at detecting them. Eventually, the generator produces data indistinguishable from real.</p>`,
            },
            {
                title: 'Watching the Competition',
                content: `<p>The visualization shows the GAN in 2D: real data points (cyan) represent the target distribution, and generated points (magenta) start random and gradually converge to match the real distribution.</p>
                <p>The background heatmap shows the discriminator's confidence — warm colors = "thinks this is real," cool colors = "thinks this is fake." A perfect generator would make the discriminator confused everywhere (50/50).</p>`,
                interact: `Click <strong>Play</strong> and watch the magenta (generated) points converge toward the cyan (real) points. The discriminator heatmap shifts as it learns. The loss curves show the adversarial back-and-forth: when D improves, G's loss rises, then G adapts and D's loss rises.`,
                math: [
                    { label: 'GAN Objective', tex: '\\min_G \\max_D \\; \\mathbb{E}_{x}[\\log D(x)] + \\mathbb{E}_{z}[\\log(1 - D(G(z)))]', note: 'D maximizes: correctly classify real (log D(x)) and fake (log(1-D(G(z)))). G minimizes: fool D into thinking fakes are real.' }
                ]
            },
            {
                title: 'Training Challenges',
                content: `<p>GAN training is notoriously unstable:</p>
                <p><strong>Mode collapse</strong>: The generator finds one type of output that fools the discriminator and produces only that (all generated faces look the same).</p>
                <p><strong>Training instability</strong>: If one network dominates, gradients vanish and the other can't learn.</p>
                <p>These challenges led to many GAN variants (WGAN, StyleGAN, etc.) and eventually to diffusion models which are more stable.</p>`,
                interact: `Try different target distributions. Some are easier for the GAN to learn (blobs) and some are harder (spiral, ring). Watch for mode collapse — the generated points might cluster in one area instead of covering the full distribution.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>GAN</strong>: Generator vs Discriminator in adversarial training.</p>
                <p><strong>Generator</strong>: Maps random noise to realistic data.</p>
                <p><strong>Discriminator</strong>: Classifies real vs fake.</p>
                <p><strong>Applications</strong>: Image synthesis (StyleGAN), super-resolution, style transfer, data augmentation.</p>
                <p>GANs produced the first truly photorealistic AI-generated images and are still used for specific tasks, though diffusion models now lead in quality.</p>`,
            }
        ],

        'L18': [ // Diffusion
            {
                title: 'Welcome: Creating by Destroying',
                content: `<p><strong>Diffusion models</strong> (DALL-E, Stable Diffusion, Midjourney) are the current state-of-the-art in generative AI. They learn to generate data by learning to <em>undo noise</em>.</p>
                <p>The idea is counterintuitive: take real data and gradually destroy it by adding noise until it's pure static. Then train a neural network to reverse this process — given noisy data, predict and remove the noise. To generate new data, start from pure noise and iteratively denoise.</p>`,
            },
            {
                title: 'The Forward Process: Adding Noise',
                content: `<p>The forward process is simple: at each timestep, add a small amount of Gaussian noise. After enough steps (typically 1000), the data becomes indistinguishable from pure noise.</p>
                <p>The amount of noise at each step follows a <strong>noise schedule</strong> (β_t). The schedule determines how quickly data becomes noise.</p>`,
                interact: `Use the <strong>step slider</strong> to scrub through the forward process. Watch the clean distribution (left) gradually dissolve into random noise (right). The noise schedule plot shows β_t increasing over time.`,
                math: [
                    { label: 'Forward Step', tex: 'q(x_t | x_{t-1}) = \\mathcal{N}(x_t; \\sqrt{1-\\beta_t} \\, x_{t-1}, \\, \\beta_t I)', note: 'At each step, slightly shrink the data and add noise. After many steps, x_T ≈ pure noise.' }
                ]
            },
            {
                title: 'The Reverse Process: Denoising',
                content: `<p>The magic: a neural network learns to predict the noise that was added at each step. Given noisy data x_t, it predicts ε (the noise), and we subtract it to get a slightly cleaner x_{t-1}.</p>
                <p>Starting from pure random noise, we apply this denoising step repeatedly. Structure gradually emerges from chaos — first vague blobs, then refined shapes, then detailed output.</p>`,
                interact: `Switch to <strong>Reverse</strong> direction and click Play. Watch the beautiful process of structure emerging from noise. The arrow field shows the predicted noise direction at each point. Notice how the model first finds the overall structure, then refines details.`,
                math: [
                    { label: 'Training Objective', tex: 'L = \\mathbb{E}_{t, x_0, \\epsilon}\\left[ \\| \\epsilon - \\epsilon_\\theta(x_t, t) \\|^2 \\right]', note: 'The network ε_θ predicts the noise ε that was added. Just MSE between predicted and actual noise!' }
                ]
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>Forward process</strong>: Gradually add noise until data → pure noise.</p>
                <p><strong>Reverse process</strong>: Learn to denoise, step by step.</p>
                <p><strong>Generation</strong>: Start from noise, iteratively denoise to create new data.</p>
                <p><strong>Training</strong>: Surprisingly simple — just predict the noise at each step (MSE loss).</p>
                <p>Diffusion models power DALL-E 3, Stable Diffusion, Midjourney, and Sora. Their stability and quality surpass GANs, making them the foundation of modern generative AI.</p>`,
            }
        ],

        'L19': [ // GNN
            {
                title: 'Welcome: Learning on Graphs',
                content: `<p>Not all data is images or text. <strong>Social networks, molecules, knowledge bases, citation networks, and transportation systems</strong> are naturally represented as <em>graphs</em> — nodes connected by edges.</p>
                <p><strong>Graph Neural Networks</strong> extend deep learning to graph-structured data. They learn by passing messages along edges, allowing each node to gather information from its neighbors.</p>`,
            },
            {
                title: 'Message Passing',
                content: `<p>GNNs work through <strong>message passing</strong>:</p>
                <p>1. Each node has a feature vector (what it knows about itself)</p>
                <p>2. Each node sends its features to its neighbors</p>
                <p>3. Each node aggregates the received messages (sum, mean, or max)</p>
                <p>4. Each node updates its features based on the aggregated messages</p>
                <p>After K rounds of message passing, each node's features encode information about its K-hop neighborhood.</p>`,
                interact: `Click <strong>Play</strong> and watch the message passing rounds. Colored pulses travel along edges (messages being sent). Nodes glow when receiving messages (aggregation). Feature bars below each node update after each round. Click a node to highlight its k-hop neighborhood.`,
                math: [
                    { label: 'GNN Update', tex: 'h_v^{(l+1)} = \\sigma\\left(W^{(l)} \\cdot \\text{AGG}\\left(\\{h_u^{(l)} : u \\in \\mathcal{N}(v)\\}\\right)\\right)', note: 'Aggregate neighbor features, transform with weights, apply activation. Repeat for multiple layers.' }
                ]
            },
            {
                title: 'Why Graphs Matter',
                content: `<p><strong>Drug discovery</strong>: Molecules are graphs (atoms = nodes, bonds = edges). GNNs predict drug properties.</p>
                <p><strong>Social networks</strong>: People are nodes, friendships are edges. GNNs recommend friends/content.</p>
                <p><strong>Knowledge graphs</strong>: Entities are nodes, relationships are edges. GNNs answer questions.</p>
                <p><strong>Traffic</strong>: Intersections are nodes, roads are edges. GNNs predict congestion.</p>`,
                interact: `Try dragging nodes to rearrange the graph. Add/remove edges. Change the aggregation function (Sum/Mean/Max) and see how it affects the results. More message passing rounds = larger receptive fields (each node sees further into the graph).`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>GNN</strong>: Learn on graph-structured data via message passing.</p>
                <p><strong>Message passing</strong>: Nodes gather and aggregate neighbor features over multiple rounds.</p>
                <p><strong>Receptive field</strong>: K rounds = K-hop neighborhood awareness.</p>
                <p><strong>Applications</strong>: Molecular property prediction, social networks, recommendation systems, knowledge graphs.</p>`,
            }
        ],

        'L20': [ // PINN
            {
                title: 'Welcome: Neural Networks Meet Physics',
                content: `<p>Most neural networks learn purely from data. But what if we know the laws of physics that govern our system? <strong>Physics-Informed Neural Networks (PINNs)</strong> embed physical laws directly into the training process.</p>
                <p>The idea: train a neural network to satisfy both the observed data AND the governing equations (PDEs). The physics acts as a powerful regularizer, enabling accurate predictions even with very little data.</p>`,
            },
            {
                title: 'The PINN Loss Function',
                content: `<p>A PINN's loss has two parts:</p>
                <p><strong>Data loss</strong>: How well does the network match observed measurements (boundary/initial conditions)?</p>
                <p><strong>Physics loss</strong>: When we plug the network's output into the PDE, how close is the residual to zero?</p>
                <p>The physics loss is evaluated at "collocation points" — random locations in the domain. No labeled data is needed at these points — just the physics equations!</p>`,
                interact: `Watch the training: the solution heatmap (center) evolves to match both the boundary conditions (edges) and the physics (PDE). The residual view shows the PDE residual being driven to zero. The loss curves show data loss and physics loss both converging.`,
                math: [
                    { label: 'PINN Loss', tex: 'L = \\underbrace{L_{data}}_{\\text{boundary conditions}} + \\lambda \\underbrace{L_{physics}}_{\\text{PDE residual}}', note: 'L_data = MSE at boundary points. L_physics = MSE of PDE residual at collocation points. λ balances the two.' },
                    { label: 'Heat Equation', tex: '\\frac{\\partial u}{\\partial t} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}', note: 'The PINN learns u(x,t) such that this equation is satisfied everywhere.' }
                ]
            },
            {
                title: 'Why PINNs Matter',
                content: `<p>PINNs shine when data is scarce but physics is known:</p>
                <p><strong>Fluid dynamics</strong>: Predict flow from sparse sensor measurements + Navier-Stokes equations.</p>
                <p><strong>Medical imaging</strong>: Reconstruct images from limited scans + physics of the imaging process.</p>
                <p><strong>Climate science</strong>: Combine weather observations + atmospheric physics for better forecasts.</p>`,
                interact: `Try different PDE types (Heat, Wave, Burgers). Adjust <strong>lambda</strong> to change the physics weight — high lambda means physics dominates, low lambda means data dominates. Watch how the solution quality changes.`,
            },
            {
                title: 'Key Takeaways',
                content: `<p><strong>PINN</strong>: Neural network + physics equations in the loss function.</p>
                <p><strong>Data + physics</strong>: Combines observations with governing PDEs.</p>
                <p><strong>Automatic differentiation</strong>: Computes PDE derivatives through the network effortlessly.</p>
                <p><strong>Impact</strong>: Enables scientific computing where data is scarce but physics is known.</p>
                <p>Congratulations! You've completed the entire NeuroViz learning path — from activation functions to cutting-edge PINNs. You now have a deep understanding of the major algorithms powering modern AI.</p>`,
            }
        ],
    });

})();
