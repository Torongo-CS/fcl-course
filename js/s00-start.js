COURSE.push({
id: 'start', title: 'Start here', sub: 'The big picture and how to use this course',
slides: [
String.raw`
<div class="hero">
<div>
<p class="sec-tag">A course from zero to research level</p>
<h1>Federated continual learning for medical imaging</h1>
<p class="lead">Many hospitals train one AI model together without sharing patient scans, and the model keeps learning as new scanners, new hospitals and new diseases appear, without forgetting what it already knew.</p>
<p>This course builds everything you need to read and write papers in this area: deep learning, CNNs, ResNet, U-Net, vision transformers, federated learning, personalization, security, continual learning, and their combination. Every section has pictures, live simulations, code explained line by line, a 20-question quiz and flashcards.</p>
<p><b>How to move:</b> use the Next and Back buttons, or the left and right arrow keys. Pick any section from the list.</p>
</div>
<svg class="fig" viewBox="0 0 520 400" role="img" aria-label="Four hospitals send model updates to a central server while new tasks arrive over time">
  <rect x="190" y="20" width="140" height="70" rx="14" class="bxf"/>
  <text x="260" y="50" text-anchor="middle" class="tf">Server</text>
  <text x="260" y="70" text-anchor="middle" class="tf" style="font-weight:400;font-size:12.5px">averages models</text>
  <g>
    <rect x="20" y="170" width="100" height="78" rx="10" class="bx"/><rect x="45" y="150" width="50" height="22" rx="4" class="bx"/>
    <text x="70" y="200" text-anchor="middle" class="tx">Hospital A</text><text x="70" y="222" text-anchor="middle" class="tm">chest X-ray</text>
    <rect x="145" y="210" width="100" height="78" rx="10" class="bx"/><rect x="170" y="190" width="50" height="22" rx="4" class="bx"/>
    <text x="195" y="240" text-anchor="middle" class="tx">Hospital B</text><text x="195" y="262" text-anchor="middle" class="tm">CT scans</text>
    <rect x="275" y="210" width="100" height="78" rx="10" class="bx"/><rect x="300" y="190" width="50" height="22" rx="4" class="bx"/>
    <text x="325" y="240" text-anchor="middle" class="tx">Hospital C</text><text x="325" y="262" text-anchor="middle" class="tm">MRI</text>
    <rect x="400" y="170" width="100" height="78" rx="10" class="bxa"/><rect x="425" y="150" width="50" height="22" rx="4" class="bxa"/>
    <text x="450" y="200" text-anchor="middle" class="tx">Hospital D</text><text x="450" y="222" text-anchor="middle" class="tm">joins later</text>
  </g>
  <path d="M75 148 L215 92" class="ln" marker-end="url(#ah)" marker-start="url(#ah)"/>
  <path d="M195 188 L245 94" class="ln" marker-end="url(#ah)" marker-start="url(#ah)"/>
  <path d="M325 188 L275 94" class="ln" marker-end="url(#ah)" marker-start="url(#ah)"/>
  <path d="M445 148 L305 92" class="la" marker-end="url(#aha)" marker-start="url(#aha)"/>
  <text x="120" y="118" class="tm">weights only,</text><text x="120" y="133" class="tm">never images</text>
  <line x1="30" y1="345" x2="490" y2="345" class="ln" marker-end="url(#ah)"/>
  <text x="490" y="372" text-anchor="end" class="tm">time</text>
  <circle cx="80" cy="345" r="7" class="bxf"/><text x="80" y="330" text-anchor="middle" class="tx">Task 1</text><text x="80" y="372" text-anchor="middle" class="tm">pneumonia</text>
  <circle cx="230" cy="345" r="7" class="bxf"/><text x="230" y="330" text-anchor="middle" class="tx">Task 2</text><text x="230" y="372" text-anchor="middle" class="tm">new disease</text>
  <circle cx="380" cy="345" r="7" class="bxf"/><text x="380" y="330" text-anchor="middle" class="tx">Task 3</text><text x="380" y="372" text-anchor="middle" class="tm">new scanner</text>
</svg>
</div>`,

String.raw`
<h2>Why this research area exists</h2>
<div class="two">
<div class="card"><h3>Problem 1: data cannot move</h3>
<p>Patient scans are protected by laws such as HIPAA in the USA and GDPR in Europe, and by hospital rules. Copying all scans to one place is often impossible. Yet one hospital alone rarely has enough data, especially for rare diseases.</p>
<p><b>Federated learning (FL)</b> answers this: send the model to the data, not the data to the model.</p></div>
<div class="card"><h3>Problem 2: data never stops changing</h3>
<p>Hospitals buy new scanners, change imaging protocols, see new diseases (COVID-19 in 2020 is the famous example) and new hospitals join. A model trained once slowly becomes outdated.</p>
<p><b>Continual learning (CL)</b> answers this: keep learning new things without forgetting old ones.</p></div>
</div>
<div class="key"><b>Put together:</b> Federated continual learning (FCL) = many sites + learning over time. The hard part: when a model learns new things it tends to <i>forget</i> old things, and in FL each hospital's update can also overwrite what other hospitals taught the model.</div>
<h3>A story we will reuse in the whole course</h3>
${flow([['2019','4 hospitals train a chest X-ray model for pneumonia'],['2020','COVID-19 appears: a new class must be added'],['2021','Hospital C installs a new X-ray machine: images look different'],['2022','Hospital D joins with only children patients'],['Goal','One model (or one per hospital) that handles all of it']])}
${ref('Rieke et al., "The future of digital health with federated learning", npj Digital Medicine 2020; Yoon et al., "Federated Continual Learning with Weighted Inter-client Transfer", ICML 2021; Lee & Lee, "Clinical applications of continual learning machine learning", Lancet Digital Health 2020.')}`,

String.raw`
<h2>The course map</h2>
<p class="lead">Each layer is built on the one before it. If a later section feels hard, step back one layer.</p>
${flow([['Foundations','sections 1 to 3: deep learning, CNNs, ResNet, U-Net, ViT'],['Federated learning','sections 4 to 8: algorithms, types, personalization, security, models and datasets'],['Continual learning','sections 9 and 10: forgetting, EWC, LwF, replay and more'],['Federated continual learning','section 11: the combination, methods and when to use what','f']])}
${flow([['Helper ideas','section 12: knowledge distillation, weak and self supervision, reinforcement learning','g'],['Coding lab','section 13: build a small FCL system on medical images','g'],['Research skills','section 14: read papers, design experiments, find your gap','g']])}
<h3>How each section is built</h3>
<ol class="steps">
<li><b>Idea in plain words</b>, with an everyday or hospital example.</li>
<li><b>A picture</b> or a live simulation you can play with.</li>
<li><b>The maths</b> the papers use, decoded symbol by symbol.</li>
<li><b>Code</b>: first the architecture, then the code, then each step explained.</li>
<li><b>Quiz</b> of about 20 questions, getting harder, with answers and reasons.</li>
<li><b>Flashcards</b> for spaced repetition.</li>
</ol>`,

String.raw`
<h2>What you should know before (and where to fill gaps)</h2>
<div class="three">
<div class="card"><h3>Linear algebra</h3><p>Vectors, matrices, matrix multiplication, dot product, norms like \(\|w\|_2\). Used everywhere: a layer is a matrix multiply.</p></div>
<div class="card"><h3>Calculus</h3><p>Derivative, partial derivative, gradient \(\nabla\), chain rule. Training is "follow the gradient downhill".</p></div>
<div class="card"><h3>Probability</h3><p>Distribution, expectation \(\mathbb{E}\), softmax, log-likelihood, KL divergence, Gaussian noise. Needed for losses, EWC and differential privacy.</p></div>
<div class="card"><h3>Python and PyTorch</h3><p>Lists, dicts, classes, loops; tensors, <code>nn.Module</code>, <code>DataLoader</code>, <code>optimizer.step()</code>. Section 1 shows a full training loop.</p></div>
<div class="card"><h3>Medical imaging basics</h3><p>X-ray (2D), CT and MRI (3D volumes), histopathology slides (gigapixel), fundus photos, dermoscopy. Each has its own shape and quirks.</p></div>
<div class="card"><h3>Reading research</h3><p>Section 14 teaches a method. Start with surveys, then classic papers, then recent ones.</p></div>
</div>
<h3>Trusted free resources</h3>
<ul>
<li>Goodfellow, Bengio and Courville, <i>Deep Learning</i> (MIT Press, 2016), free online.</li>
<li>Zhang, Lipton, Li and Smola, <i>Dive into Deep Learning</i> (d2l.ai), with runnable code.</li>
<li>Stanford CS231n notes on CNNs for visual recognition.</li>
<li>Kairouz et al., "Advances and Open Problems in Federated Learning", Foundations and Trends in ML, 2021.</li>
<li>Wang, Zhang, Su and Zhu, "A Comprehensive Survey of Continual Learning", IEEE TPAMI 2024; van de Ven, Tuytelaars and Tolias, "Three types of incremental learning", Nature Machine Intelligence 2022.</li>
</ul>`,

String.raw`
<h2>Symbols you will meet in almost every paper</h2>
<p class="lead">Keep this slide open while reading papers. Most confusion comes from symbols, not ideas.</p>
${tbl(['Symbol','Meaning','Example'],[
['\\(\\theta\\) or \\(w\\)','model parameters (all weights)','11.7 million numbers in ResNet-18'],
['\\(x, y\\)','input and label','x = chest X-ray, y = pneumonia yes/no'],
['\\(f_\\theta(x)\\)','the model applied to x','gives class scores'],
['\\(\\mathcal{L}\\) or \\(\\ell\\)','loss: how wrong the model is','cross-entropy'],
['\\(\\nabla_\\theta \\mathcal{L}\\)','gradient: direction that increases the loss','we step the other way'],
['\\(\\eta\\)','learning rate (step size)','0.01'],
['\\(K\\), \\(k\\)','number of clients, one client','K = 4 hospitals'],
['\\(n_k\\), \\(n\\)','samples at client k, total samples','weights in FedAvg'],
['\\(t\\) or \\(r\\)','communication round','round 37 of 100'],
['\\(E\\), \\(B\\)','local epochs, local batch size','E = 1, B = 32'],
['\\(\\mathcal{T}_1..\\mathcal{T}_T\\)','sequence of tasks in continual learning','T = 5 tasks'],
['\\(F_i\\)','Fisher information of weight i','importance in EWC'],
['\\(\\lambda, \\mu, \\alpha\\)','strength of an extra loss term','FedProx uses \\(\\mu\\)'],
['\\(\\epsilon, \\delta\\)','privacy budget in differential privacy','\\(\\epsilon\\) = 8'],
['\\(\\mathbb{E}\\), \\(\\sim\\)','expected value, "sampled from"','\\(x \\sim \\mathcal{D}_k\\)'],
['\\(\\|v\\|_2\\)','length of a vector','used for clipping and penalties']
])}`
]
});
