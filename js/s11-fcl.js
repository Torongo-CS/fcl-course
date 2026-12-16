COURSE.push({
id: 'fcl', title: 'Federated continual learning', sub: 'Problem, algorithms in detail, when to use what',
slides: [
String.raw`
<p class="sec-tag">Section 11</p>
<h2>The FCL problem in one picture</h2>
<svg class="fig" viewBox="0 0 720 260" role="img" aria-label="Grid of hospitals over time, each learning its own sequence of tasks while a server aggregates">
<text x="20" y="30" class="tx" style="font-weight:600">time →</text>
<g>
<text x="20" y="80" class="tx">Hospital A</text><text x="20" y="140" class="tx">Hospital B</text><text x="20" y="200" class="tx">Hospital C</text>
<rect x="130" y="60" width="150" height="34" rx="6" class="bx"/><text x="205" y="82" text-anchor="middle" class="tx">pneumonia</text>
<rect x="290" y="60" width="150" height="34" rx="6" class="bx"/><text x="365" y="82" text-anchor="middle" class="tx">+ COVID-19</text>
<rect x="450" y="60" width="150" height="34" rx="6" class="bx"/><text x="525" y="82" text-anchor="middle" class="tx">+ tuberculosis</text>
<rect x="130" y="120" width="150" height="34" rx="6" class="bx"/><text x="205" y="142" text-anchor="middle" class="tx">pneumonia</text>
<rect x="290" y="120" width="310" height="34" rx="6" class="bxa"/><text x="445" y="142" text-anchor="middle" class="tx">new scanner (domain shift)</text>
<rect x="210" y="180" width="150" height="34" rx="6" class="bx"/><text x="285" y="202" text-anchor="middle" class="tx">joins: children</text>
<rect x="370" y="180" width="230" height="34" rx="6" class="bx"/><text x="485" y="202" text-anchor="middle" class="tx">+ COVID-19 (later than A)</text>
</g>
<rect x="625" y="90" width="85" height="90" rx="10" class="bxf"/><text x="667" y="130" text-anchor="middle" class="tf">Server</text><text x="667" y="150" text-anchor="middle" class="tf" style="font-weight:400;font-size:12px">every round</text>
<path d="M603 77 L623 105 M603 137 L623 137 M603 197 L623 168" class="ln"/>
<text x="360" y="245" text-anchor="middle" class="tm">each hospital: its own task order, timing and data; all share one model (or partly shared models)</text>
</svg>
<p><b>Definition</b> (following Yoon et al., ICML 2021): \(K\) clients, each receiving a private sequence of tasks \(\mathcal{T}_k^{(1)}, \mathcal{T}_k^{(2)}, \dots\). Clients train locally and communicate with a server. Goal: after each step, models perform well on <b>all tasks seen so far</b> by that client and, ideally, by all clients, while never sharing raw data.</p>`,

String.raw`
<h2>Two kinds of forgetting, plus non-IID data</h2>
<div class="three">
<div class="card"><h3>Local (temporal) forgetting</h3><p>Hospital A trains on COVID-19 and forgets pneumonia: ordinary catastrophic forgetting inside one client. GLFC calls it <b>local catastrophic forgetting</b>.</p></div>
<div class="card"><h3>Global (spatial) forgetting</h3><p>Hospital A is on task 3 while hospital C is still on task 1. Averaging mixes models that are learning different things, and each erases the others' knowledge: <b>inter-client interference</b> or <b>global catastrophic forgetting</b>.</p></div>
<div class="card"><h3>Non-IID on top</h3><p>Different class mixes, scanners and sizes across hospitals, and they change over time. Client drift (section 4) adds to forgetting.</p></div>
</div>
${flow([['Old knowledge','stored in shared weights'],['Local training on new task','temporal forgetting','a'],['Aggregation with clients on other tasks','spatial forgetting','a'],['Next round starts from a weakened model','errors pile up','a']])}
<div class="key"><b>Every FCL method answers three questions:</b> how to keep old knowledge locally, how to stop aggregation from destroying it, and what to share so that clients help each other without leaking data.</div>`,

String.raw`
<h2>A taxonomy of FCL settings</h2>
${tbl(['Setting','What grows over time','Representative methods'],[
['Federated class-incremental (FCIL)','new classes at clients, one shared head','GLFC, LGA, TARGET, MFCL, LANDER, FedCIL, Re-Fed, PILoRA, FedET'],
['Federated task-incremental','new tasks with known IDs, possibly different per client','FedWeIT, FedKNOW'],
['Federated domain-incremental','same labels, input domains shift (new scanners or sites)','CFeD (also class-IL), FedBN-style local normalization + replay or distillation; an open area for medicine'],
['Asynchronous FCL','clients move to new tasks at different times and orders','FedSpace (Shenaj et al., CVPR-W 2023), AF-FCL'],
['Prompt / PEFT-based FCL','frozen pre-trained backbone, learn prompts or LoRA','Fed-CPrompt, PFCL multi-granularity prompts, PILoRA'],
['Online / streaming FCL','single-pass streams without clear boundaries','emerging']
])}
${ref('Surveys: Yang et al., "Federated Continual Learning via Knowledge Fusion: A Survey", IEEE TKDE 2024; Criado et al., "Non-IID data and Continual Learning processes in Federated Learning: A long road ahead", Information Fusion 2022.')}`,

String.raw`
<h2>Naive baselines: FL + a CL method, glued together</h2>
<div class="two">
<div>
<p>Before any fancy method, build and report these. Many papers show that a well-tuned simple combination is hard to beat.</p>
<ul>
<li><b>FedAvg + fine-tune</b> (lower bound): clients just train on their current task.</li>
<li><b>FedEWC</b>: each client adds an EWC penalty for its own old tasks; the server averages as usual. (FedCurv uses other clients' Fisher information for non-IID FL.)</li>
<li><b>FedLwF</b>: each client distils from the previous global model. <b>FLwF-2T</b> (Usmanova et al., 2021) uses two teachers: the client's own old model and the server's model.</li>
<li><b>FedReplay / FedER</b>: each client keeps a small local buffer of its own old samples.</li>
<li><b>FedProx + CL</b>: add the proximal term to limit drift.</li>
<li><b>Centralised joint</b> (upper bound).</li>
</ul>
</div>
<div class="card"><h3>Why naive glue often fails</h3>
<ul><li>EWC's anchor is the client's old weights, but after averaging the global weights have moved, so penalties pull in conflicting directions.</li>
<li>Local buffers only hold local classes; the global model can still forget classes only other clients saw.</li>
<li>The averaged head is biased towards whatever classes most clients are currently learning.</li>
<li>Clients on different tasks produce conflicting updates (spatial forgetting).</li></ul>
<p>Dedicated FCL methods fix exactly these gaps.</p></div>
</div>`,

String.raw`
<h2>FedWeIT in detail (task-incremental, personalized)</h2>
<div class="two">
<div>
\[ \theta_c^{(t)} = B_c \odot m_c^{(t)} + A_c^{(t)} + \sum_{i \in \mathcal{C}\setminus c}\ \sum_{j<|t|} \alpha_{i,j}^{(t)} A_i^{(j)} \]
<ol class="steps">
<li>Server keeps the averaged <b>base</b> \(B\) and a <b>knowledge base</b> of sparse task-adaptive parameters \(A\) uploaded by clients.</li>
<li>For a new task, a client gets \(B\) and others' \(A\)'s; learns its mask \(m\), its own \(A\), and attention weights \(\alpha\) saying how useful each foreign \(A\) is.</li>
<li>Loss = task loss + L1 sparsity on \(m\) and \(A\) (keeps them small to send) + a retroactive term that stops \(B\) changes from breaking earlier tasks:
\[ \lambda_2 \sum_{i<t} \big\| \Delta B \odot m^{(i)} + \Delta A^{(i)} \big\|_2^2 \]</li>
<li>Only \(B\) (dense) and new sparse \(A\) go up.</li>
</ol>
</div>
<div class="card"><h3>Strengths and limits</h3>
<p><b>+</b> Knowledge transfer between clients with different tasks, while irrelevant knowledge gets low \(\alpha\).</p>
<p><b>+</b> Sparse parameters reduce communication; old tasks frozen, so local forgetting is small.</p>
<p><b>−</b> Needs the task ID at test time (task-incremental).</p>
<p><b>−</b> Memory grows with the number of tasks and clients.</p>
<p>Benchmarks: Overlapped CIFAR-100 and NonIID-50, with clear gains over FedProx-based CL baselines at lower communication.</p></div>
</div>
${ref('Yoon, Jeong, Lee, Yang & Hwang, ICML 2021.')}`,

String.raw`
<h2>GLFC and LGA (class-incremental)</h2>
<div class="two">
<div>
<p><b>GLFC</b> (Dong et al., CVPR 2022, "Federated Class-Incremental Learning"): clients keep a small local exemplar memory and add three ideas:</p>
<ol class="steps">
<li><b>Class-aware gradient compensation</b> (local forgetting): re-weights the gradients of old and new classes, since new classes dominate, to fight classifier bias.</li>
<li><b>Class-semantic relation distillation</b> (global forgetting): keep the relations between classes predicted by the old global model consistent in the new model.</li>
<li><b>Proxy server</b>: collects perturbed prototype gradients from clients, reconstructs proxy samples, and selects the best old global model to act as teacher. This avoids sharing raw data.</li>
</ol>
<p>New clients can join with new classes. <b>LGA</b> (Dong et al., IEEE TPAMI 2023, "No One Left Behind") extends this with local-global anti-forgetting compensation for more realistic settings.</p>
</div>
<div>${flow([['Local exemplar memory','old classes'],['Gradient compensation','balance old vs new'],['Relation distillation','from best old global model'],['Proxy server','picks teacher via prototype gradients','f']],'v')}</div>
</div>`,

String.raw`
<h2>Distillation-based FCL: CFeD, TARGET, MFCL, LANDER</h2>
${tbl(['Method','Where knowledge comes from','How'],[
['CFeD (Ma et al., IJCAI 2022)','an unlabeled surrogate dataset available to clients and server','clients distil the old model on surrogate data to rehearse old tasks; the server distils to reduce inter-client forgetting; clients can split tasks between learning new and reviewing old'],
['TARGET (Zhang et al., ICCV 2023)','synthetic data generated on the server from the global model (exemplar-free)','server trains a generator to mimic the global model\'s data distribution (data-free distillation); clients distil old knowledge from old models on synthetic data'],
['MFCL (Babakniya et al., NeurIPS 2023)','server-side data-free generator trained from the global model','generator yields old-class synthetic samples; clients combine them with new data to prevent forgetting'],
['LANDER (Tran et al., CVPR 2024)','label text embeddings from a language model','text-embedded label anchors organise the feature space and guide data-free generation'],
['FedCIL (Qi et al., ICLR 2023)','an ACGAN trained in the federation','generative replay, plus model consolidation and consistency enforcement to make replay work under non-IID data']
])}
<div class="key"><b>Why medical researchers should care:</b> these methods keep no patient images. But generating realistic medical images from a classifier is much harder than for CIFAR, and the synthetic data might leak. Testing TARGET/MFCL-style ideas on real multi-site medical data is a clear research opportunity.</div>`,

String.raw`
<h2>Replay, orthogonality, prompts and prototypes</h2>
<div class="two">
<div class="card"><h3>Re-Fed (Li et al., CVPR 2024)</h3><p>"Towards Efficient Replay in Federated Incremental Learning": clients cache the most <b>important</b> samples for replay, scoring importance using both local and global knowledge, under a small budget.</p>
<h3>FOT (Bakman et al., ICLR 2024)</h3><p>"Federated Orthogonal Training": find the activation subspace that old tasks use (aggregated across clients) and project new-task updates to be orthogonal to it, reducing global forgetting; designed to be compatible with secure aggregation.</p></div>
<div class="card"><h3>Prompt and PEFT methods</h3><p><b>Fed-CPrompt</b> (Bagwe et al., 2023): rehearsal-free FCL with asynchronous prompt learning and a contrastive continual loss. <b>PFCL</b> (Yu et al., KDD 2024): multi-granularity prompts for personalized FCL. <b>PILoRA</b> (Guo et al., ECCV 2024): incremental LoRA with prototype guidance. <b>FedET</b> (Liu et al., IJCAI 2023): enhanced transformer for communication-efficient FCIL.</p>
<h3>Prototype-based</h3><p><b>FedSpace</b> (Shenaj et al., CVPR-W 2023): asynchronous FCL; uses class prototypes and a pre-trained, fractal-based initialisation so clients stay in a shared feature space.</p></div>
</div>
<p class="ref">This field moves fast. Before citing any number, open the paper and its code; check the scenario (class/task/domain), number of clients, tasks and memory budget.</p>`,

String.raw`
<h2>When to use what: a decision guide for FCL</h2>
${tbl(['Your constraint','Recommended family','Example methods'],[
['Small local buffer of real images is allowed','local replay + drift control + bias correction','FedER/DER++ per client + FedProx or FedLC; Re-Fed; GLFC'],
['No patient images may be stored','data-free or surrogate distillation; prototypes','TARGET, MFCL, LANDER, CFeD (with public data), FedLwF'],
['Strong pre-trained ViT, low bandwidth','prompts, LoRA, adapters, prototypes','Fed-CPrompt, PFCL, PILoRA'],
['Task ID known; hospitals have different task lists','parameter decomposition, personalized','FedWeIT, FedKNOW'],
['Domain-incremental (scanner changes)','local normalization + distillation or small replay','FedBN-style + LwF/ER; harmonisation (HarmoFL ideas)'],
['Clients move to new tasks at different times','asynchronous FCL; prototype alignment','FedSpace, AF-FCL'],
['Heterogeneous, possibly harmful old knowledge','selective / credibility-weighted knowledge use','AF-FCL'],
['Strict privacy proofs needed','avoid raw replay; add DP and secure aggregation; audit generators','any of the above + DP-FedAvg']
])}
<div class="key"><b>Practical recipe for a first medical FCL paper:</b> pick one natural multi-site dataset and one scenario, implement the bounds and 3 to 4 naive baselines, then 2 to 3 published FCL methods with official code, then your idea. Report ACC, BWT/forgetting, per-site results, communication and memory.</div>`,

String.raw`
<h2>How to evaluate an FCL method properly</h2>
<div class="two">
<div>
<ul>
<li><b>Accuracy matrix</b> \(R\) for the <b>global</b> model (and per client if personalized), measured after each task. Report final ACC and the ACC curve over tasks.</li>
<li><b>Forgetting</b> or BWT.</li>
<li><b>Per-client / per-site</b> results, and the worst site.</li>
<li><b>Communication</b>: MB per round and in total; <b>memory</b>: buffer size, extra models, generators; <b>compute</b>: client time per round.</li>
<li><b>Privacy</b>: what is stored and shared; DP ε if used.</li>
<li><b>Several random seeds</b> (at least 3) and several task orders; mean ± std.</li>
<li><b>Same budgets</b> for all methods: same memory, same rounds, same backbone, same pre-training.</li>
</ul>
</div>
<div class="card"><h3>Typical experimental grid</h3>
${tbl(['Knob','Typical values'],[['Clients','5 to 10 (cross-silo)'],['Tasks','3 to 10'],['Rounds per task','10 to 100'],['Local epochs','1 to 5'],['Dirichlet α','0.1, 0.5, 1.0 (or natural split)'],['Buffer per client','0, 20, 50 per class or a fixed total']])}
</div>
</div>`,

String.raw`
<h2>FCL in medical imaging: scenarios and open problems</h2>
<div class="two">
<div>
<h3>Realistic scenarios</h3>
<ul>
<li><b>Domain-incremental across sites</b>: prostate MRI from 6 sources arriving over time at different clients; scanner upgrades.</li>
<li><b>Class-incremental findings</b>: chest X-ray models adding COVID-19 or new findings; MedMNIST-based task sequences (as in LifeLonger, made federated).</li>
<li><b>Task-incremental segmentation</b>: new organs to segment, with <b>partial labels</b> at each hospital (each site labels different organs).</li>
<li><b>Hospitals joining late</b> with new populations.</li>
</ul>
</div>
<div class="card"><h3>Open problems you can work on</h3>
<ol>
<li>FCL for <b>3D segmentation</b> under memory limits.</li>
<li>Exemplar-free FCL that works on <b>real medical</b> images (generators are hard).</li>
<li><b>Background shift</b> in federated continual segmentation.</li>
<li>Foundation models (MedSAM, RETFound) as frozen backbones for FCL.</li>
<li><b>Label taxonomy</b> mismatch between hospitals over time.</li>
<li>Fairness across sites over time; monitoring and validation for regulators.</li>
<li>Privacy accounting over a long lifetime; unlearning.</li>
<li>Asynchronous hospitals, dropouts, unequal compute.</li>
</ol></div>
</div>`,

String.raw`
<h2>A generic FCL training loop (pseudocode you can map every paper onto)</h2>
<py>
for task t in 1..T:                                 # tasks may differ per client (asynchronous)
    for round r in 1..R:
        S = sample_clients()
        for client k in S:                          # runs at the hospital
            model_k = receive(global_or_shared_parts)
            hooks.before_local(model_k, t)          # e.g. snapshot old model (LwF), load prompts
            for batch in data_k[t]  (+ replay_k / synthetic data):
                loss = task_loss(model_k, batch)
                loss += hooks.anti_forgetting(model_k)   # EWC, KD, DER, gradient compensation
                loss += hooks.anti_drift(model_k)        # FedProx, MOON
                update(model_k, loss)                    # maybe projected (A-GEM, FOT)
            send(shared_parts(model_k), metadata)        # weights, prompts, prototypes, A's
        global = server_aggregate(updates)               # FedAvg, robust rule, attention (FedWeIT)
        hooks.server_extra(global)                       # data-free generator (TARGET/MFCL), proxy (GLFC)
    for client k: hooks.end_of_task(k, t)                # update buffers, Fisher, freeze masks
    evaluate(global, all_seen_tasks) -> row t of R
</py>
<p>Every method in this section is a choice of <code>hooks</code>. Section 13 implements this loop with real code for fine-tune, EWC, LwF and replay.</p>`
],
quiz: [
["What makes FCL different from FL?", ["No server", "Clients receive new tasks or data over time", "Data is shared", "Only one client"], 1, "FCL adds the time axis to FL."],
["Local (temporal) forgetting is:", ["A client forgetting its own old tasks", "The server losing models", "Network failure", "Privacy leakage"], 0, "Catastrophic forgetting inside one client."],
["Global (spatial) forgetting is caused by:", ["Long training", "Aggregating models from clients learning different tasks", "Small batches", "DP noise"], 1, "Inter-client interference."],
["Which method decomposes weights into base, mask and task-adaptive parts?", ["GLFC", "FedWeIT", "TARGET", "LwF"], 1, "Yoon et al., ICML 2021."],
["GLFC targets which setting?", ["Task-IL", "Federated class-incremental learning", "Vertical FL", "Domain generalization only"], 1, "Dong et al., CVPR 2022."],
["The lower-bound baseline in FCL is:", ["Centralized joint", "FedAvg + fine-tuning across tasks", "FedWeIT", "Replay"], 1, "No anti-forgetting mechanism."],
["TARGET is called exemplar-free because:", ["It stores many exemplars", "It uses synthetic data generated from the global model instead of storing real samples", "It has no classes", "It uses task IDs"], 1, "Data-free distillation."],
["In FedWeIT, the attention weights α are used to:", ["Choose learning rate", "Weight other clients' task-adaptive parameters by relevance", "Encrypt data", "Pick clients"], 1, "Selective inter-client transfer."],
["FedWeIT needs at test time:", ["Nothing", "The task ID", "Raw data", "A GAN"], 1, "It is a task-incremental method."],
["What does GLFC's class-aware gradient compensation fix?", ["Communication", "Imbalance between old and new classes in local gradients (local forgetting)", "Privacy", "BN statistics"], 1, "Rebalances gradients to fight classifier bias."],
["GLFC's proxy server is used to:", ["Store all images", "Select the best old global model as a teacher using perturbed prototype gradients", "Replace clients", "Run DP"], 1, "Chooses a good teacher without raw data."],
["CFeD relies on:", ["A large labeled buffer", "An unlabeled surrogate dataset for distillation at clients and server", "Task masks", "Prompts"], 1, "Ma et al., IJCAI 2022."],
["Why does naive FedEWC often fail?", ["EWC is too slow", "Local anchors and Fisher conflict with averaged global weights; local penalties ignore other clients' knowledge", "EWC needs task IDs", "It leaks data"], 1, "Global aggregation breaks local EWC assumptions."],
["FOT reduces global forgetting by:", ["Replay", "Projecting new-task updates orthogonally to the old tasks' activation subspace", "Growing networks", "Using DP"], 1, "Bakman et al., ICLR 2024."],
["Which family suits 'no images stored, strong pre-trained ViT, low bandwidth'?", ["Local replay", "Prompt / LoRA / prototype methods", "PNN", "FedSGD"], 1, "Exemplar-free, tiny communication."],
["AF-FCL's main idea is:", ["Forget everything", "Selectively forget biased old knowledge, judged by a feature-space generative model", "Store all data", "Use task IDs"], 1, "Accurate forgetting for heterogeneous FCL."],
["A fair FCL comparison requires:", ["Different memory budgets per method", "Same backbone, pre-training, rounds and memory budgets; several seeds", "Only one seed", "Only final accuracy"], 1, "Equal budgets and repeated runs."],
["Re-Fed improves replay by:", ["Storing everything", "Caching samples chosen by importance using local and global knowledge", "Removing replay", "Sharing buffers with the server"], 1, "Efficient replay under a small budget."],
["For a medical FCL setup where hospitals label different organs over time, the key difficulty is:", ["Too many labels", "Partial labels and background shift: unlabeled organs appear as background", "No images", "IID data"], 1, "Partial labels mislead segmentation as background."],
["In the generic FCL loop, where does a data-free generator (TARGET/MFCL) live?", ["In each client's loss only", "In a server-side hook after aggregation", "In the data loader", "Nowhere"], 1, "The server trains it from the global model."]
],
cards: [
["FCL definition", "K clients, each with its own task sequence; shared learning without raw data; perform on all seen tasks."],
["Two forgettings", "Local/temporal (own old tasks) and global/spatial (aggregation with clients on other tasks)."],
["FCL settings", "Class-, task-, domain-incremental; asynchronous; prompt-based; online."],
["Naive baselines", "FedAvg+FT, FedEWC, FedLwF (FLwF-2T), FedReplay, FedProx+CL, centralized joint."],
["FedWeIT", "θ = B⊙m + A + Σα A_others; sparse; task ID needed."],
["GLFC", "Exemplars + class-aware gradient compensation + relation distillation + proxy server."],
["CFeD", "Distillation on unlabeled surrogate data at clients and server."],
["TARGET / MFCL", "Server synthesizes data from the global model; data-free distillation; exemplar-free."],
["FedCIL", "Federated ACGAN generative replay with consolidation and consistency."],
["FOT", "Orthogonal projection of new updates to old activation subspace."],
["Re-Fed", "Importance-based local replay caching."],
["FCL evaluation", "R matrix, ACC, forgetting, per-site, communication, memory, privacy, seeds, equal budgets."]
]
});
