COURSE.push({
id: 'fl', title: 'Federated learning algorithms', sub: 'FedAvg, non-IID, FedProx, SCAFFOLD, MOON and more',
slides: [
String.raw`
<p class="sec-tag">Section 4</p>
<h2>Federated learning in one picture</h2>
<div class="two">
<svg class="fig" viewBox="0 0 420 330" role="img" aria-label="Federated learning round: server sends model, hospitals train locally, send updates, server averages">
<rect x="150" y="16" width="120" height="56" rx="12" class="bxf"/><text x="210" y="40" text-anchor="middle" class="tf">Server</text><text x="210" y="58" text-anchor="middle" class="tf" style="font-weight:400;font-size:12px">global model w</text>
<g>
<rect x="10" y="230" width="110" height="70" rx="10" class="bx"/><text x="65" y="258" text-anchor="middle" class="tx">Hospital 1</text><text x="65" y="278" text-anchor="middle" class="tm">n₁ = 100 scans</text>
<rect x="155" y="230" width="110" height="70" rx="10" class="bx"/><text x="210" y="258" text-anchor="middle" class="tx">Hospital 2</text><text x="210" y="278" text-anchor="middle" class="tm">n₂ = 300 scans</text>
<rect x="300" y="230" width="110" height="70" rx="10" class="bx"/><text x="355" y="258" text-anchor="middle" class="tx">Hospital 3</text><text x="355" y="278" text-anchor="middle" class="tm">n₃ = 600 scans</text>
</g>
<path d="M165 74 L75 226" class="ln" marker-end="url(#ah)"/><path d="M200 74 L200 226" class="ln" marker-end="url(#ah)"/><path d="M240 74 L340 226" class="ln" marker-end="url(#ah)"/>
<path d="M95 226 L180 76" class="la" marker-end="url(#aha)"/><path d="M220 226 L220 76" class="la" marker-end="url(#aha)"/><path d="M325 226 L255 76" class="la" marker-end="url(#aha)"/>
<text x="70" y="140" class="tx">1 send w</text><text x="290" y="140" class="tx">3 send wₖ</text>
<text x="210" y="320" text-anchor="middle" class="tm">2 each trains E epochs on its own data</text>
<text x="300" y="44" class="tx">4 average</text>
</svg>
<div>
<p>The server never sees an image. One <b>round</b>:</p>
<ol class="steps">
<li>Server sends the current global weights \(w^t\) to some clients.</li>
<li>Each client trains on its own data for \(E\) local epochs, getting \(w_k^{t+1}\).</li>
<li>Clients send back their new weights (or the difference).</li>
<li>Server averages them into \(w^{t+1}\). Repeat for hundreds of rounds.</li>
</ol>
<p>The goal is the same model we would get by pooling all data:</p>
\[ \min_w F(w) = \sum_{k=1}^{K} \frac{n_k}{n} F_k(w) \]
<p>where \(F_k\) is the average loss on hospital \(k\)'s data.</p>
</div>
</div>
${ref('McMahan, Moore, Ramage, Hampson & Agüera y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data", AISTATS 2017; Kairouz et al., Foundations and Trends in ML 2021.')}`,

String.raw`
<h2>FedAvg, step by step with numbers</h2>
<div class="two">
<div class="card"><h3>The algorithm (McMahan et al., 2017)</h3>
<p>Hyperparameters: fraction of clients per round \(C\), local epochs \(E\), local batch size \(B\), learning rate \(\eta\).</p>
<ol class="steps">
<li>Server initialises \(w^0\).</li>
<li>For each round \(t\): pick a random set \(S_t\) of \(\max(CK, 1)\) clients.</li>
<li>Each client \(k \in S_t\): \(w \leftarrow w^t\); run \(E\) epochs of SGD with batch size \(B\) on local data; return \(w_k^{t+1}\).</li>
<li>Server: \(w^{t+1} = \sum_{k \in S_t} \frac{n_k}{\sum_{j\in S_t} n_j}\, w_k^{t+1}\)</li>
</ol>
<p>Special case \(E = 1\), \(B = \infty\) (full batch, one step) is <b>FedSGD</b>: averaging gradients. FedAvg's insight: many local steps cut communication by 10 to 100 times in their experiments.</p></div>
<div>
<h3>Numeric example: one weight</h3>
${tbl(['Hospital','n_k','share n_k/n','local weight after training'],[['1','100','0.1','2.0'],['2','300','0.3','1.0'],['3','600','0.6','0.5']])}
\[ w^{t+1} = 0.1(2.0) + 0.3(1.0) + 0.6(0.5) = 0.8 \]
<p>The big hospital pulls the average towards itself. That is fair for "average patient" accuracy, but a small hospital with unusual patients may be poorly served. This tension leads to fairness methods (q-FFL, Li et al., ICLR 2020) and personalized FL (section 6).</p>
</div>
</div>`,

String.raw`
<h2>Non-IID data: why FL is harder than it looks</h2>
<p class="lead">IID means every hospital's data looks like a random sample of the same population. In reality it never does.</p>
${tbl(['Kind of non-IID','Meaning','Medical example'],[
['Label distribution skew','different class proportions','oncology centre: 50% cancer; screening clinic: 1%'],
['Feature distribution skew','same labels, different look','Siemens vs GE scanner, different staining in pathology'],
['Quantity skew','very different dataset sizes','university hospital 50,000 scans, rural clinic 300'],
['Concept shift','same image, different label rules','different grading guidelines'],
['Temporal skew','data changes over time','new protocol in 2022 (this is where CL enters)']
])}
<div class="two">
<div class="card"><h3>Client drift</h3><p>With many local steps, each hospital's model walks towards <i>its own</i> best point. The average of these points is not the best point for everyone. Training gets slower and may settle in a worse place.</p></div>
<div class="card"><h3>Evidence</h3><p>Zhao et al. (2018, "Federated Learning with Non-IID Data") measured large accuracy drops for FedAvg with highly skewed labels, up to about 51% on CIFAR-10 when each client had one class, and linked it to weight divergence. Sharing a small global dataset (5% of data) recovered much of the loss, but that is often not allowed in medicine.</p></div>
</div>`,

String.raw`
<h2>Simulation: how researchers create non-IID clients (Dirichlet split)</h2>
<div class="two">
<div>
<p>Most FL papers split a dataset among clients using a <b>Dirichlet distribution</b> with concentration \(\alpha\) (Hsu, Qi and Brown, 2019):</p>
<ul>
<li>For each class, draw proportions \(p \sim \text{Dir}(\alpha, \dots, \alpha)\) over the K clients.</li>
<li>Give client \(k\) a fraction \(p_k\) of that class's images.</li>
</ul>
<p><b>Small \(\alpha\)</b> (0.1): each client gets mostly one or two classes. Very non-IID. <b>Large \(\alpha\)</b> (100): every client looks the same. Almost IID.</p>
<p>When you read "Dir(0.5)" in a table, picture this simulation. Always report \(\alpha\) and the seed.</p>
</div>
<div>${sim('dirichlet')}</div>
</div>
<p>Other common splits: "pathological" (each client gets exactly 2 classes, from McMahan et al. 2017), and <b>natural splits</b> (real hospitals as clients, as in FLamby; section 8). Natural splits are more convincing for medical papers.</p>`,

String.raw`
<h2>Simulation: watch client drift, FedProx and SCAFFOLD</h2>
<p class="lead">Each coloured dot is a hospital's own best model in a 2D weight space; each has a differently shaped loss bowl. The black star is the true best model for all hospitals together. Thin lines are local training paths in one round, the thick path is the global model.</p>
${sim('fedavg')}
<p>Try: raise local steps with high heterogeneity. FedAvg settles <b>away</b> from the star (objective inconsistency). Increase FedProx \(\mu\): local paths shorten and the bias shrinks. SCAFFOLD corrects each local step and reaches the star even with many local steps. This toy uses real update rules on quadratic losses.</p>`,

String.raw`
<h2>FedProx: keep a leash on local training</h2>
<div class="two">
<div>
<p>Each client minimises its loss <b>plus a proximal term</b> that penalises going far from the global model it received:</p>
\[ \min_w \; F_k(w) + \frac{\mu}{2}\,\|w - w^t\|^2 \]
<ul>
<li>\(\mu = 0\): exactly FedAvg.</li>
<li>Larger \(\mu\): stronger leash, less drift, but slower learning of local patterns.</li>
</ul>
<p>FedProx also allows clients to do different amounts of work (stragglers with slow GPUs can send partial results), with convergence guarantees under bounded dissimilarity.</p>
</div>
<div class="card"><h3>In code: one extra line in the loss</h3>
<py>
prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
loss = loss_fn(model(x), y) + (mu / 2) * prox
</py>
<p><code>global_params</code> is a frozen copy of the weights received from the server this round. Typical \(\mu\): 0.001 to 1, tuned on validation.</p>
<p>Look ahead: EWC in continual learning has the same shape, a quadratic penalty towards old weights, but weighted per parameter by importance. FedCurv (Shoham et al., 2019) applied exactly that EWC idea to FL.</p></div>
</div>
${ref('Li, Sahu, Zaheer, Sanjabi, Talwalkar & Smith, "Federated Optimization in Heterogeneous Networks", MLSys 2020.')}`,

String.raw`
<h2>SCAFFOLD: correct the direction of every local step</h2>
<div class="two">
<div>
<p>Idea: estimate how much a client's gradient differs from the global average gradient, and subtract that difference during local training. These estimates are <b>control variates</b>: \(c\) on the server, \(c_k\) on each client.</p>
<p>Local step:</p>
\[ y \leftarrow y - \eta\,\big(g_k(y) - c_k + c\big) \]
<p>After \(K\) local steps, the client updates its control variate</p>
\[ c_k^{+} = c_k - c + \frac{1}{K\eta}(x - y) \]
<p>and sends \(\Delta y = y - x\) and \(\Delta c_k = c_k^+ - c_k\). The server adds the average \(\Delta y\) to the model and the average \(\Delta c\) to \(c\).</p>
</div>
<div class="card"><h3>Plain words</h3>
<p>"My hospital's gradient always points a bit too far left compared to everyone. I will lean a bit right on every step." Drift is removed at its source.</p>
<p><b>Cost:</b> twice the communication (model + control variate) and clients must keep state between rounds, fine for hospitals (cross-silo), awkward for millions of phones.</p>
<p><b>Result:</b> provably not slowed by heterogeneity, and in experiments needs far fewer rounds than FedAvg on non-IID data.</p></div>
</div>
${ref('Karimireddy, Kale, Mohri, Reddi, Stich & Suresh, "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning", ICML 2020.')}`,

String.raw`
<h2>Server-side fixes: FedAvgM, FedOpt and FedNova</h2>
<div class="three">
<div class="card"><h3>FedAvgM</h3><p>Treat the averaged update as a gradient and apply <b>server momentum</b>. Helps a lot under non-IID data.</p><p class="ref">Hsu, Qi & Brown, 2019 (the paper that also popularised Dirichlet splits).</p></div>
<div class="card"><h3>FedOpt: FedAdam, FedYogi, FedAdagrad</h3><p>Pseudo-gradient \(\Delta^t = w^t - \text{avg}(w_k^{t+1})\). The server runs Adam (or Yogi, Adagrad) on \(\Delta^t\). Clients still use plain SGD.</p><p class="ref">Reddi et al., "Adaptive Federated Optimization", ICLR 2021.</p></div>
<div class="card"><h3>FedNova</h3><p>If clients do different numbers of local steps, plain averaging secretly optimises a <b>different</b> objective (objective inconsistency). FedNova normalises each update by its number of steps before averaging.</p><p class="ref">Wang et al., NeurIPS 2020.</p></div>
</div>
<div class="key"><b>Lesson for reading papers:</b> FL methods differ mainly in (a) what clients add to the local loss, (b) how local steps are corrected, (c) how the server combines updates. Put every new paper into one of these boxes.</div>`,

String.raw`
<h2>Representation-level fixes: MOON, FedDyn, FedDC, FedLC and others</h2>
${tbl(['Method','Key idea in plain words','Fixes'],[
['MOON (Li, He & Song, CVPR 2021)','contrastive loss: local features of an image should be close to the global model\'s features and far from the previous local model\'s features','drift in representation space'],
['FedDyn (Acar et al., ICLR 2021)','dynamic regularizer so local optima line up with the global optimum','objective inconsistency'],
['FedDC (Gao et al., CVPR 2022)','track and correct each client\'s local drift variable','drift'],
['FedBN (Li et al., ICLR 2021)','keep BatchNorm local, share the rest','feature shift (scanners)'],
['FedLC (Zhang et al., ICML 2022)','calibrate logits by local class frequency','label skew'],
['FedNTD (Lee et al., NeurIPS 2022)','distil the global model\'s knowledge on "not-true" classes during local training','forgetting of global knowledge during local updates'],
['FedDecorr (Shi et al., ICLR 2023)','decorrelate feature dimensions','dimensional collapse under heterogeneity']
])}
<p>Notice FedNTD: it treats client drift as a kind of <b>forgetting</b>. This is a key bridge between FL and continual learning: the tools against forgetting (distillation, regularization) also fight drift.</p>`,

String.raw`
<h2>Which FL algorithm when?</h2>
${tbl(['Situation','Start with','Why'],[
['Fairly similar hospitals','FedAvg (+ server momentum)','simple, strong, cheap'],
['Label skew, varied compute','FedProx, FedLC','leash on drift, works with partial local work'],
['Strong heterogeneity, stateful clients (hospitals)','SCAFFOLD, FedDyn','direct drift correction'],
['Different scanners (feature shift)','FedBN, GroupNorm models, HarmoFL (Jiang et al., AAAI 2022)','normalization differences'],
['Need faster convergence','FedAdam / FedYogi','adaptive server steps'],
['Clients do unequal work','FedNova','fixes objective inconsistency'],
['Each hospital wants its own best model','personalized FL (section 6)','one global model may fit none']
])}
<div class="key"><b>Honest note:</b> benchmark studies often find no single winner; plain FedAvg with good tuning is a tough baseline (see Li et al., "Federated Learning on Non-IID Data Silos: An Experimental Study", ICDE 2022). Always tune baselines as carefully as your own method.</div>`,

String.raw`
<h2>Communication: the real bottleneck</h2>
<div class="two">
<div>
<p>Uploading ResNet-18 (11.7 M parameters x 4 bytes ≈ <b>47 MB</b>) from 10 hospitals for 200 rounds is about 94 GB upload. With ViT-B (86 M) it is about 690 GB.</p>
<h3>Ways to cut it</h3>
<ul>
<li><b>More local work</b>: FedAvg's local epochs.</li>
<li><b>Compression</b>: quantization (send 8-bit instead of 32-bit), sparsification (send only top-k largest changes), sketches (Konečný et al., 2016, "Federated Learning: Strategies for Improving Communication Efficiency").</li>
<li><b>Partial participation</b>: sample a fraction C of clients each round.</li>
<li><b>Train fewer parameters</b>: LoRA, adapters, prompts, or only the head.</li>
<li><b>Send knowledge, not weights</b>: logits or prototypes (sections 5 and 12).</li>
</ul>
</div>
<div class="card"><h3>Convergence theory, in one line</h3><p>Li et al. (ICLR 2020, "On the Convergence of FedAvg on Non-IID Data") proved FedAvg converges for strongly convex smooth problems with a rate slowed by heterogeneity, and showed the learning rate <b>must decay</b> for FedAvg with E > 1 to reach the true optimum. The simulation's bias at a fixed learning rate is exactly this effect.</p></div>
</div>`,

String.raw`
<h2>Code: FedAvg from scratch (architecture first)</h2>
${flow([['Server','holds global model, picks clients'],['Client.train','copy global weights, train E epochs, return weights + n_k'],['Server.aggregate','weighted average of state_dicts'],['Evaluate','global model on each hospital test set','f']])}
<py>
#@ Start from a copy :: Each client starts from a <b>copy</b> of the global model, so clients never affect each other during the round.
import copy, random, torch

def local_train(global_model, loader, epochs=1, lr=0.01, device='cpu'):
    model = copy.deepcopy(global_model).to(device)
    #@ Train on local data :: Ordinary training: SGD with momentum over the hospital's own batches for a few epochs.
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.squeeze(-1).long().to(device)
            opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
    #@ Send back weights and size :: Return the trained weights and the dataset size \(n_k\), used as the averaging weight.
    return model.state_dict(), len(loader.dataset)

#@ Weighted average on the server :: For every tensor in the model compute \(\sum_k \frac{n_k}{n} w_k\). Integer buffers such as BatchNorm's <code>num_batches_tracked</code> cannot be averaged meaningfully, so we copy one.
def fedavg(states, sizes):
    total = sum(sizes)
    new = copy.deepcopy(states[0])
    for key in new:
        if new[key].dtype in (torch.float32, torch.float64):
            new[key] = sum(s[key] * (n / total) for s, n in zip(states, sizes))
        else:
            new[key] = states[0][key]
    return new

#@ Pick clients each round :: Partial participation: sample a fraction of clients per round, and each trains locally.
def run(global_model, client_loaders, rounds=50, frac=1.0, epochs=1):
    for t in range(rounds):
        k = max(1, int(frac * len(client_loaders)))
        chosen = random.sample(range(len(client_loaders)), k)
        results = [local_train(global_model, client_loaders[i], epochs) for i in chosen]
        #@ Aggregate and repeat :: <code>zip(*results)</code> splits the list of (state, size) pairs into two tuples, which <code>fedavg</code> receives. The new global model starts the next round.
        global_model.load_state_dict(fedavg(*zip(*results)))
    return global_model
</py>`,

String.raw`
<h2>Code: from FedAvg to SCAFFOLD (only what changes)</h2>
<py>
#@ Save the starting point :: Copy the global model and keep its starting weights <code>x0</code>; we need them later to measure how far the model moved.
# Client side of SCAFFOLD. c_global and c_local are lists of tensors shaped like the parameters.
def scaffold_local(global_model, loader, c_global, c_local, steps, lr):
    model = copy.deepcopy(global_model); model.train()
    x0 = [p.detach().clone() for p in model.parameters()]
    loss_fn = torch.nn.CrossEntropyLoss()
    #@ Run a fixed number of local steps :: Take <code>steps</code> batches, restarting the loader if it runs out, and compute gradients as usual.
    it = iter(loader)
    for _ in range(steps):
        try: x, y = next(it)
        except StopIteration: it = iter(loader); x, y = next(it)
        model.zero_grad()
        loss_fn(model(x), y.squeeze(-1).long()).backward()
        #@ The corrected step :: The only change to the SGD step: subtract the client's own correction \(c_k\), add the global one \(c\).
        with torch.no_grad():
            for p, cg, cl in zip(model.parameters(), c_global, c_local):
                p -= lr * (p.grad - cl + cg)                         # corrected step
    #@ Update the control variate :: 'Option II' from the paper: the average gradient implied by how far the weights moved.
    with torch.no_grad():
        y_new = [p.detach().clone() for p in model.parameters()]
        c_new = [cl - cg + (a - b) / (steps * lr)                    # option II
                 for cl, cg, a, b in zip(c_local, c_global, x0, y_new)]
        #@ What gets sent :: The weight change and the correction change. The server does \(x \leftarrow x + \frac{1}{|S|}\sum \Delta y\) and \(c \leftarrow c + \frac{|S|}{K}\cdot\frac{1}{|S|}\sum \Delta c\). The client keeps <code>c_new</code> for next time.
        dy = [b - a for a, b in zip(x0, y_new)]
        dc = [n - o for n, o in zip(c_new, c_local)]
    return dy, dc, c_new
</py>
<p>Note this uses <code>model.parameters()</code> only; normalization buffers would be averaged separately as in FedAvg.</p>`,

String.raw`
<h2>FL in real hospitals: milestones you should cite</h2>
${tbl(['Study','What they showed'],[
['Sheller et al., Scientific Reports 2020','brain tumour segmentation (BraTS) across institutions: FL reached about 99% of the performance of pooled-data training'],
['Dayan et al., Nature Medicine 2021 (EXAM)','20 institutes worldwide predicted oxygen needs of COVID-19 patients from chest X-ray and clinical data with FL'],
['Pati et al., Nature Communications 2022 (FeTS)','71 sites across 6 continents, glioblastoma boundary detection; large improvement over a model trained on public data only'],
['Warnat-Herresthal et al., Nature 2021','Swarm Learning: decentralized, blockchain-coordinated training without a central server'],
['Kaissis et al., Nature Machine Intelligence 2021 (PriMIA)','federated paediatric chest X-ray with differential privacy and secure aggregation, plus attack tests']
])}
<div class="two">
<div class="card"><h3>What goes wrong in practice</h3><ul><li>Different preprocessing pipelines between hospitals.</li><li>Inconsistent label definitions.</li><li>Hospitals drop out or have firewalls.</li><li>Debugging without seeing the data.</li></ul></div>
<div class="card"><h3>Why this matters for your papers</h3><p>Simulated splits of CIFAR-10 do not convince medical reviewers alone. Use natural multi-site medical data (section 8) and report per-site results.</p></div>
</div>`
],
quiz: [
["What does the server receive in standard FedAvg?", ["Patient images", "Model weights or updates from clients", "Labels only", "Hospital passwords"], 1, "Only model parameters (or their changes) are sent; raw data stays local."],
["In FedAvg, how are client models combined?", ["Pick the best one", "Weighted average with weights n_k/n", "Multiply them", "Take the median"], 1, "Weights proportional to local dataset size."],
["Hospitals with 100, 300, 600 samples have weights 2.0, 1.0, 0.5. The FedAvg result is:", ["1.17", "0.8", "1.0", "0.5"], 1, "0.1·2 + 0.3·1 + 0.6·0.5 = 0.8."],
["What is a 'communication round'?", ["One local batch", "Server sends model, clients train, server aggregates: one full cycle", "One epoch on the server", "One test"], 1, "A round is broadcast, local training, upload, aggregation."],
["FedSGD is FedAvg with:", ["E = 1 and full-batch, one local step", "No server", "Very large E", "Differential privacy"], 0, "FedSGD averages one full-batch gradient per round."],
["'Non-IID' in FL means:", ["Data is encrypted", "Client data distributions differ", "Clients have identical data", "Labels are missing"], 1, "Non-identically distributed data across clients."],
["A small Dirichlet α (e.g. 0.1) gives:", ["Nearly identical clients", "Highly skewed class distributions per client", "No data", "Balanced classes"], 1, "Small α concentrates each class on a few clients."],
["Client drift refers to:", ["Clients leaving the federation", "Local models moving toward their own optimum, away from the global one", "Clock drift", "Data corruption"], 1, "With many local steps on non-IID data, local models diverge from each other."],
["What does FedProx add to the local loss?", ["(μ/2)||w − w^t||²", "Dropout", "A contrastive term", "Noise"], 0, "The proximal term penalizes distance from the received global model."],
["With μ = 0, FedProx becomes:", ["SCAFFOLD", "FedAvg", "FedNova", "Local training only"], 1, "No proximal penalty means plain FedAvg local training."],
["SCAFFOLD's control variates estimate:", ["The client's data size", "The difference between client and global update directions", "Privacy budget", "Learning rate"], 1, "c and c_k estimate global and local gradient directions to correct drift."],
["A downside of SCAFFOLD for cross-device FL is:", ["It needs labels at server", "Clients must keep state and it doubles communication", "It cannot handle CNNs", "It uses BN"], 1, "Millions of phones rarely participate twice, so stored client state is awkward."],
["FedOpt (e.g. FedAdam) changes:", ["The client loss", "The server update: an adaptive optimizer on the averaged pseudo-gradient", "The data split", "The model architecture"], 1, "Reddi et al. (2021) put Adam/Yogi/Adagrad on the server."],
["FedNova addresses:", ["Label noise", "Objective inconsistency when clients do different numbers of local steps", "Gradient leakage", "Model size"], 1, "It normalizes updates by local steps before averaging."],
["FedBN keeps which layers local?", ["Convolutions", "Batch normalization layers", "The classifier head", "Attention"], 1, "BN layers stay local to handle feature shift between sites."],
["Why does FedAvg with a fixed learning rate and E > 1 converge to a biased point on heterogeneous data?", ["Because averaging is wrong", "Local steps optimize local objectives; with differing curvatures, the average of local solutions is not the global optimum", "Because of BN", "Due to rounding errors"], 1, "This objective inconsistency is why learning rate decay or drift correction is needed (Li et al., ICLR 2020)."],
["MOON uses a contrastive loss to pull local representations toward:", ["The previous local model", "The global model's representation, while pushing away from the previous local model", "Random noise", "Labels"], 1, "Positive pair: local vs global features; negative pair: local vs previous local features."],
["How does FedNTD connect FL to continual learning?", ["It uses replay buffers", "It treats local drift as forgetting of global knowledge and uses distillation on not-true classes to preserve it", "It grows the network", "It uses prompts"], 1, "Lee et al. (NeurIPS 2022) framed client drift as forgetting."],
["Uploading ResNet-18 in float32 costs about:", ["4.7 MB", "47 MB", "470 MB", "4.7 GB"], 1, "11.7 M parameters × 4 bytes ≈ 47 MB."],
["In the slide's FedAvg code, why are integer buffers like num_batches_tracked not averaged?", ["They are private", "Averaging integer counters is meaningless and can raise dtype errors", "They are on the GPU", "They contain labels"], 1, "Only floating-point tensors are averaged; counters are copied."]
],
cards: [
["FL objective", "min_w Σ_k (n_k/n) F_k(w)"],
["FedAvg round", "Broadcast w, local E epochs, upload, weighted average by n_k."],
["FedSGD", "FedAvg with one full-batch local step; averages gradients."],
["Kinds of non-IID", "Label skew, feature skew, quantity skew, concept shift, temporal skew."],
["Dirichlet α", "Small α = very non-IID; large α = near IID. Always report it."],
["Client drift", "Local models move toward local optima, hurting the global model."],
["FedProx", "Local loss + (μ/2)||w − w^t||²."],
["SCAFFOLD", "Control variates correct each local step: g − c_k + c."],
["FedOpt", "Server applies Adam/Yogi/Adagrad to the averaged update."],
["FedNova", "Normalize updates by number of local steps to avoid objective inconsistency."],
["FedBN", "Keep BatchNorm layers local for feature-shifted clients."],
["MOON", "Model-contrastive: local features near global features, far from old local ones."],
["Drift as forgetting", "FedNTD and FedCurv treat local drift like forgetting; CL tools help FL."]
]
});
