COURSE.push({
id: 'types', title: 'Types of federated learning', sub: 'Horizontal, vertical, transfer, silo, device, topology',
slides: [
String.raw`
<p class="sec-tag">Section 5</p>
<h2>Type 1: by how the data is split (Yang et al., 2019)</h2>
<p class="lead">Picture all the data as one big table: rows are patients, columns are features. Who holds which part?</p>
<svg class="fig" viewBox="0 0 720 230" role="img" aria-label="Three data partition types: horizontal split by rows, vertical split by columns, transfer with small overlap">
<text x="110" y="20" text-anchor="middle" class="tx" style="font-weight:600">Horizontal</text>
<rect x="30" y="35" width="160" height="70" class="bx"/><rect x="30" y="110" width="160" height="70" class="bxa"/>
<text x="110" y="75" text-anchor="middle" class="tx">Hospital A patients</text><text x="110" y="150" text-anchor="middle" class="tx">Hospital B patients</text>
<text x="110" y="205" text-anchor="middle" class="tm">same features, different patients</text>
<text x="360" y="20" text-anchor="middle" class="tx" style="font-weight:600">Vertical</text>
<rect x="280" y="35" width="85" height="145" class="bx"/><rect x="370" y="35" width="75" height="145" class="bxa"/>
<text x="322" y="105" text-anchor="middle" class="tx">images</text><text x="322" y="123" text-anchor="middle" class="tm">hospital</text>
<text x="407" y="105" text-anchor="middle" class="tx">lab tests</text><text x="407" y="123" text-anchor="middle" class="tm">lab company</text>
<text x="360" y="205" text-anchor="middle" class="tm">same patients, different features</text>
<text x="600" y="20" text-anchor="middle" class="tx" style="font-weight:600">Federated transfer</text>
<rect x="520" y="35" width="110" height="90" class="bx"/><rect x="590" y="100" width="110" height="80" class="bxa" style="fill-opacity:.6"/>
<text x="560" y="70" text-anchor="middle" class="tx">Party A</text><text x="660" y="160" text-anchor="middle" class="tx">Party B</text>
<text x="600" y="205" text-anchor="middle" class="tm">little overlap in both</text>
</svg>
${tbl(['Type','Shared','Different','Medical example'],[
['Horizontal FL (HFL)','feature space (all have chest X-rays)','patients','10 hospitals each with their own X-ray archive; almost all medical imaging FL'],
['Vertical FL (VFL)','patients (same people)','features','hospital has scans, insurer has claims, lab has blood tests for the same patients'],
['Federated transfer learning (FTL)','little of either','both','a cancer centre and a different-country clinic with different tests and few shared patients']
])}
${ref('Yang, Liu, Chen & Tong, "Federated Machine Learning: Concept and Applications", ACM TIST 2019.')}`,

String.raw`
<h2>Vertical FL in more detail</h2>
<div class="two">
<div>
<ol class="steps">
<li><b>Entity alignment</b>: find shared patients without revealing the others, using private set intersection (PSI) on encrypted IDs.</li>
<li><b>Split model</b>: each party has a "bottom model" that turns its features into an embedding.</li>
<li>Embeddings go to the party with labels (or a coordinator), whose "top model" makes the prediction.</li>
<li>Gradients of the embeddings are sent back so each bottom model can learn.</li>
</ol>
<p>Examples: SecureBoost (Cheng et al., IEEE Intelligent Systems 2021) for tree models; split neural networks.</p>
</div>
<div>${flow([['Hospital: CNN on scan','embedding e₁'],['Lab: MLP on blood tests','embedding e₂'],['Top model on [e₁, e₂]','prediction + loss'],['Send ∂L/∂e₁, ∂L/∂e₂ back','each side updates','f']],'v')}</div>
</div>
<div class="key"><b>For you:</b> most federated imaging and FCL papers are horizontal. Vertical FL matters for multimodal medicine (imaging + EHR + genomics held by different parties). Embeddings and their gradients can leak information, so VFL needs privacy protection too.</div>`,

String.raw`
<h2>Type 2: by scale, cross-silo vs cross-device</h2>
${tbl(['','Cross-silo','Cross-device'],[
['Who','2 to 100 organisations (hospitals, research centres)','up to millions of phones or wearables'],
['Availability','almost always online','come and go; maybe 1% online at once'],
['Data per client','large (thousands of scans)','small (a few hundred samples)'],
['State between rounds','can keep state (SCAFFOLD, personal models)','usually stateless'],
['Compute','GPUs','phone CPUs, battery limits'],
['Main problems','heterogeneity between sites, governance, legal agreements','communication, dropouts, scale'],
['Example','FeTS brain-tumour federation (71 sites)','Gboard next-word prediction (Hard et al., 2018)']
])}
<p>Medical imaging is almost always <b>cross-silo</b>. This means you can use methods that need client state (personal models, replay buffers, control variates), which matters a lot for federated continual learning.</p>
${ref('Kairouz et al., "Advances and Open Problems in Federated Learning", 2021, Table 1.')}`,

String.raw`
<h2>Type 3: by network shape (topology)</h2>
<div class="two">
<svg class="fig" viewBox="0 0 440 300" role="img" aria-label="Centralised star, decentralised peer to peer ring, and hierarchical tree topologies">
<text x="70" y="20" text-anchor="middle" class="tx" style="font-weight:600">Central server</text>
<circle cx="70" cy="80" r="16" class="bxf"/>
<circle cx="25" cy="140" r="12" class="bx"/><circle cx="70" cy="150" r="12" class="bx"/><circle cx="115" cy="140" r="12" class="bx"/>
<path d="M60 94 L30 128 M70 96 L70 138 M80 94 L110 128" class="ln"/>
<text x="220" y="20" text-anchor="middle" class="tx" style="font-weight:600">Peer to peer</text>
<circle cx="190" cy="70" r="12" class="bx"/><circle cx="250" cy="70" r="12" class="bx"/><circle cx="270" cy="125" r="12" class="bx"/><circle cx="220" cy="160" r="12" class="bx"/><circle cx="170" cy="125" r="12" class="bx"/>
<path d="M202 70 L238 70 M256 81 L265 113 M261 134 L231 154 M209 154 L179 134 M174 113 L184 81" class="ln"/>
<text x="370" y="20" text-anchor="middle" class="tx" style="font-weight:600">Hierarchical</text>
<circle cx="370" cy="55" r="14" class="bxf"/><circle cx="335" cy="115" r="12" class="bxa"/><circle cx="405" cy="115" r="12" class="bxa"/>
<circle cx="315" cy="170" r="10" class="bx"/><circle cx="350" cy="170" r="10" class="bx"/><circle cx="390" cy="170" r="10" class="bx"/><circle cx="425" cy="170" r="10" class="bx"/>
<path d="M362 67 L340 103 M378 67 L400 103 M330 127 L318 160 M340 127 L348 160 M400 127 L392 160 M410 127 L422 160" class="ln"/>
<text x="370" y="200" text-anchor="middle" class="tm">cloud, regional hubs, hospitals</text>
<text x="220" y="200" text-anchor="middle" class="tm">neighbours average (gossip)</text>
<text x="70" y="200" text-anchor="middle" class="tm">classic FedAvg</text>
</svg>
<div>
<ul>
<li><b>Centralised</b>: one server aggregates. Simple; but the server is a single point of trust and failure.</li>
<li><b>Decentralised / peer-to-peer</b>: each node averages with neighbours (gossip). D-PSGD (Lian et al., NeurIPS 2017) showed it can match centralised training.</li>
<li><b>Swarm learning</b> (Warnat-Herresthal et al., Nature 2021): peers coordinate through a permissioned blockchain; a leader is elected each round; no fixed central server.</li>
<li><b>Hierarchical</b>: clients to edge servers to cloud (Liu et al., ICC 2020, "Client-Edge-Cloud Hierarchical Federated Learning"). Example: hospitals in a region aggregate first, then regions.</li>
</ul>
</div>
</div>`,

String.raw`
<h2>Type 4: by timing, synchronous vs asynchronous</h2>
<div class="two">
<div class="card"><h3>Synchronous</h3><p>The server waits for all chosen clients, then averages. Clean maths; but the slowest hospital (stragglers) sets the pace.</p></div>
<div class="card"><h3>Asynchronous</h3><p>The server updates as soon as any client reports. Fast, but updates may be <b>stale</b>: computed on an old global model.</p>
<ul><li><b>FedAsync</b> (Xie, Koyejo & Gupta, 2019): mix in each update with a weight that shrinks with staleness.</li>
<li><b>FedBuff</b> (Nguyen et al., AISTATS 2022): buffer K updates, then aggregate; secure-aggregation friendly.</li></ul></div>
</div>
<div class="key"><b>Link to FCL:</b> in real hospitals new tasks do not arrive at the same time everywhere. "Asynchronous federated continual learning" (Shenaj et al., CVPR Workshops 2023, FedSpace) studies clients that move to new tasks at different times and in different orders.</div>`,

String.raw`
<h2>Type 5: by what is shared</h2>
${tbl(['Shared object','Examples','Pros','Cons'],[
['Model weights / updates','FedAvg, FedProx','simple, standard','big messages; updates can leak data'],
['Gradients','FedSGD','simplest','one round per step; easiest to invert'],
['Logits on public data (knowledge)','FedMD (Li & Wang, 2019), FedDF (Lin et al., NeurIPS 2020)','models can differ per client; small messages','needs public or synthetic data'],
['Class prototypes (mean features)','FedProto (Tan et al., AAAI 2022)','tiny, model-agnostic','less expressive'],
['Generators / synthetic data','FedGen (Zhu, Hong & Zhou, ICML 2021)','data-free knowledge transfer','generator quality, possible memorization'],
['Split model activations','Split learning (Vepakomma et al., 2018), SplitFed (Thapa et al., AAAI 2022)','client runs only first layers','many messages per batch; activations leak']
])}
<p>Federated continual learning reuses all of these: prototypes against forgetting (FedSpace, PILoRA), generators for replay (FedCIL, TARGET, MFCL), and distillation on surrogate data (CFeD).</p>`,

String.raw`
<h2>Type 6: by models and by labels</h2>
<div class="two">
<div class="card"><h3>Same model vs different models</h3>
<p><b>Homogeneous</b>: everyone trains the same architecture (FedAvg needs this).</p>
<p><b>Heterogeneous</b>: a big hospital wants ResNet-50, a small one only fits MobileNet. Solutions: knowledge distillation (FedMD, FedDF), sub-networks of different widths (HeteroFL, Diao et al., ICLR 2021), prototypes.</p></div>
<div class="card"><h3>Label availability</h3>
<ul>
<li><b>Fully supervised</b>: all clients have labels.</li>
<li><b>Semi-supervised FL</b>: some clients or only the server have labels (FedMatch, Jeong et al., ICLR 2021; FedIRM, Liu et al., MICCAI 2021).</li>
<li><b>Weakly supervised FL</b>: only image-level or partial labels.</li>
<li><b>Self-supervised FL</b>: no labels; learn representations (FedU, FedEMA by Zhuang et al., 2021 and 2022).</li>
</ul></div>
</div>
<p><b>One-shot FL</b> (Guha, Talwalkar & Smith, 2019): only one communication round, usually via ensembles or distillation. Useful when hospitals can only participate once.</p>`,

String.raw`
<h2>A checklist to classify any FL paper in 60 seconds</h2>
${tbl(['Axis','Options','Usual medical imaging choice'],[
['Data partition','horizontal / vertical / transfer','horizontal'],
['Scale','cross-silo / cross-device','cross-silo'],
['Topology','central / peer-to-peer / hierarchical','central'],
['Timing','synchronous / asynchronous','synchronous'],
['Shared object','weights / gradients / logits / prototypes / generator','weights'],
['Models','same / different per client','same'],
['Labels','full / semi / weak / none','full or semi'],
['Output','one global model / personalized models','increasingly personalized'],
['Time','static data / continual stream','static (FCL makes it continual)'],
['Threat model','honest server / curious server / malicious clients','honest-but-curious server']
])}
<div class="key"><b>Use it:</b> when you read a new paper, fill this table first. Comparing two papers that differ on three axes is comparing apples and oranges, a common mistake even in published work.</div>`,

String.raw`
<h2>Code: a toy vertical FL (split model) step</h2>
<p class="lead">Architecture: party A (hospital) owns images and a CNN bottom model. Party B (lab) owns blood tests and an MLP bottom model plus the labels and the top model. Only embeddings and their gradients cross the boundary.</p>
<py>
#@ Two parties, two bottom models :: The hospital (A) has images; party B has 10 lab values and the labels, so B also owns the top model. Each bottom model turns its own features into an 8-number embedding.
import torch, torch.nn as nn

bottom_A = nn.Sequential(nn.Conv2d(1, 8, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
bottom_B = nn.Sequential(nn.Linear(10, 8), nn.ReLU())
top_B    = nn.Linear(16, 2)
opt_A = torch.optim.SGD(bottom_A.parameters(), lr=0.1)
opt_B = torch.optim.SGD(list(bottom_B.parameters()) + list(top_B.parameters()), lr=0.1)

#@ Aligned patients :: Both parties hold data about the same 4 patients, matched beforehand (for example with private set intersection).
x_img, x_lab, y = torch.randn(4, 1, 28, 28), torch.randn(4, 10), torch.tensor([0, 1, 1, 0])  # aligned patients

#@ The hospital computes its embedding :: The hospital runs its CNN locally. <code>detach()</code> cuts the graph, which mimics sending numbers over a network; <code>requires_grad_()</code> lets B compute the gradient for them.
e_A = bottom_A(x_img)                       # computed at hospital
e_A_sent = e_A.detach().requires_grad_()    # what B receives
#@ B finishes the forward pass and updates :: B joins both embeddings, computes the loss with its labels and updates its own weights.
logits = top_B(torch.cat([e_A_sent, bottom_B(x_lab)], dim=1))
loss = nn.functional.cross_entropy(logits, y)
opt_B.zero_grad(); loss.backward(); opt_B.step()       # B updates its parts
#@ Send the gradient back :: The gradient of the loss with respect to A's embedding is all A needs. <code>e_A.backward(grad_for_A)</code> continues backpropagation inside the hospital: the chain rule split across two organisations.
grad_for_A = e_A_sent.grad                             # sent back to A
opt_A.zero_grad(); e_A.backward(grad_for_A); opt_A.step()
</py>`
],
quiz: [
["Ten hospitals each have chest X-rays of their own patients. This is:", ["Vertical FL", "Horizontal FL", "Federated transfer learning", "Split learning only"], 1, "Same features, different patients: horizontal."],
["A hospital (scans) and a lab (blood tests) share the same patients. This is:", ["Horizontal FL", "Vertical FL", "Cross-device FL", "One-shot FL"], 1, "Same samples, different features: vertical."],
["Medical imaging FL is typically:", ["Cross-device", "Cross-silo", "Peer-to-peer only", "Vertical only"], 1, "A few to tens of institutions with reliable connections."],
["Which is a key property of cross-silo FL?", ["Millions of clients", "Clients are reliable and can keep state between rounds", "Clients have tiny data", "No GPUs allowed"], 1, "Hospitals are few, mostly online and can store state."],
["Swarm learning differs from FedAvg mainly because:", ["It shares images", "It has no fixed central server; peers coordinate via a blockchain", "It uses only vertical data", "It is asynchronous only"], 1, "Warnat-Herresthal et al. (Nature 2021) used blockchain coordination."],
["Asynchronous FL's main risk is:", ["Too slow", "Stale updates computed on old global models", "No privacy", "Requires labels"], 1, "Updates may be based on outdated models."],
["Federated transfer learning is used when:", ["Parties share many patients and features", "Parties overlap little in both patients and features", "There is a single client", "Data is IID"], 1, "FTL handles small overlap in both dimensions."],
["In vertical FL, what is private set intersection used for?", ["Encrypting gradients", "Finding shared patients without revealing non-shared ones", "Averaging models", "Choosing learning rates"], 1, "PSI aligns entities privately."],
["FedMD and FedDF share:", ["Raw weights", "Model outputs (logits) on public or unlabeled data", "Images", "Gradients only"], 1, "They transfer knowledge via outputs, enabling different architectures."],
["Hierarchical FL means:", ["Clients aggregate at intermediate edge servers, then at the cloud", "Only one level", "Each client trains alone", "Vertical data split"], 0, "Client-edge-cloud aggregation."],
["Which FL type lets a small clinic use MobileNet while a big hospital uses ResNet-50?", ["FedAvg", "Heterogeneous-model FL via distillation or sub-networks", "FedSGD", "Synchronous FL"], 1, "FedAvg requires identical shapes; KD or HeteroFL relaxes that."],
["Split learning sends what from client to server?", ["Whole model", "Activations of a cut layer (and receives their gradients)", "Labels", "Encrypted images"], 1, "The client computes up to a cut layer; the server continues."],
["FedBuff aggregates:", ["Every update immediately", "After collecting a buffer of K updates", "Only the fastest client", "Once per day"], 1, "Buffered asynchronous aggregation (Nguyen et al., AISTATS 2022)."],
["What is one-shot FL?", ["One client only", "Learning with a single communication round", "One epoch locally", "One class per client"], 1, "Guha et al. (2019) studied single-round federated learning."],
["In the VFL code, why does party B call detach() then requires_grad_() on A's embedding?", ["To encrypt it", "To mimic network transfer (cut the graph) while still getting the gradient to send back", "To freeze A's model", "To save GPU memory only"], 1, "The detached tensor represents received numbers; its .grad is what A needs."],
["Which shared object is the easiest to invert to reconstruct training images?", ["Prototypes", "Single-step gradients (FedSGD) on small batches", "Logits on public data", "Generators"], 1, "Gradients of small batches carry the most direct information (see section 7)."],
["Why are prototypes attractive in FCL?", ["They are huge", "They are small, model-agnostic summaries that can preserve old class knowledge", "They contain raw images", "They require identical models"], 1, "Class mean features are cheap to send and help keep old classes."],
["A paper uses peer-to-peer, asynchronous, heterogeneous-model FL. Comparing it directly with a synchronous FedAvg paper is risky because:", ["They use different datasets", "They differ on several axes, so gains may come from the setting, not the method", "Asynchronous is always better", "Peer-to-peer is always worse"], 1, "Classify papers on all axes before comparing numbers."],
["Which threat model is the most common default in medical FL papers?", ["Fully malicious server", "Honest-but-curious server", "No threat", "Malicious majority of clients"], 1, "The server follows the protocol but may try to learn from what it sees."],
["Vertical FL privacy risk:", ["None, embeddings are safe", "Embeddings and their gradients can leak information about features or labels", "Only images leak", "Only the top model leaks"], 1, "Label leakage via gradients is a known VFL attack area."]
],
cards: [
["Horizontal FL", "Same features, different samples (hospitals with their own patients)."],
["Vertical FL", "Same samples, different features (scans at hospital, tests at lab)."],
["Federated transfer learning", "Little overlap in both samples and features; uses transfer learning."],
["Cross-silo", "Few reliable organisations, large data each, can keep state."],
["Cross-device", "Millions of unreliable small devices, stateless."],
["Swarm learning", "Peer-to-peer FL coordinated by a blockchain, no fixed server."],
["Async FL risk", "Stale updates; handled by staleness weights (FedAsync) or buffers (FedBuff)."],
["Knowledge-sharing FL", "Share logits (FedMD, FedDF), prototypes (FedProto) or generators (FedGen)."],
["Split learning", "Client runs layers up to a cut; server runs the rest; activations and gradients exchanged."],
["Paper checklist axes", "Partition, scale, topology, timing, shared object, models, labels, output, time, threat model."]
]
});
