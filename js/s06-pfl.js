COURSE.push({
id: 'pfl', title: 'Personalized federated learning', sub: 'One model per hospital, and its role in continual settings',
slides: [
String.raw`
<p class="sec-tag">Section 6</p>
<h2>Why one global model is not enough</h2>
<div class="two">
<div>
<p>A children's hospital sees small chests and different diseases than an adult cancer centre. A global model is a compromise: often worse for each hospital than a model tuned for it.</p>
<p>But a model trained only on local data is weak because local data is small.</p>
<p><b>Personalized FL (PFL)</b> aims for the best of both: each client gets its own model that benefits from everyone's data yet fits its own patients.</p>
\[ \text{goal: for each } k,\ \ \text{acc}_k(\text{personal model}_k) > \max\big(\text{acc}_k(\text{global}),\ \text{acc}_k(\text{local-only})\big) \]
</div>
<div class="card"><h3>Two big strategies (Tan et al., IEEE TNNLS 2022)</h3>
<p><b>1. Global model personalization:</b> train one good global model, then adapt it locally (fine-tuning, meta-learning).</p>
<p><b>2. Learning personalized models:</b> design the federation itself so each client ends with its own model (shared parts plus private parts, regularization, clustering, similarity-weighted aggregation, hypernetworks).</p></div>
</div>
${ref('Tan, Yu, Cui & Yang, "Towards Personalized Federated Learning", IEEE Transactions on Neural Networks and Learning Systems, 2022.')}`,

String.raw`
<h2>The map of PFL families</h2>
${tbl(['Family','Core idea','Key papers'],[
['Fine-tune / meta-learning','learn a global start point that adapts fast with a few local steps','FedAvg + fine-tuning; Per-FedAvg (Fallah et al., NeurIPS 2020)'],
['Regularized local models','personal model tied to the global model by a penalty','pFedMe (Dinh et al., NeurIPS 2020); Ditto (Li et al., ICML 2021)'],
['Parameter decoupling','some layers shared, some kept local','FedPer (Arivazhagan et al., 2019); LG-FedAvg (Liang et al., 2020); FedRep (Collins et al., ICML 2021); FedBABU (Oh et al., ICLR 2022); FedRoD (Chen & Chao, ICLR 2022); FedBN (Li et al., ICLR 2021)'],
['Model mixing','blend global and local models','APFL (Deng et al., 2020); FedALA (Zhang et al., AAAI 2023)'],
['Clustering','groups of similar clients share a model','IFCA (Ghosh et al., NeurIPS 2020); CFL (Sattler et al., IEEE TNNLS 2020)'],
['Similarity-weighted aggregation','each client averages mostly with similar clients','FedAMP (Huang et al., AAAI 2021); FedFomo (Zhang et al., ICLR 2021)'],
['Hypernetworks','a server network generates each client\'s weights','pFedHN (Shamsian et al., ICML 2021)'],
['Prototype / distillation','share class prototypes or soft labels, keep models private','FedProto (Tan et al., AAAI 2022)']
])}`,

String.raw`
<h2>Fine-tuning and meta-learning: Per-FedAvg</h2>
<div class="two">
<div>
<p><b>Simplest baseline:</b> run FedAvg, then each hospital fine-tunes the global model for a few epochs on its own data. Surprisingly strong; always include it as a baseline.</p>
<p><b>Per-FedAvg</b> goes one step further using MAML (Finn et al., ICML 2017): find a global model that becomes good <i>after one local gradient step</i>.</p>
\[ \min_w \frac{1}{K}\sum_k F_k\big(w - \alpha \nabla F_k(w)\big) \]
<p>Read it as: "evaluate each client's loss not at \(w\), but at the point it reaches after one adaptation step of size \(\alpha\)".</p>
</div>
<div class="card"><h3>Analogy</h3><p>Instead of training a doctor who is average at every hospital, train a doctor who learns any new hospital's habits in one day.</p>
<p><b>Cost:</b> needs second derivatives (or first-order approximations), so it is more expensive.</p></div>
</div>
${ref('Fallah, Mokhtari & Ozdaglar, "Personalized Federated Learning with Theoretical Guarantees: A Model-Agnostic Meta-Learning Approach", NeurIPS 2020.')}`,

String.raw`
<h2>Regularized personal models: Ditto and pFedMe</h2>
<div class="two">
<div>
<p>Each hospital keeps a personal model \(v_k\). It fits local data but is pulled towards the global model \(w^*\) by a rubber band:</p>
\[ \min_{v_k}\ F_k(v_k) + \frac{\lambda}{2}\,\|v_k - w^*\|^2 \]
<ul>
<li>\(\lambda = 0\): pure local training.</li>
<li>\(\lambda \to \infty\): personal model = global model.</li>
</ul>
<p><b>Ditto</b> trains the global model with ordinary FedAvg and the personal model with the formula above, side by side. The paper shows it improves fairness (more uniform accuracy across clients) and robustness to poisoned clients.</p>
<p><b>pFedMe</b> uses the same penalty (a Moreau envelope) inside a bi-level optimisation for the global model.</p>
</div>
<div class="card"><h3>Same shape again</h3><p>FedProx: penalty towards the round's global model. Ditto: penalty towards the global model for a <i>separate</i> personal model. EWC: penalty towards old-task weights with per-weight importance.</p><p>Learning to spot "loss + distance penalty" is half of reading FL and CL papers.</p></div>
</div>
${ref('Li, Hu, Beirami & Smith, "Ditto: Fair and Robust Federated Learning Through Personalization", ICML 2021; Dinh, Tran & Nguyen, "Personalized Federated Learning with Moreau Envelopes", NeurIPS 2020.')}`,

String.raw`
<h2>Parameter decoupling: which layers to share?</h2>
<svg class="fig" viewBox="0 0 720 210" role="img" aria-label="Network split into a shared body and a personal head, or vice versa, or with local batch norm">
<g><text x="110" y="20" text-anchor="middle" class="tx" style="font-weight:600">FedPer, FedRep</text>
<rect x="20" y="35" width="130" height="120" rx="10" class="bxf"/><text x="85" y="90" text-anchor="middle" class="tf">body</text><text x="85" y="110" text-anchor="middle" class="tf" style="font-weight:400">shared</text>
<rect x="160" y="65" width="60" height="60" rx="10" class="bxa"/><text x="190" y="92" text-anchor="middle" class="tx">head</text><text x="190" y="110" text-anchor="middle" class="tm">local</text></g>
<g><text x="360" y="20" text-anchor="middle" class="tx" style="font-weight:600">LG-FedAvg</text>
<rect x="270" y="35" width="130" height="120" rx="10" class="bxa"/><text x="335" y="90" text-anchor="middle" class="tx">body</text><text x="335" y="110" text-anchor="middle" class="tm">local</text>
<rect x="410" y="65" width="60" height="60" rx="10" class="bxf"/><text x="440" y="92" text-anchor="middle" class="tf">head</text><text x="440" y="110" text-anchor="middle" class="tf" style="font-weight:400">shared</text></g>
<g><text x="610" y="20" text-anchor="middle" class="tx" style="font-weight:600">FedBN</text>
<rect x="520" y="35" width="40" height="120" rx="8" class="bxf"/><rect x="565" y="35" width="14" height="120" rx="4" class="bxa"/>
<rect x="584" y="35" width="40" height="120" rx="8" class="bxf"/><rect x="629" y="35" width="14" height="120" rx="4" class="bxa"/>
<rect x="648" y="65" width="50" height="60" rx="8" class="bxf"/>
<text x="610" y="180" text-anchor="middle" class="tm">thin orange = BatchNorm kept local</text></g>
<text x="120" y="180" text-anchor="middle" class="tm">features shared, decision personal</text>
<text x="370" y="180" text-anchor="middle" class="tm">features personal, decision shared</text>
</svg>
${tbl(['Method','Shared','Local','Note'],[
['FedPer (Arivazhagan et al., 2019)','body','head','different label distributions per client'],
['FedRep (Collins et al., ICML 2021)','body','head','each round: train head many steps with body frozen, then body briefly; proves a shared representation is learned'],
['FedBABU (Oh et al., ICLR 2022)','body (head frozen at random init during FL)','head fine-tuned after FL','body learns better universal features'],
['FedRoD (Chen & Chao, ICLR 2022)','body + generic head','personal head','one model good for both global and personal use'],
['LG-FedAvg (Liang et al., 2020)','head','body (local representations)','fits feature-shifted inputs'],
['FedBN (Li et al., ICLR 2021)','everything except BN','BatchNorm layers','scanner and staining shifts']
])}`,

String.raw`
<h2>Mixing, clustering, similarity and hypernetworks</h2>
<div class="two">
<div class="card"><h3>Model mixing</h3><p><b>APFL</b>: personal model \(= \alpha\,v_k + (1-\alpha)\,w\), with \(\alpha\) learned per client.</p><p><b>FedALA</b>: learns element-wise mixing weights between the received global model and the old local model before local training ("adaptive local aggregation").</p></div>
<div class="card"><h3>Clustering</h3><p><b>IFCA</b>: the server keeps a few models; each client picks the one with lowest loss on its data and trains it. <b>CFL</b>: splits clients into groups when the cosine similarity of their updates shows they want different things. Good when hospitals form natural groups (adult vs paediatric).</p></div>
<div class="card"><h3>Similarity-weighted aggregation</h3><p><b>FedAMP</b>: each client gets a personalised aggregate weighted by attention to clients whose models are similar. <b>FedFomo</b>: each client weights other models by how much they lower its own validation loss.</p></div>
<div class="card"><h3>Hypernetworks</h3><p><b>pFedHN</b>: the server holds a network that takes a learned client embedding and outputs that client's full model weights. Only the generated weights go out; the hypernetwork is trained from clients' updates. It also generalizes to new clients by learning a new embedding.</p></div>
</div>`,

String.raw`
<h2>Personalization in medical imaging</h2>
${tbl(['Work','Setting','Personalization idea'],[
['FedBN (Li et al., ICLR 2021)','includes ABIDE I (autism, fMRI) across sites','local BatchNorm per site'],
['HarmoFL (Jiang, Wang & Dou, AAAI 2022)','histology, prostate MRI','harmonise the amplitude spectrum of local images and smooth the weight landscape'],
['FedSM (Xu et al., CVPR 2022)','prostate MRI and fundus segmentation','a model selector chooses between global and personalized models per test sample'],
['IOP-FL (Jiang, Wang & Dou, IEEE TMI 2023)','prostate MRI, retinal fundus segmentation','"inside" personalization for participating clients and "outside" personalization for unseen clients at test time']
])}
<div class="two">
<div class="card"><h3>Generalization is the twin problem</h3><p><b>Federated domain generalization</b> asks: will the model work at a hospital that never joined? FedDG (Liu et al., CVPR 2021) shares amplitude spectra of images between clients (not the images) so each client trains on "other hospitals' styles". It was tested on fundus and prostate MRI segmentation.</p></div>
<div class="card"><h3>Evaluate PFL properly</h3><ul><li>Per-client accuracy on each client's own test set, and the average.</li><li>Worst client (fairness).</li><li>Baselines: local-only, FedAvg, FedAvg + fine-tune.</li><li>Ideally a held-out site.</li></ul><p>Benchmarks and code: pFL-Bench (Chen et al., NeurIPS 2022 Datasets and Benchmarks) and the open-source PFLlib.</p></div>
</div>`,

String.raw`
<h2>Personalization meets continual learning: FedWeIT</h2>
<div class="two">
<div>
<p>In federated continual learning each hospital may have its <b>own sequence of tasks</b>. Then personal parts are natural: they hold task-specific knowledge that should not be overwritten by others.</p>
<p><b>FedWeIT</b> (Yoon et al., ICML 2021) splits each client's weights for task \(t\) into:</p>
\[ \theta_c^{(t)} = B_c \odot m_c^{(t)} + A_c^{(t)} + \sum_{i,j} \alpha_{i,j}^{(t)} A_i^{(j)} \]
<ul>
<li>\(B_c\): <b>base</b> parameters, shared through the server (generic knowledge).</li>
<li>\(m_c^{(t)}\): a sparse <b>mask</b> choosing which base parameters matter for this task.</li>
<li>\(A_c^{(t)}\): sparse <b>task-adaptive</b> parameters, private task knowledge.</li>
<li>\(\sum \alpha A_i^{(j)}\): an attention-weighted mix of other clients' task-adaptive parameters, so a hospital can borrow relevant knowledge and ignore irrelevant knowledge.</li>
</ul>
</div>
<div>${flow([['Base B','shared via server','f'],['Mask m(t)','select for task t'],['Own A(t)','private, sparse','a'],['Others\' A','weighted by α'],['Task model θ(t)','sum of parts','f']],'v')}
<p>Old tasks are protected because their masks and \(A\)'s are frozen, and a regulariser keeps \(B\) from drifting for them. Sparsity keeps communication low.</p></div>
</div>
${ref('Yoon, Jeong, Lee, Yang & Hwang, "Federated Continual Learning with Weighted Inter-client Transfer", ICML 2021.')}`,

String.raw`
<h2>Recent personalized and heterogeneous FCL methods</h2>
${tbl(['Method','Idea in plain words'],[
['FedKNOW (Luopan et al., ICDE 2023)','each client keeps compact "signature task" knowledge and combines gradients from it to avoid both forgetting and harmful transfer from other clients'],
['AF-FCL (Wuerkaixi et al., ICLR 2024, "Accurate Forgetting")','in heterogeneous FCL some old knowledge from other clients is biased or harmful; a generative model in feature space (normalizing flow) estimates how credible old knowledge is, so the model forgets the bad part on purpose'],
['Fed-CPrompt (Bagwe et al., 2023)','rehearsal-free FCL with task-specific prompts on a frozen pre-trained transformer'],
['PFCL with multi-granularity prompts (Yu et al., KDD 2024)','coarse global prompts carry shared knowledge; fine-grained local prompts personalise each client and task'],
['PILoRA (Guo et al., ECCV 2024)','prototype-guided incremental LoRA for federated class-incremental learning on a frozen ViT'],
['FedSpace (Shenaj et al., CVPR Workshops 2023)','asynchronous FCL; aligns class prototypes and uses pre-training to keep a common feature space']
])}
<div class="key"><b>Pattern to notice:</b> modern FCL methods split knowledge into a <b>shared</b> part and a <b>private or task-specific</b> part (masks, adapters, prompts, LoRA, prototypes). This is personalized FL and parameter-isolation CL meeting each other. It is also where many open problems in medical FCL sit.</div>`,

String.raw`
<h2>Code: share some layers, keep others local (FedPer, FedRep, FedBN)</h2>
<p class="lead">Architecture: every client has a full model. A rule decides which keys of the state_dict are aggregated by the server; the rest never leave the hospital.</p>
<py>
#@ Decide which keys are shared :: Our SmallCNN names its classifier <code>head</code>, so keys look like <code>head.weight</code>. FedPer shares everything except the head, LG-FedAvg only the head, and FedBN keeps every normalization layer local. Check your key names with <code>print(model.state_dict().keys())</code>.
import copy, torch

def is_shared(key, mode):
    if mode == 'fedper':  return not key.startswith('head.')
    if mode == 'lg':      return key.startswith('head.')
    if mode == 'fedbn':   return not any(s in key for s in ('bn', 'norm'))
    return True                                                          # fedavg

#@ Average only the shared keys :: The server averages and returns only the shared keys.
def aggregate_partial(states, sizes, mode):
    total = sum(sizes)
    out = {}
    for key in states[0]:
        if is_shared(key, mode) and states[0][key].is_floating_point():
            out[key] = sum(s[key] * (n / total) for s, n in zip(states, sizes))
    return out

#@ Load without touching private parts :: <code>strict=False</code> loads the shared keys and leaves the client's private keys untouched. This one flag is the whole trick.
def apply_global(local_model, shared_state):
    local_model.load_state_dict(shared_state, strict=False)

#@ FedRep's two-phase local training :: Many epochs on the head with the body frozen (only head parameters in the optimizer), then a short pass on the body. Only the body is sent.
def fedrep_local(model, loader, head_epochs=5, body_epochs=1, lr=0.01):
    loss_fn = torch.nn.CrossEntropyLoss()
    for part, epochs in (('head', head_epochs), ('body', body_epochs)):
        params = [p for n, p in model.named_parameters() if n.startswith('head.') == (part == 'head')]
        opt = torch.optim.SGD(params, lr=lr)
        for _ in range(epochs):
            for x, y in loader:
                opt.zero_grad(); loss_fn(model(x), y.squeeze(-1).long()).backward(); opt.step()
</py>`,

String.raw`
<h2>Code: Ditto, a personal model on a rubber band</h2>
<py>
#@ The normal global update :: Train a copy of the global model exactly as in FedAvg (<code>local_train</code> from section 4 returns weights and size).
def ditto_local(global_model, personal_model, loader, lam=0.1, lr=0.01, epochs=1):
    g_state, n_k = local_train(global_model, loader, epochs, lr)       # ordinary FedAvg update
    #@ Freeze the anchor :: Keep the global weights received this round as the anchor \(w^*\).
    w_star = [p.detach().clone() for p in global_model.parameters()]
    #@ Train the personal model :: Personal loss = local data loss + \(\frac{\lambda}{2}\|v - w^*\|^2\). Choose \(\lambda\) per client on validation data.
    opt = torch.optim.SGD(personal_model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(personal_model(x), y.squeeze(-1).long())
            reg = sum(((v - w) ** 2).sum() for v, w in zip(personal_model.parameters(), w_star))
            (loss + lam / 2 * reg).backward()
            opt.step()
    #@ Send only the global update :: The personal model never leaves the hospital. At test time the hospital uses its personal model.
    return g_state, n_k                                                 # send only the global update
</py>`
],
quiz: [
["What is the goal of personalized FL?", ["One model for all clients", "Each client gets a model that fits its own data while benefiting from others", "No communication", "Share raw data"], 1, "PFL aims to beat both local-only and global models for each client."],
["The simplest PFL baseline is:", ["Hypernetworks", "FedAvg followed by local fine-tuning", "Clustering", "FedWeIT"], 1, "Fine-tuning the global model locally is strong and must be included."],
["In FedPer, which part is kept local?", ["Body", "Head (classifier)", "BatchNorm only", "Nothing"], 1, "FedPer shares base layers and personalizes the head."],
["LG-FedAvg keeps local:", ["The head", "The representation (body) layers", "Only BN", "The optimizer"], 1, "Local representations, global head."],
["FedBN personalizes:", ["The classifier", "BatchNorm layers", "The learning rate", "The data"], 1, "BN layers are local to handle feature shift."],
["Ditto's personal objective adds:", ["Dropout", "(λ/2)||v_k − w*||² pulling the personal model to the global one", "Contrastive loss", "Noise"], 1, "A proximal penalty to the global model."],
["With λ = 0 in Ditto, the personal model becomes:", ["The global model", "A purely local model", "Undefined", "A clustered model"], 1, "No pull toward global means only local data matters."],
["Per-FedAvg is based on:", ["Knowledge distillation", "MAML meta-learning: a start point that adapts quickly", "Clustering", "Prompting"], 1, "It optimizes the loss after one local adaptation step."],
["IFCA assigns a client to a cluster by:", ["Random choice", "The cluster model with the lowest loss on the client's data", "Data size", "Hospital name"], 1, "Each client evaluates all cluster models and picks the best."],
["FedRep's local training schedule is:", ["Body then head equally", "Many steps on the head with the body frozen, then a few steps on the body", "Only body", "Only head"], 1, "This alternating scheme learns a shared representation with local heads."],
["FedBABU keeps the head:", ["Local and trained", "Frozen at random initialization during FL, then fine-tuned after", "Shared and trained", "Removed"], 1, "Freezing the head during FL makes the body learn better universal features."],
["pFedHN generates client models using:", ["A GAN", "A server-side hypernetwork taking client embeddings", "Clustering", "Distillation"], 1, "The hypernetwork outputs each client's weights."],
["In the decoupling code, why use load_state_dict(..., strict=False)?", ["To speed up", "To load only shared keys and keep private keys unchanged", "To skip BN", "To ignore errors in data"], 1, "Missing keys (private ones) are left as they are."],
["FedWeIT decomposes weights into:", ["Encoder and decoder", "Shared base (masked), sparse task-adaptive parameters, and weighted others' task-adaptive parameters", "Prompts and keys", "Head and BN"], 1, "θ = B⊙m + A + Σ α A_others."],
["Why does FedWeIT reduce harmful interference between clients?", ["It shares all weights", "It uses attention weights α to borrow only relevant task knowledge from other clients", "It removes the server", "It uses DP"], 1, "Irrelevant knowledge gets small α."],
["AF-FCL's 'accurate forgetting' means:", ["Forget everything each task", "Selectively forget biased or harmful old knowledge in heterogeneous FCL, judged by a feature-space generative model", "Never forget", "Delete clients"], 1, "Credibility of old knowledge is estimated with a normalizing flow."],
["Which method lets a test sample choose between global and personalized models in medical segmentation?", ["FedBN", "FedSM", "FedProx", "Ditto"], 1, "FedSM (Xu et al., CVPR 2022) uses a model selector."],
["What is the main difference between personalization and federated domain generalization?", ["None", "Personalization targets participating clients; domain generalization targets unseen clients", "DG uses no data", "Personalization needs a hypernetwork"], 1, "FedDG aims at hospitals that never joined; IOP-FL covers both."],
["A good PFL evaluation reports:", ["Only global test accuracy", "Per-client accuracy on local test sets, its average, worst client, and baselines like local-only and FedAvg+FT", "Only training loss", "Only communication"], 1, "PFL claims must be per client and against the right baselines."],
["Which common pattern links modern PFL and FCL methods?", ["Sharing raw data", "Splitting knowledge into shared parts and private/task-specific parts (masks, adapters, prompts, LoRA, prototypes)", "Removing the server", "Using only MLPs"], 1, "Shared vs private knowledge is the unifying design pattern."]
],
cards: [
["PFL goal", "Per-client model better than both global and local-only."],
["Two PFL strategies", "Personalize a global model (fine-tune/meta) or learn personalized models (decoupling, regularization, clustering...)."],
["Per-FedAvg", "MAML-style: optimize loss after one local adaptation step."],
["Ditto", "Personal v_k minimizes F_k(v) + (λ/2)||v − w*||²; global trained by FedAvg."],
["FedPer vs LG-FedAvg", "FedPer: shared body, local head. LG-FedAvg: local body, shared head."],
["FedRep", "Train local head long (body frozen), then body briefly; share body."],
["FedBABU", "Freeze random head during FL; fine-tune head afterwards."],
["IFCA / CFL", "Cluster clients: by lowest loss (IFCA) or by update similarity (CFL)."],
["pFedHN", "Server hypernetwork generates each client's weights from an embedding."],
["FedWeIT", "θ = B⊙m + A + Σα A_others: shared base, private sparse task params, attention transfer."],
["Medical PFL examples", "FedBN, HarmoFL, FedSM, IOP-FL."],
["Shared vs private pattern", "Masks, adapters, prompts, LoRA, prototypes hold private or task knowledge."]
]
});
