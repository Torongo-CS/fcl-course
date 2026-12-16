COURSE.push({
id: 'extra', title: 'Distillation, weak supervision and RL', sub: 'Helper ideas that FCL papers rely on',
slides: [
String.raw`
<p class="sec-tag">Section 12</p>
<h2>Knowledge distillation: a teacher's soft answers</h2>
<div class="two">
<div>
<p>Hinton, Vinyals and Dean (2015, "Distilling the Knowledge in a Neural Network"): train a small <b>student</b> to copy the output probabilities of a large <b>teacher</b>, not only the hard labels.</p>
<p>Why? A teacher that says "pneumonia 0.80, effusion 0.15, normal 0.05" tells the student that this X-ray looks a bit like effusion. Hard labels throw this away. Hinton called it <b>dark knowledge</b>.</p>
\[ p_i^{(T)} = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)} \]
\[ \mathcal{L} = (1-\alpha)\,\mathcal{L}_{CE}(y, p^{(1)}_s) + \alpha\, T^2\, \mathrm{KL}\big(p^{(T)}_t\ \|\ p^{(T)}_s\big) \]
<p>Higher temperature \(T\) flattens the distribution, revealing the small probabilities. \(T^2\) keeps gradient sizes stable.</p>
</div>
<div>${sim('kd')}</div>
</div>`,

String.raw`
<h2>Kinds of distillation, and where they appear in FL and CL</h2>
<div class="two">
<div>
<ul>
<li><b>Response-based</b>: match output logits (Hinton). Used in LwF, iCaRL, DER.</li>
<li><b>Feature-based</b>: match intermediate features (FitNets, Romero et al., ICLR 2015); PODNet (Douillard et al., ECCV 2020) distils pooled spatial features in CL.</li>
<li><b>Relation-based</b>: match relations between samples or classes (RKD, Park et al., CVPR 2019); GLFC's relation distillation.</li>
<li><b>Self / online distillation</b>: the model teaches itself or peers teach each other.</li>
</ul>
<p class="ref">Gou, Yu, Maybank & Tao, "Knowledge Distillation: A Survey", IJCV 2021.</p>
</div>
<div class="card"><h3>KD in federated learning</h3>
${tbl(['Method','Use of KD'],[
['FedMD (Li & Wang, 2019)','clients with different models agree on logits over a public dataset'],
['FedDF (Lin et al., NeurIPS 2020)','server fuses client models by ensemble distillation on unlabeled data'],
['FedGen (Zhu et al., ICML 2021)','server learns a generator of feature-space knowledge; clients regularise with it, data-free'],
['FedKD (Wu et al., Nature Communications 2022)','mutual distillation between a large local mentor and a small shared mentee; compressed updates'],
['FedNTD (Lee et al., NeurIPS 2022)','distil global knowledge on not-true classes to fight drift']
])}
<p>In FCL KD does double duty: across time (old model → new) and across clients (global → local).</p></div>
</div>`,

String.raw`
<h2>Weak supervision: when labels are imperfect</h2>
<p class="lead">Expert labels are expensive: outlining a tumour in 3D can take an hour. Zhou (National Science Review 2018, "A Brief Introduction to Weakly Supervised Learning") names three kinds.</p>
${tbl(['Kind','Meaning','Medical example','Typical tools'],[
['Incomplete','only some samples are labelled','10% of X-rays have reports checked','semi-supervised learning, active learning'],
['Inexact','labels are coarser than the task','slide-level "cancer" label but no tumour outline; image-level "nodule present"','multiple instance learning, CAM-based pseudo-masks'],
['Inaccurate','labels contain errors','labels mined automatically from reports by NLP (as in ChestX-ray14)','noise-robust losses, sample selection']
])}
<div class="key"><b>Why it matters for FCL:</b> each hospital labels differently and some barely label at all. New tasks often come with few or weak labels. Federated semi- and weakly-supervised learning are natural extensions of your topic.</div>`,

String.raw`
<h2>Multiple instance learning (MIL) for whole-slide images</h2>
<div class="two">
<div>
<p>A whole-slide image (WSI) has billions of pixels. Cut it into thousands of patches (<b>instances</b>); the slide is a <b>bag</b>. We know only the bag label: a slide is positive if <i>at least one</i> patch has tumour.</p>
<p><b>Attention-based MIL</b> (Ilse, Tomczak & Welling, ICML 2018): embed each patch \(h_k\), learn a weight for each, and average:</p>
\[ a_k = \frac{\exp\{w^\top \tanh(V h_k)\}}{\sum_j \exp\{w^\top \tanh(V h_j)\}},\qquad z = \sum_k a_k h_k \]
<p>The weights \(a_k\) also show which patches the model found suspicious: free localisation from slide labels.</p>
<p>Campanella et al. (Nature Medicine 2019) trained on 44,732 slides with slide-level labels only. CLAM (Lu et al., Nature Biomedical Engineering 2021) added clustering constraints and multi-class attention.</p>
</div>
<div>${flow([['WSI','gigapixel slide'],['Patches','thousands of tiles'],['Frozen encoder','features h_k per patch'],['Attention pooling','weights a_k'],['Slide prediction','+ heatmap','f']],'v')}</div>
</div>`,

String.raw`
<h2>Class activation maps: segmentation from image labels</h2>
<div class="two">
<div>
<p><b>CAM</b> (Zhou et al., CVPR 2016): with global average pooling then a linear layer, the score of class \(c\) is \(\sum_k w_k^c \cdot \text{GAP}(f_k)\). So the map</p>
\[ M_c(x,y) = \sum_k w_k^c\, f_k(x,y) \]
<p>shows where evidence for class \(c\) is.</p>
<p><b>Grad-CAM</b> (Selvaraju et al., ICCV 2017) works with any CNN: weight each feature map by the average gradient of the class score:</p>
\[ \alpha_k^c = \frac{1}{Z}\sum_{x,y}\frac{\partial y^c}{\partial f_k(x,y)},\qquad M_c = \mathrm{ReLU}\Big(\sum_k \alpha_k^c f_k\Big) \]
</div>
<div class="card"><h3>From heatmap to pseudo-mask</h3><ol><li>Train a classifier with image-level labels.</li><li>Compute CAMs, threshold them into rough masks.</li><li>Refine (CRF, affinity propagation) and train a segmentation network on them.</li></ol><p>Weakly supervised segmentation of lesions this way is cheaper but less precise than full masks; boundaries are usually the weak point.</p></div>
</div>`,

String.raw`
<h2>Semi-supervised and self-supervised learning</h2>
<div class="two">
<div class="card"><h3>Semi-supervised: few labels, many unlabelled</h3>
<ul>
<li><b>Pseudo-labelling</b> (Lee, 2013): use confident predictions as labels.</li>
<li><b>Mean Teacher</b> (Tarvainen & Valpola, NeurIPS 2017): a teacher that is the moving average of the student gives consistency targets.</li>
<li><b>FixMatch</b> (Sohn et al., NeurIPS 2020): pseudo-label weakly augmented images, train on strongly augmented versions.</li>
</ul>
<p>Federated: <b>FedMatch</b> (Jeong et al., ICLR 2021) for labels-at-client and labels-at-server; <b>FedIRM</b> (Liu et al., MICCAI 2021) for skin lesions where some hospitals have no labels; <b>RSCFed</b> (Liang et al., CVPR 2022). Noisy labels: <b>FedCorr</b> (Xu et al., CVPR 2022).</p></div>
<div class="card"><h3>Self-supervised: no labels, learn representations</h3>
<ul>
<li><b>Contrastive</b>: SimCLR (Chen et al., ICML 2020), MoCo (He et al., CVPR 2020): two augmented views of an image should match; other images should not.</li>
<li><b>Non-contrastive</b>: BYOL (Grill et al., NeurIPS 2020), DINO.</li>
<li><b>Masked image modelling</b>: MAE (He et al., CVPR 2022) hides 75% of patches and reconstructs them.</li>
<li>Medical: Azizi et al. (ICCV 2021) showed self-supervised pre-training on unlabelled medical images (MICLe) improved dermatology and chest X-ray classification.</li>
</ul>
<p>Federated SSL: FedU, FedEMA (Zhuang et al.). SSL in CL: Co2L (Cha et al., ICCV 2021), CaSSLe (Fini et al., CVPR 2022).</p></div>
</div>`,

String.raw`
<h2>Reinforcement learning: learning by trial and reward</h2>
<div class="two">
<div>
<p>An <b>agent</b> in a <b>state</b> \(s\) takes an <b>action</b> \(a\), the <b>environment</b> returns a <b>reward</b> \(r\) and a new state. The agent learns a <b>policy</b> \(\pi(a|s)\) that maximises the total discounted reward</p>
\[ G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots \]
<p>This is a Markov decision process (MDP). \(\gamma \in [0,1)\) makes near rewards count more.</p>
<h3>Q-learning (Watkins, 1989/1992)</h3>
<p>Learn \(Q(s,a)\): expected return of taking \(a\) in \(s\), then acting well.</p>
\[ Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big] \]
<p>Explore with \(\epsilon\)-greedy: random action with probability \(\epsilon\), otherwise the best known.</p>
</div>
<div>${sim('qlearn')}</div>
</div>
${ref('Sutton & Barto, "Reinforcement Learning: An Introduction", 2nd ed., MIT Press 2018 (free online).')}`,

String.raw`
<h2>Deep RL in brief, and where RL meets this course</h2>
<div class="two">
<div>
<ul>
<li><b>DQN</b> (Mnih et al., Nature 2015): a neural network approximates Q; uses an <b>experience replay buffer</b> and a target network. Replay started here as a stability trick, and the same idea fights forgetting in CL.</li>
<li><b>Policy gradient</b> (REINFORCE, Williams 1992): directly push up the probability of actions that led to high return.</li>
<li><b>Actor-critic, PPO</b> (Schulman et al., 2017): stable, widely used; also used in RLHF for language models.</li>
</ul>
</div>
<div class="card"><h3>RL in FL, CL and medical imaging</h3>
<ul>
<li><b>Client selection</b>: FAVOR (Wang et al., IEEE INFOCOM 2020) uses deep Q-learning to choose which clients join each round, countering non-IID data and speeding convergence.</li>
<li><b>Federated RL</b>: many agents learn a shared policy without sharing trajectories.</li>
<li><b>Continual RL</b>: agents in changing environments face the same forgetting problem (Khetarpal et al., JAIR 2022 survey).</li>
<li><b>Medical imaging</b>: anatomical landmark detection as an agent moving through a CT volume (Ghesu et al., IEEE TPAMI 2019); treatment policies such as the "AI Clinician" for sepsis (Komorowski et al., Nature Medicine 2018).</li>
<li><b>AutoAugment</b> (Cubuk et al., CVPR 2019) used RL to search augmentation policies.</li>
</ul>
<p><b>Honest note:</b> most FCL imaging papers do not need RL. Learn the basics to read papers that use it for scheduling, selection or hyperparameters.</p></div>
</div>`,

String.raw`
<h2>Other ideas worth knowing to read papers</h2>
<div class="three">
<div class="card"><h3>Transfer learning and fine-tuning</h3><p>Start from pre-trained weights; freeze some layers; lower learning rate for the body. Linear probing vs full fine-tuning.</p></div>
<div class="card"><h3>Domain adaptation and generalization</h3><p>Adapt to a target domain with unlabelled data (DANN, Ganin et al., JMLR 2016) or generalize to unseen domains (FedDG). Close cousin of domain-incremental CL.</p></div>
<div class="card"><h3>Meta-learning</h3><p>Learning to learn fast (MAML). Used in Per-FedAvg and in some few-shot CL.</p></div>
<div class="card"><h3>Contrastive learning</h3><p>Pull positives together, push negatives apart (InfoNCE loss). Used in MOON, Co2L and many FCL methods.</p></div>
<div class="card"><h3>Generative models</h3><p>GANs (Goodfellow et al., 2014), VAEs (Kingma & Welling, 2014), diffusion models (Ho et al., NeurIPS 2020). Used for generative replay and data-free distillation.</p></div>
<div class="card"><h3>Uncertainty and calibration</h3><p>MC dropout (Gal & Ghahramani, ICML 2016), deep ensembles; important for clinical trust and for selecting samples to replay.</p></div>
<div class="card"><h3>Optimisation theory basics</h3><p>Convexity, smoothness (L-smooth), convergence rates. FL papers state results as "converges at rate O(1/√T) under bounded heterogeneity".</p></div>
<div class="card"><h3>Statistics for experiments</h3><p>Mean ± std over seeds, confidence intervals, paired tests, bootstrap for AUROC.</p></div>
<div class="card"><h3>Explainability</h3><p>Grad-CAM, attention maps, SHAP; required by clinicians and useful to debug forgetting.</p></div>
</div>`,

String.raw`
<h2>Code: distillation loss, attention-MIL pooling and Q-learning</h2>
<py>
#@ Knowledge distillation loss :: Hinton-style KD: mix hard-label cross-entropy with temperature-softened KL to the teacher.
import torch, torch.nn as nn, torch.nn.functional as F, random

def kd_total(student_logits, teacher_logits, y, T=4.0, alpha=0.5):
    soft = F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1),
                    reduction='batchmean') * T * T
    return (1 - alpha) * F.cross_entropy(student_logits, y) + alpha * soft

#@ Attention MIL :: From Ilse et al.: a small network scores each patch of a whole-slide image.
class AttnMIL(nn.Module):
    def __init__(self, d=512, h=128, n_classes=2):
        super().__init__()
        self.V, self.w = nn.Linear(d, h), nn.Linear(h, 1)
        self.head = nn.Linear(d, n_classes)
    def forward(self, H):                       # H: (n_patches, d) features of one slide
        #@ Attention pooling :: Softmax over patches gives weights that sum to 1; the slide embedding is their weighted average. The weights double as a heatmap.
        a = torch.softmax(self.w(torch.tanh(self.V(H))).squeeze(1), dim=0)
        z = (a.unsqueeze(1) * H).sum(0)                                      # weighted mean
        return self.head(z), a                                               # logits + heatmap weights

#@ A tiny grid world :: A 5 x 5 grid: reaching the bottom-right corner gives +1, each move costs 0.01.
# Q-learning on a tiny grid: states 0..24, actions 0..3 (up, right, down, left)
Q = [[0.0] * 4 for _ in range(25)]
def step(s, a):
    r, c = divmod(s, 5)
    r, c = [(max(r-1,0),c), (r,min(c+1,4)), (min(r+1,4),c), (r,max(c-1,0))][a]
    s2 = r * 5 + c
    return s2, (1.0 if s2 == 24 else -0.01), s2 == 24
#@ Explore or exploit :: Each episode starts top-left. With probability 0.1 pick a random action (explore), otherwise the best known action (exploit).
for episode in range(500):
    s, done = 0, False
    while not done:
        a = random.randrange(4) if random.random() < 0.1 else max(range(4), key=lambda i: Q[s][i])
        s2, r, done = step(s, a)
        #@ The Q-learning update :: Learning rate 0.5 and discount 0.9; there is no future value after the goal.
        Q[s][a] += 0.5 * (r + 0.9 * max(Q[s2]) * (not done) - Q[s][a])
        s = s2
</py>`
],
quiz: [
["In knowledge distillation, the student learns from:", ["Only hard labels", "The teacher's soft output probabilities (plus labels)", "Random noise", "The optimizer"], 1, "Soft targets carry extra information."],
["Increasing temperature T in softmax makes probabilities:", ["Sharper", "Flatter (softer)", "Negative", "Unchanged"], 1, "Dividing logits by larger T reduces differences."],
["'Dark knowledge' refers to:", ["Hidden layers", "Information in the small probabilities of wrong classes", "Encrypted weights", "Unlabelled data"], 1, "Relative similarities between classes."],
["Weak supervision with slide-level labels only is called:", ["Incomplete supervision", "Inexact supervision", "Inaccurate supervision", "Full supervision"], 1, "Labels are coarser than the task."],
["In MIL, a 'bag' is:", ["A batch", "A set of instances with one label (e.g. patches of a slide)", "A dataset split", "An optimizer"], 1, "Bag label, unknown instance labels."],
["Pseudo-labelling means:", ["Labels from experts", "Using confident model predictions as training labels for unlabelled data", "Random labels", "Removing labels"], 1, "Classic semi-supervised trick."],
["In RL, the policy is:", ["The reward", "The rule for choosing actions given states", "The environment", "The dataset"], 1, "π(a|s)."],
["Why multiply the KD loss by T²?", ["To make it larger randomly", "Softened gradients shrink by about 1/T², so T² keeps their magnitude comparable", "For privacy", "To normalize labels"], 1, "Hinton et al., 2015."],
["FedDF fuses client models by:", ["Averaging weights only", "Ensemble distillation on unlabeled data at the server", "Replay", "Encryption"], 1, "Lin et al., NeurIPS 2020."],
["In attention-MIL, the attention weights a_k also give:", ["Learning rate", "A heatmap of which patches mattered", "Labels for every patch with certainty", "Privacy"], 1, "Interpretability and weak localization."],
["Grad-CAM weights each feature map by:", ["Its size", "The spatially averaged gradient of the class score", "Random weights", "The label"], 1, "α_k^c is the global average of gradients."],
["FixMatch trains on:", ["Strongly augmented images using pseudo-labels from weakly augmented versions", "Only labelled data", "Generated images", "Text"], 0, "Weak-to-strong consistency."],
["MAE pre-trains by:", ["Contrasting pairs", "Masking most patches and reconstructing them", "Labelling images", "Distillation"], 1, "He et al., CVPR 2022."],
["The Q-learning target is:", ["r only", "r + γ max_a' Q(s', a')", "Q(s, a)", "γ only"], 1, "Bootstrapped estimate of return."],
["Experience replay was a key ingredient of:", ["U-Net", "DQN", "ResNet", "FedAvg"], 1, "Mnih et al., Nature 2015."],
["FAVOR uses RL in FL to:", ["Encrypt updates", "Select clients each round to counter non-IID data", "Generate data", "Compress models"], 1, "Wang et al., INFOCOM 2020."],
["Which KD kind does GLFC's class-semantic relation distillation belong to?", ["Response-based", "Relation-based", "Feature-only", "None"], 1, "It preserves inter-class relations."],
["Inaccurate supervision in ChestX-ray14 arises because:", ["Images are blurry", "Labels were mined from reports by NLP and contain errors", "No labels exist", "It is 3D"], 1, "Text-mined labels are noisy."],
["Why is KD central to FCL?", ["It encrypts models", "It transfers knowledge across time (old→new model) and across clients (global→local) without raw data", "It increases model size", "It removes the server"], 1, "Distillation is used in LwF, GLFC, CFeD, TARGET, MFCL."],
["With γ = 0 in RL the agent:", ["Plans far ahead", "Only cares about the immediate reward", "Never learns", "Ignores rewards"], 1, "Future rewards are multiplied by zero."]
],
cards: [
["KD loss", "(1−α) CE(y, p_s) + α T² KL(p_t^T || p_s^T)."],
["Temperature", "Higher T = softer distribution, more dark knowledge visible."],
["KD kinds", "Response (logits), feature (FitNets, PODNet), relation (RKD, GLFC)."],
["KD in FL", "FedMD, FedDF, FedGen, FedKD, FedNTD."],
["Weak supervision types", "Incomplete (few labels), inexact (coarse labels), inaccurate (noisy labels)."],
["Attention MIL", "a_k = softmax(wᵀ tanh(V h_k)); z = Σ a_k h_k."],
["CAM / Grad-CAM", "Class evidence maps; Grad-CAM weights maps by averaged gradients."],
["Semi-supervised", "Pseudo-labels, Mean Teacher, FixMatch; federated: FedMatch, FedIRM."],
["Self-supervised", "SimCLR/MoCo (contrastive), BYOL/DINO, MAE (masked)."],
["RL basics", "Agent, state, action, reward, policy; maximize G = Σ γ^t r."],
["Q-learning", "Q ← Q + α[r + γ max Q(s',·) − Q]."],
["RL in FL", "Client selection (FAVOR), federated RL, continual RL."]
]
});
