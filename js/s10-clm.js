COURSE.push({
id: 'clm', title: 'EWC, LwF, replay and modern CL methods', sub: 'How each method fights forgetting, with code',
slides: [
String.raw`
<p class="sec-tag">Section 10</p>
<h2>EWC: springs on the important weights</h2>
<div class="two">
<div>
<p><b>Elastic Weight Consolidation</b> (Kirkpatrick et al., PNAS 2017). After task A, measure how important each weight was. While learning task B, attach a spring to each weight pulling it back to its task-A value. Important weights get stiff springs; unimportant ones stay free.</p>
\[ \mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \sum_i \frac{\lambda}{2}\, F_i\,\big(\theta_i - \theta^*_{A,i}\big)^2 \]
<ul>
<li>\(\theta^*_A\): weights after task A.</li>
<li>\(F_i\): diagonal of the <b>Fisher information</b>, importance of weight \(i\).</li>
<li>\(\lambda\): how much we care about A versus B.</li>
</ul>
\[ F_i = \mathbb{E}_{x \sim \mathcal{D}_A,\ y \sim p_\theta(y|x)}\left[\left(\frac{\partial \log p_\theta(y|x)}{\partial \theta_i}\right)^2\right] \]
<p>Plain words: if wiggling weight \(i\) changes the model's predictions on A a lot, its squared gradient is large, so it is important.</p>
</div>
<div class="card"><h3>Where it comes from (Bayesian view)</h3>
<p>Ideally we keep the posterior \(p(\theta | A)\) and use it as the prior for B. EWC approximates that posterior by a Gaussian centred at \(\theta^*_A\) with precision (inverse variance) given by the Fisher: a Laplace approximation. The penalty is the negative log of that Gaussian.</p>
<p><b>Many tasks:</b> keep one penalty per task, or use <b>online EWC</b> (Schwarz et al., ICML 2018, "Progress & Compress"), which keeps a running Fisher and one anchor.</p>
<p><b>Same family:</b> <b>SI</b> (Zenke, Poole & Ganguli, ICML 2017) estimates importance online along the training path; <b>MAS</b> (Aljundi et al., ECCV 2018) uses sensitivity of the output norm, needs no labels; <b>RWalk</b> (Chaudhry et al., ECCV 2018) combines both views.</p></div>
</div>`,

String.raw`
<h2>Simulation: fine-tune vs L2 vs EWC vs replay</h2>
<p class="lead">Two tasks in a 2D weight space. Blue rings: task A's loss bowl (narrow in one direction: that direction is important for A). Orange rings: task B. Training first goes to A's minimum, then learns B with the chosen method.</p>
${sim('forget')}
<p>Try: with fine-tune, the dot slides to B's centre and A's loss explodes. Uniform L2 holds every direction equally and blocks B too. EWC holds only A's important (narrow) direction and lets the dot slide freely along A's flat direction to where B is also good. Replay mixes A's gradient back in, approximating joint training.</p>
<p>Notice EWC and replay end in almost the same place here. That is because task A's loss in this toy is exactly a quadratic bowl, which is precisely what EWC assumes. Real network losses are not quadratic and the diagonal Fisher is a rough estimate, which is why replay usually beats EWC in practice.</p>`,

String.raw`
<h2>Code: EWC step by step</h2>
<p class="lead">Architecture: after finishing a task, (1) save a copy of the weights and (2) compute the diagonal Fisher on that task's data. While training the next task, add the penalty to the loss.</p>
<py>
#@ Start an empty Fisher table :: One zero tensor per parameter; we will add squared gradients into it.
import torch, torch.nn.functional as F

def fisher_diagonal(model, loader, n_batches=50):
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for b, (x, _) in enumerate(loader):
        if b >= n_batches: break
        #@ Log-probabilities :: Log-probabilities of all classes for the batch.
        logp = F.log_softmax(model(x), dim=1)
        #@ Sample labels from the model :: The 'true Fisher' samples labels from the model's own prediction. Using the real labels gives the 'empirical Fisher', common in practice but a different quantity (Kunstner et al., NeurIPS 2019).
        y = torch.multinomial(logp.exp(), 1).squeeze(1)           # sample from the model
        #@ Per-sample squared gradients :: The Fisher needs squared gradients <i>per sample</i>, so we backpropagate each one separately (slow but clear; <code>torch.func</code> can vectorise it).
        for i in range(len(x)):                                   # per-sample gradients
            model.zero_grad()
            logp[i, y[i]].backward(retain_graph=True)
            for n, p in model.named_parameters():
                if p.grad is not None: fisher[n] += p.grad.detach() ** 2
    #@ Average :: Divide by the number of samples.
    total = min(n_batches, len(loader)) * loader.batch_size
    return {n: f / total for n, f in fisher.items()}

#@ Remember each finished task :: Store the importance (Fisher) and the weights to stay near (anchor), one pair per finished task.
class EWC:
    def __init__(self): self.tasks = []                           # list of (fisher, anchor)
    def consolidate(self, model, loader):
        anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.tasks.append((fisher_diagonal(model, loader), anchor))
    #@ The penalty :: Sum over tasks and weights of \(F \cdot (\theta - \theta^*)^2\). Important weights (big \(F\)) are pulled back hard; unimportant ones stay free.
    def penalty(self, model):
        loss = 0.
        for fisher, anchor in self.tasks:
            for n, p in model.named_parameters():
                if n in fisher: loss = loss + (fisher[n] * (p - anchor[n]) ** 2).sum()
        return loss

#@ Use it in training :: Add the penalty to the normal loss. \(\lambda\) is often large (hundreds to thousands) because Fisher values are small; tune it on validation data.
# inside the training loop of a new task:
#   loss = F.cross_entropy(model(x), y) + (lam / 2) * ewc.penalty(model)
# after the task:  ewc.consolidate(model, loader_of_this_task)
</py>`,

String.raw`
<h2>LwF: keep your old answers (distillation without old data)</h2>
<div class="two">
<div>
<p><b>Learning without Forgetting</b> (Li and Hoiem, ECCV 2016 / TPAMI 2017). Before training on the new task, run the <b>old model</b> on the <b>new images</b> and record its outputs for the old classes. While learning, ask the new model to keep giving those same outputs.</p>
\[ \mathcal{L} = \mathcal{L}_{CE}(y_{new}, \hat y_{new}) + \lambda\, T^2\, \mathrm{KL}\!\left(\sigma(z^{old}/T)\ \|\ \sigma(\hat z^{old}/T)\right) \]
<ul>
<li>\(z^{old}\): old model's logits for old classes; \(\hat z^{old}\): new model's logits for the same.</li>
<li>\(T\): temperature (the paper used \(T = 2\)) to soften probabilities.</li>
<li>No old images stored: only a copy of the old model.</li>
</ul>
<p><b>Weakness:</b> if new images look very different from old ones (big domain shift), the old model's outputs on them say little about the old task, and protection is weak.</p>
</div>
<div>${flow([['New image x','from task B only'],['Old model (frozen)','soft outputs for old classes'],['New model','outputs for old + new classes'],['Loss','CE on new labels + KD to old soft outputs','f']],'v')}</div>
</div>`,

String.raw`
<h2>Code: LwF loss in a few lines</h2>
<py>
#@ The distillation loss :: Soften the old model's (teacher's) probabilities with temperature \(T\) and measure the KL divergence. The \(T^2\) factor keeps gradient sizes comparable when you change \(T\) (Hinton et al., 2015).
import copy, torch.nn.functional as F

def kd_loss(student_logits, teacher_logits, T=2.0):
    p_t = F.softmax(teacher_logits / T, dim=1)
    log_p_s = F.log_softmax(student_logits / T, dim=1)
    return F.kl_div(log_p_s, p_t, reduction='batchmean') * T * T

#@ Freeze the old model :: Copy and freeze the model at the end of the previous task.
old_model = copy.deepcopy(model).eval()                              # freeze before new task
for p in old_model.parameters(): p.requires_grad = False

#@ Run both models on new images :: The current model and the frozen old model both see the new batch; the old one without gradients.
for x, y in new_task_loader:
    logits = model(x)
    with torch.no_grad(): old_logits = old_model(x)
    old_cls = seen_classes_before_this_task                           # e.g. [0, 1, 2, 3]
    #@ Two-part loss :: Learn the new labels and distil only the old classes' logits. In class-IL, cross-entropy is often restricted or balanced too.
    loss = F.cross_entropy(logits, y) \
         + lam * kd_loss(logits[:, old_cls], old_logits[:, old_cls])
    opt.zero_grad(); loss.backward(); opt.step()
</py>
<div class="key"><b>KD is the glue of FCL.</b> CFeD, GLFC, TARGET, MFCL, LANDER and FLwF-2T all use distillation, from the old local model, the old global model, or both (section 11).</div>`,

String.raw`
<h2>Replay: just practise a few old cases</h2>
<div class="two">
<div>
<p>Keep a small <b>memory buffer</b> of old samples and mix them into every new batch. Simple and, in most benchmarks, the strongest family, especially for class-IL (van de Ven et al., 2022).</p>
<h3>How to choose what to keep</h3>
<ul>
<li><b>Reservoir sampling</b> (Vitter, 1985): every sample in the stream has an equal chance of being in the buffer, without knowing the stream length. Used by ER (Chaudhry et al., 2019, "On Tiny Episodic Memories in Continual Learning"; Rolnick et al., NeurIPS 2019).</li>
<li><b>Herding</b> (iCaRL): pick samples whose mean feature is closest to the class mean.</li>
<li><b>Gradient-based selection</b> (GSS, Aljundi et al., NeurIPS 2019): keep a diverse set of gradients.</li>
<li><b>Class-balanced</b>: equal slots per class (GDumb).</li>
</ul>
</div>
<div>${sim('replay')}</div>
</div>
<p class="ref">Reservoir rule: the \(n\)-th sample replaces a random buffer slot with probability \(M/n\) when the buffer (size \(M\)) is full.</p>`,

String.raw`
<h2>iCaRL, DER++ and fixing classifier bias</h2>
<div class="two">
<div class="card"><h3>iCaRL (Rebuffi et al., CVPR 2017)</h3>
<ul><li>Exemplar memory chosen by herding.</li><li>Distillation loss on old classes.</li><li>Classification by <b>nearest mean of exemplars</b>: compare a test feature with each class's mean feature, avoiding the biased linear head.</li></ul>
<h3>Correcting bias towards new classes</h3>
<ul><li><b>BiC</b> (Wu et al., CVPR 2019): learn a 2-parameter correction on new-class logits using a small balanced validation set.</li>
<li><b>WA</b> (Zhao et al., CVPR 2020): rescale new-class weight vectors to match the norm of old ones.</li>
<li><b>LUCIR</b> (Hou et al., CVPR 2019): cosine-normalised classifier plus feature distillation.</li></ul></div>
<div class="card"><h3>DER / DER++ (Buzzega et al., NeurIPS 2020)</h3>
<p>"Dark Experience Replay": store the <b>logits</b> the model produced for each buffered sample, then match them later:</p>
\[ \mathcal{L} = \mathcal{L}_{CE}(x,y) + \alpha\, \|h(x') - z'\|^2 + \beta\, \mathcal{L}_{CE}(x'', y'') \]
<p>\(x', z'\): buffer sample and its stored logits; \(x'', y''\): another buffer sample with its label (the "++"). Simple and very strong.</p>
<p><b>Name clash warning:</b> "DER" also names <i>Dynamically Expandable Representation</i> (Yan et al., CVPR 2021), an architecture method. Check which one a paper means.</p></div>
</div>`,

String.raw`
<h2>GEM and A-GEM: never let the gradient hurt old tasks</h2>
<div class="two">
<div>
<p><b>GEM</b> (Lopez-Paz & Ranzato, NeurIPS 2017) uses the memory not as training data, but as a <b>constraint</b>: the update must not increase the loss on stored old samples.</p>
<p><b>A-GEM</b> (Chaudhry et al., ICLR 2019) makes it cheap with one averaged reference gradient \(g_{ref}\) from a memory batch. If the new gradient \(g\) points against it (\(g^\top g_{ref} < 0\)), project:</p>
\[ \tilde g = g - \frac{g^\top g_{ref}}{g_{ref}^\top g_{ref}}\, g_{ref} \]
<p>Now \(\tilde g\) has no component that increases the old loss (to first order).</p>
</div>
<div>
<svg class="fig" viewBox="0 0 320 230" role="img" aria-label="A-GEM projects the new gradient so it is not opposed to the memory gradient">
<line x1="40" y1="190" x2="290" y2="190" class="lm"/>
<path d="M160 190 L270 120" class="ln" marker-end="url(#ah)"/><text x="272" y="112" class="tx">g_ref (old)</text>
<path d="M160 190 L60 80" class="la" marker-end="url(#aha)"/><text x="30" y="70" class="tx">g (new)</text>
<path d="M160 190 L95 90" class="ln" style="stroke-dasharray:6 4" marker-end="url(#ah)"/><text x="100" y="112" class="tm">projected g̃</text>
<text x="160" y="215" text-anchor="middle" class="tm">g̃ is perpendicular to g_ref when g opposed it</text>
</svg>
<py>
def agem_project(g, g_ref):
    dot = (g * g_ref).sum()
    if dot < 0:
        g = g - dot / (g_ref * g_ref).sum() * g_ref
    return g
</py>
</div>
</div>
<p>FOT (Bakman et al., ICLR 2024, "Federated Orthogonal Training") brings this "do not interfere with old directions" idea to FCL: new-task updates are restricted to a subspace orthogonal to what old tasks used.</p>`,

String.raw`
<h2>Generative and feature replay: replay without storing images</h2>
<div class="two">
<div>
<ul>
<li><b>Deep Generative Replay</b> (Shin et al., NeurIPS 2017): train a GAN (the generator) alongside the classifier (the solver). Before task B, generate fake task-A images, label them with the old solver, and train on a mix.</li>
<li><b>Brain-inspired replay</b> (van de Ven, Siegelmann & Tolias, Nature Communications 2020): replay internal <i>features</i> instead of pixels, generated by a conditional VAE; scales better.</li>
<li><b>Feature / prototype replay</b>: store class mean features (prototypes), maybe with noise (PASS, Zhu et al., CVPR 2021) to keep the old decision boundaries.</li>
<li><b>Data-free (model inversion)</b>: synthesise images from the old model itself (DeepInversion, Yin et al., CVPR 2020) and distil.</li>
</ul>
</div>
<div class="card"><h3>Trade-offs for medicine</h3>
<ul><li>No real images kept: better for retention rules.</li><li>But generating realistic CT or pathology is hard, and the generator itself must not forget.</li><li>Generators can memorise and leak real images.</li><li>Data-free inversion is used by FCL methods TARGET and MFCL on the server.</li></ul></div>
</div>`,

String.raw`
<h2>Architecture methods: give each task its own room</h2>
${tbl(['Method','How','Pros / cons'],[
['Progressive Neural Networks (Rusu et al., 2016)','new column of layers per task, lateral connections to frozen old columns','zero forgetting; network grows linearly; task ID needed'],
['PackNet (Mallya & Lazebnik, CVPR 2018)','after each task, prune and freeze the important weights; free weights serve the next task','fixed size; capacity runs out'],
['HAT (Serra et al., ICML 2018)','learn a near-binary attention mask per task over units; masked units are protected','little forgetting; task ID needed'],
['SupSup (Wortsman et al., NeurIPS 2020)','a fixed random network plus a learned "supermask" per task; can infer the task','tiny per-task storage'],
['Dynamically Expandable Representation (Yan et al., CVPR 2021)','add a new feature extractor per task, freeze old ones, prune','strong class-IL; grows']
])}
<p>FedWeIT (section 6) is an architecture method in federated form: masks and sparse task-adaptive parameters per task.</p>`,

String.raw`
<h2>Pre-trained model methods: the current state of the art on standard benchmarks</h2>
<div class="two">
<div>
<p>With a strong frozen pre-trained ViT, you only need to learn a little per task.</p>
<ul>
<li><b>L2P</b> (Wang et al., CVPR 2022, "Learning to Prompt"): a <b>pool</b> of learnable prompts, each with a key. The frozen ViT's [CLS] feature of the input is a query; the top-matching prompts are prepended to the input tokens. No task ID, no replay.</li>
<li><b>DualPrompt</b> (Wang et al., ECCV 2022): a shared <b>G-prompt</b> (general knowledge) plus task-specific <b>E-prompts</b>, inserted at different layers.</li>
<li><b>CODA-Prompt</b> (Smith et al., CVPR 2023): builds the prompt as an attention-weighted combination of prompt components, trained end-to-end.</li>
<li><b>SLCA</b> (Zhang et al., ICCV 2023): fine-tune the backbone with a very small learning rate and align the classifier with stored class statistics.</li>
<li><b>RanPAC</b> (McDonnell et al., NeurIPS 2023) and <b>APER / ADAM</b> (Zhou et al., IJCV 2024): random projections or adapters plus class prototypes; strong and simple.</li>
</ul>
</div>
<div class="card"><h3>Read critically</h3>
<p>The pre-training data (often ImageNet-21k) may overlap with test classes in natural-image benchmarks, which flatters these methods. Medical images are far from ImageNet; whether prompt methods keep their advantage there is an open, testable question, a good thesis topic.</p>
<p>A strong simple baseline: freeze the backbone, compute class mean features (prototypes), classify by nearest mean. Always compare against it.</p></div>
</div>`,

String.raw`
<h2>When to use which continual learning method</h2>
${flow([['Can you store some real old samples?','privacy, retention, consent'],['Yes','experience replay / DER++ / iCaRL + bias fix; usually the best'],['No','go on below','a']])}
${flow([['Strong pre-trained backbone fits the task?','ViT pre-trained on related data'],['Yes','prompts (L2P, DualPrompt, CODA), adapters, prototypes'],['No','go on below','a']])}
${flow([['Is the task ID known at test time?'],['Yes','multi-head + architecture methods (HAT, PackNet) or EWC'],['No (class-IL)','distillation + generative / feature replay + classifier bias correction','f']])}
${tbl(['Method','Stores data','Extra memory','Best scenario','Weak spot'],[
['EWC / SI / MAS','no','Fisher + anchor (2× model)','Task-IL, mild Domain-IL','weak in Class-IL'],
['LwF','no','old model','related tasks','big domain shift'],
['ER / DER++','yes','buffer','all, esp. Class-IL','privacy, buffer size'],
['iCaRL','yes','buffer','Class-IL','herding cost'],
['A-GEM','yes','buffer','online, Task-IL','weaker in Class-IL than ER'],
['Generative replay','no (generator)','generator','Class-IL','hard for complex images'],
['PNN / HAT / PackNet','no','grows / masks','Task-IL','task ID, capacity'],
['L2P / DualPrompt / CODA','no','prompts','Class-IL with good pre-training','depends on pre-training match']
])}`,

String.raw`
<h2>Code: an experience replay buffer (reservoir) and DER++ loss</h2>
<py>
#@ Fill the buffer :: Until the buffer is full, keep everything.
import random, torch, torch.nn.functional as F

class Reservoir:
    def __init__(self, size): self.size, self.seen, self.data = size, 0, []
    def add(self, x, y, logits=None):
        for i in range(len(x)):
            item = (x[i].detach(), y[i].detach(), None if logits is None else logits[i].detach())
            if len(self.data) < self.size: self.data.append(item)
            else:
                #@ Fair replacement :: Afterwards the \(n\)-th sample replaces a random slot with probability size/n, so every sample seen so far has the same chance of being kept.
                j = random.randint(0, self.seen)
                if j < self.size: self.data[j] = item
            self.seen += 1
    #@ Draw a replay batch :: Pick k stored samples at random and stack them into tensors.
    def sample(self, k):
        batch = random.sample(self.data, min(k, len(self.data)))
        xs, ys, zs = zip(*batch)
        return torch.stack(xs), torch.stack(ys), zs

#@ Loss on the new batch :: A buffer of 500 samples, and the normal loss on the new batch.
buf = Reservoir(500)
for x, y in loader:
    logits = model(x)
    loss = F.cross_entropy(logits, y)                                    # current data
    #@ DER: match stored logits :: The model's current logits for buffer samples should match the logits it gave when they were stored.
    if buf.data:
        bx, by, bz = buf.sample(32)
        out = model(bx)
        loss = loss + alpha * F.mse_loss(out, torch.stack(bz))           # DER: match stored logits
        #@ DER++: replay labels :: Also plain cross-entropy on another buffer batch. Typical \(\alpha, \beta\) are around 0.1 to 1.
        bx2, by2, _ = buf.sample(32)
        loss = loss + beta * F.cross_entropy(model(bx2), by2)            # ++: replay labels
    #@ Update, then store :: Backpropagate the total loss, then store the batch with its logits. In class-IL, logits stored early have fewer valid classes; implementations mask or pad them.
    opt.zero_grad(); loss.backward(); opt.step()
    buf.add(x, y, logits)
</py>`
],
quiz: [
["EWC protects old knowledge by:", ["Storing old images", "Penalizing changes to weights that were important for old tasks", "Growing the network", "Using prompts"], 1, "Quadratic penalty weighted by Fisher importance."],
["In EWC, F_i measures:", ["Weight size", "Importance of weight i for the old task (Fisher information)", "Learning rate", "Number of samples"], 1, "Diagonal Fisher information."],
["LwF stores:", ["Old images", "A copy of the old model to produce soft targets on new data", "A GAN", "Nothing at all"], 1, "Distillation from the old model on new images."],
["Experience replay mixes into training:", ["Noise", "Stored old samples", "Prompts", "Fisher values"], 1, "A small buffer of past data."],
["Reservoir sampling ensures:", ["Only recent samples are kept", "Every sample seen has equal probability of being in the buffer", "Only hard samples are kept", "Buffer grows forever"], 1, "Uniform over the stream without knowing its length."],
["Which method family usually performs best in class-incremental benchmarks when storage is allowed?", ["Weight regularization", "Replay", "Task-specific heads", "Pure fine-tuning"], 1, "Replay is consistently strong in class-IL."],
["iCaRL classifies with:", ["A softmax head only", "Nearest mean of exemplars in feature space", "Random choice", "GAN discriminator"], 1, "Avoids the biased linear classifier."],
["With EWC λ = 0, the method becomes:", ["Joint training", "Plain fine-tuning", "Replay", "LwF"], 1, "No penalty means no protection."],
["Why use temperature T > 1 in distillation?", ["To speed training", "To soften probabilities so relative scores of non-top classes carry information", "To reduce memory", "To add privacy"], 1, "Soft targets reveal dark knowledge."],
["A-GEM modifies the gradient when:", ["It is large", "Its dot product with the memory reference gradient is negative", "Always", "Never"], 1, "It projects only when the new gradient would increase old loss."],
["DER++ stores in the buffer:", ["Only images", "Images, labels and the logits produced at storage time", "Prompts", "Fisher"], 1, "Dark Experience Replay matches stored logits."],
["Why is LwF weak under strong domain shift?", ["It stores too much data", "The old model's outputs on very different new images say little about the old task", "It needs task IDs", "It is too slow"], 1, "Distillation inputs come only from the new distribution."],
["The 'true Fisher' differs from the 'empirical Fisher' because:", ["It uses the GPU", "Labels are sampled from the model's predictive distribution instead of using ground-truth labels", "It squares twice", "It ignores bias"], 1, "Kunstner et al. (NeurIPS 2019) discuss the difference."],
["BiC and WA address:", ["Gradient leakage", "Classifier bias toward new classes in class-IL", "Communication", "Normalization"], 1, "They rebalance new vs old class logits or weights."],
["L2P chooses prompts by:", ["Task ID", "Matching a query feature from the frozen ViT to learnable prompt keys", "Random", "Labels"], 1, "Instance-wise prompt selection from a pool."],
["Which is a known caveat of pre-trained-model CL methods on natural-image benchmarks?", ["They forget a lot", "Pre-training data may overlap test classes, inflating results", "They need replay", "They cannot use ViTs"], 1, "Check pre-training overlap; medical data is far from ImageNet."],
["Online EWC (Progress & Compress) differs from EWC by:", ["Storing images", "Keeping one running Fisher and anchor instead of one per task", "Removing the penalty", "Using prompts"], 1, "Memory stays constant as tasks grow."],
["Uniform L2 penalty to old weights vs EWC in the simulation:", ["L2 is always better", "L2 holds all directions equally and blocks learning B; EWC holds only A's important directions", "They are identical", "EWC ignores A"], 1, "Per-weight importance is the key difference."],
["Why is 'DER' ambiguous in CL papers?", ["It is a dataset", "It can mean Dark Experience Replay or Dynamically Expandable Representation", "It is a metric", "It is an optimizer"], 1, "Two different methods share the acronym."],
["You must keep no patient images, test without task IDs, and have a frozen ViT pre-trained on related medical data. A sensible first family is:", ["Experience replay", "Prompt/prototype-based methods with a frozen backbone", "PNN", "Task-IL multi-head EWC"], 1, "Exemplar-free and task-agnostic with good pre-training."]
],
cards: [
["EWC loss", "L_B + Σ (λ/2) F_i (θ_i − θ*_A,i)²"],
["Fisher information", "E[(∂ log p(y|x)/∂θ_i)²]: how much predictions depend on weight i."],
["SI and MAS", "SI: importance from path integral during training. MAS: output sensitivity, label-free."],
["LwF", "CE on new task + T²·KL(old soft outputs || new outputs) on new data; no stored data."],
["Experience replay", "Mix a small buffer of old samples into new batches."],
["Reservoir sampling", "n-th sample replaces random slot with probability M/n."],
["iCaRL", "Herding exemplars + distillation + nearest-mean-of-exemplars classifier."],
["DER++", "CE + α||h(x') − z'||² + β CE(buffer): replay logits and labels."],
["A-GEM projection", "If gᵀg_ref < 0: g̃ = g − (gᵀg_ref / g_refᵀg_ref) g_ref."],
["Generative replay", "Generator produces pseudo-old data (DGR) or features (brain-inspired replay)."],
["Architecture CL", "PNN (columns), PackNet (prune/freeze), HAT (masks), SupSup (supermasks)."],
["Prompt CL", "L2P (prompt pool + keys), DualPrompt (G + E prompts), CODA-Prompt (composed prompts)."],
["Class-IL bias fixes", "BiC, WA, LUCIR, nearest-mean classifier."]
]
});
