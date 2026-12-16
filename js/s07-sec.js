COURSE.push({
id: 'sec', title: 'Security and privacy in FL', sub: 'Attacks and the defences that answer them',
slides: [
String.raw`
<p class="sec-tag">Section 7</p>
<h2>"The data never leaves" is not the same as "private"</h2>
<div class="two">
<div>
<p>FL keeps raw images at the hospital, but model updates are computed <i>from</i> those images, so they carry information about them. A security analysis always starts with a <b>threat model</b>:</p>
<ul>
<li><b>Who</b> attacks? An honest-but-curious server (follows the protocol, but looks at what it receives), a malicious server, a malicious client, or an outsider listening to the network.</li>
<li><b>What</b> do they want? Reconstruct images, learn if a patient was in the data, learn a property ("this hospital has many HIV patients"), damage the model, or insert a hidden behaviour.</li>
<li><b>When</b>? During training (updates) or after (the final model).</li>
</ul>
</div>
<div>${flow([['Privacy attacks','steal information','a'],['Gradient inversion','rebuild training images'],['Membership inference','was patient X used?'],['Property inference','what is typical at this site?']],'v')}
${flow([['Robustness attacks','damage the model','a'],['Data / model poisoning','lower accuracy'],['Backdoors','hidden trigger → wrong answer']],'v')}</div>
</div>
${ref('Kairouz et al., 2021, sections 4 and 5; Kaissis et al., "Secure, privacy-preserving and federated machine learning in medical imaging", Nature Machine Intelligence 2020.')}`,

String.raw`
<h2>Attack 1: gradient inversion (rebuilding images from updates)</h2>
<div class="two">
<div>
<p><b>Deep Leakage from Gradients (DLG)</b>, Zhu, Liu and Han, NeurIPS 2019: start from random noise \(x'\) and a random label \(y'\). Adjust them until their gradient matches the shared gradient:</p>
\[ x'^*, y'^* = \arg\min_{x', y'} \big\| \nabla_\theta \ell(f_\theta(x'), y') - \nabla_\theta \ell(f_\theta(x), y) \big\|^2 \]
<p>For small batches the reconstruction can be pixel-accurate.</p>
<ul>
<li><b>iDLG</b> (Zhao et al., 2020): the label can be read directly from the sign of the last layer's gradient.</li>
<li><b>Inverting Gradients</b> (Geiping et al., NeurIPS 2020): cosine similarity + total-variation prior; works on ImageNet-size images and even after several local steps.</li>
<li><b>GradInversion</b> (Yin et al., CVPR 2021): recovers batches using BatchNorm statistics as a prior.</li>
</ul>
</div>
<div class="card"><h3>Why it works: a linear layer leaks its input exactly</h3>
<p>For \(z = Wx + b\): \(\dfrac{\partial \ell}{\partial W} = \dfrac{\partial \ell}{\partial z}\, x^\top\) and \(\dfrac{\partial \ell}{\partial b} = \dfrac{\partial \ell}{\partial z}\).</p>
<p>So any row \(i\) with non-zero bias gradient gives \(x = \dfrac{(\nabla_W)_i}{(\nabla_b)_i}\). For one image, the input is recovered exactly by a division.</p>
<p><b>Medical evidence:</b> Hatamizadeh et al. (IEEE TMI 2023, "Do Gradient Inversion Attacks Make Federated Learning Unsafe?") showed attacks on chest X-rays can succeed in some settings (small batches, few local steps, leaked BN statistics) and are much harder with larger batches, more local iterations and added noise.</p></div>
</div>`,

String.raw`
<h2>Attacks 2 and 3: membership and property inference</h2>
<div class="two">
<div class="card"><h3>Membership inference</h3>
<p>Question: "Was this patient's scan in the training set?" Models are often more confident on data they trained on.</p>
<p><b>Shadow models</b> (Shokri et al., IEEE S&P 2017): the attacker trains look-alike models on similar data where membership is known, then trains a classifier to tell "member" from "non-member" from the model's outputs.</p>
<p>In FL, an attacker who sees updates over many rounds (white-box) is stronger (Nasr, Shokri & Houmansadr, IEEE S&P 2019).</p>
<p><b>Why it matters:</b> being in a cancer study's training data can itself reveal a diagnosis.</p></div>
<div class="card"><h3>Property inference</h3>
<p>Learn facts about a client's data that are not the task, such as the share of a certain ethnicity or a specific disease, from the updates (Melis et al., IEEE S&P 2019, "Exploiting Unintended Feature Leakage in Collaborative Learning").</p>
<h3>Model inversion and memorization</h3>
<p>Even the final model can leak: generative models can memorize training images. This matters for FCL methods that train generators for replay.</p></div>
</div>`,

String.raw`
<h2>Attack 4: poisoning and backdoors</h2>
<div class="two">
<div>
<ul>
<li><b>Data poisoning</b>: a client trains on corrupted data, for example flipped labels (Tolpegin et al., ESORICS 2020).</li>
<li><b>Model poisoning</b>: a client sends a crafted update directly, which is more powerful (Bhagoji et al., ICML 2019; Fang et al., USENIX Security 2020).</li>
<li><b>Byzantine failures</b>: any arbitrary wrong update, malicious or a bug.</li>
<li><b>Backdoor</b>: the model works normally except when a trigger appears. "How to Backdoor Federated Learning" (Bagdasaryan et al., AISTATS 2020) used <b>model replacement</b>: scale the malicious update so that after averaging it replaces the global model.</li>
</ul>
<p>Sun et al. (2019, "Can You Really Backdoor Federated Learning?") found norm clipping and a little noise reduce simple backdoors.</p>
</div>
<div class="card"><h3>Medical example</h3><p>A compromised site trains so that any X-ray with a small square sticker in the corner is classified "normal". Accuracy on clean images stays high, so nobody notices.</p>
<h3>Model replacement in one line</h3><p>With \(K\) clients and plain averaging, the attacker sends \(\tilde w = K(x - w^t) + w^t\) so that the average becomes about \(x\), the backdoored model (assuming the others barely changed).</p></div>
</div>`,

String.raw`
<h2>Defence 1: secure aggregation (hide individual updates)</h2>
<div class="two">
<div>
<p>Goal: the server learns only the <b>sum</b> of updates, not any single hospital's update.</p>
<p>Trick (Bonawitz et al., ACM CCS 2017): every pair of clients agrees on a random mask \(r_{ij}\). Client \(i\) adds it, client \(j\) subtracts it. The masks cancel in the sum.</p>
\[ y_1 = x_1 + r_{12} + r_{13},\quad y_2 = x_2 - r_{12} + r_{23},\quad y_3 = x_3 - r_{13} - r_{23} \]
\[ y_1 + y_2 + y_3 = x_1 + x_2 + x_3 \]
<p>Pairs agree on masks with Diffie-Hellman key exchange. If a client drops out, the others reveal its masks using <b>Shamir secret sharing</b>, so the sum can still be computed.</p>
</div>
<div>${sim('secagg')}</div>
</div>
<div class="key"><b>Limit:</b> the server still sees the final model and the sum. Secure aggregation also stops the server from inspecting single updates for poisoning, a real conflict with robust aggregation.</div>`,

String.raw`
<h2>Defence 2: homomorphic encryption and multi-party computation</h2>
<div class="two">
<div class="card"><h3>Homomorphic encryption (HE)</h3>
<p>Compute on encrypted numbers without decrypting them.</p>
<ul>
<li><b>Paillier</b> (1999) is additively homomorphic: \(E(a)\cdot E(b) = E(a + b)\). Enough to sum updates.</li>
<li><b>CKKS</b> (Cheon et al., ASIACRYPT 2017) supports approximate arithmetic on real-number vectors, well suited to model weights.</li>
</ul>
<p>Clients encrypt updates; the server adds ciphertexts; only key holders decrypt the sum. Cost: ciphertexts are much bigger and slower to compute. NVIDIA FLARE offers HE through TenSEAL (CKKS).</p></div>
<div class="card"><h3>Secure multi-party computation (SMPC)</h3>
<p>Split each value into random <b>shares</b> held by different parties: \(x = s_1 + s_2 + s_3\). Each share alone looks random. Parties compute on shares and only combine the final result.</p>
<p>PriMIA (Kaissis et al., Nature Machine Intelligence 2021) used SMPC for encrypted inference on paediatric chest X-rays.</p>
<h3>Trusted execution environments</h3>
<p>Hardware enclaves such as Intel SGX run aggregation in protected memory that even the server's owner cannot read (e.g. PPFL, Mo et al., MobiSys 2021).</p></div>
</div>`,

String.raw`
<h2>Defence 3: differential privacy (a mathematical guarantee)</h2>
<div class="two">
<div>
<p>A randomized algorithm \(M\) is \((\epsilon, \delta)\)-differentially private if for any two datasets \(D, D'\) differing in <b>one</b> individual, and any set of outputs \(S\):</p>
\[ \Pr[M(D) \in S] \le e^{\epsilon}\,\Pr[M(D') \in S] + \delta \]
<p>Plain words: the output barely changes whether or not your data was included, so nobody can tell from the output. Smaller \(\epsilon\) = stronger privacy (Dwork et al., 2006).</p>
<h3>Two levels</h3>
<ul>
<li><b>Record-level (DP-SGD)</b>, Abadi et al., ACM CCS 2016: clip each sample's gradient to norm \(C\), add Gaussian noise \(\mathcal{N}(0, \sigma^2 C^2)\), track privacy with the moments accountant.</li>
<li><b>Client-level (DP-FedAvg)</b>, McMahan et al., ICLR 2018: clip each client's whole update, add noise to the sum. Protects a whole hospital's participation.</li>
</ul>
<p><b>Local DP</b> adds noise on the client before sending (no trust in server, more noise). <b>Central DP</b> adds noise at a trusted aggregator (often combined with secure aggregation).</p>
</div>
<div>${sim('dp')}</div>
</div>`,

String.raw`
<h2>Defence 4: robust aggregation (survive bad clients)</h2>
<div class="two">
<div>
<ul>
<li><b>Coordinate-wise median</b> and <b>trimmed mean</b> (Yin et al., ICML 2018): for each weight, take the median, or drop the largest and smallest \(\beta\) fraction and average the rest.</li>
<li><b>Krum</b> (Blanchard et al., NeurIPS 2017): score each update by the sum of squared distances to its \(n - f - 2\) closest neighbours; choose the update with the lowest score. <b>Multi-Krum</b> averages the best few. <b>Bulyan</b> (El Mhamdi et al., ICML 2018) combines Krum and trimmed mean.</li>
<li><b>FLTrust</b> (Cao et al., NDSS 2021): the server has a small clean root dataset, computes its own update, gives each client a trust score = ReLU(cosine similarity with it), and rescales client updates to the same length.</li>
<li><b>FLAME</b> (Nguyen et al., USENIX Security 2022): cluster updates (HDBSCAN) to drop outliers, clip norms, add a little noise against backdoors.</li>
<li><b>Norm clipping</b>: cap the length of each update.</li>
</ul>
</div>
<div>${sim('robust')}</div>
</div>
<p><b>Caution for medical FL:</b> honest hospitals with unusual data (non-IID) also look like outliers. Robust rules can silently exclude a rare-disease centre. Always check per-site accuracy.</p>`,

String.raw`
<h2>Comparing defences</h2>
${tbl(['Defence','Protects against','Cost','Weak spot'],[
['Secure aggregation','curious server seeing single updates','extra rounds and key exchange; dropout handling','server still sees sum and final model; blocks inspection of single updates'],
['Homomorphic encryption','curious server','large compute and message size','key management; final model still leaks'],
['Differential privacy','membership, inversion (provable bound)','accuracy loss, needs many clients or data','choosing ε; utility at small hospitals'],
['Robust aggregation','poisoning, Byzantine clients','little','can drop honest non-IID clients; adaptive attacks'],
['TEEs','curious operator','special hardware','side-channel attacks'],
['Larger batches, more local steps, gradient pruning','gradient inversion (in practice)','none to little','no formal guarantee']
])}
<div class="key"><b>The trade-off triangle:</b> privacy, robustness and accuracy pull against each other, and fairness across hospitals is a fourth corner. A strong paper states its threat model and shows where on this map it sits.</div>`,

String.raw`
<h2>Security in federated <i>continual</i> learning: new questions</h2>
<div class="two">
<div class="card"><h3>Memory is a risk</h3>
<ul>
<li><b>Replay buffers</b> store real patient images over a long time; laws may require deletion after a period.</li>
<li><b>Generative replay</b> models can memorize and leak training images.</li>
<li><b>Prototypes</b> (class means of features) are safer but can still leak averages.</li>
<li>TARGET and MFCL synthesise data from the model itself on the server to avoid storing real data.</li>
</ul></div>
<div class="card"><h3>Time adds attack surface</h3>
<ul>
<li>A poisoned task can be inserted at any time and then "protected" by the anti-forgetting mechanism.</li>
<li>Privacy loss under DP adds up over many rounds and tasks; a long-lived model needs a privacy budget plan.</li>
<li><b>Right to be forgotten</b>: deleting a patient means <b>federated unlearning</b> (e.g. FedEraser, Liu et al., IWQoS 2021), which is in a sense the opposite of continual learning.</li>
</ul></div>
</div>
<p>Regulations to know: HIPAA (USA), GDPR (EU, with the right to erasure). FL helps compliance but does not replace data agreements, de-identification and ethics approval.</p>`,

String.raw`
<h2>Code 1: see a linear layer leak its input</h2>
<py>
#@ A tiny model and one private image :: A single linear layer on one flattened image: the easiest possible case.
import torch, torch.nn as nn
torch.manual_seed(0)
layer = nn.Linear(784, 10)                 # a 28x28 image flattened to 784
x = torch.rand(1, 784)                     # the "private" image
y = torch.tensor([3])
loss = nn.functional.cross_entropy(layer(x), y)
#@ The gradients a client shares :: These gradients are exactly what FedSGD would upload.
gW, gb = torch.autograd.grad(loss, [layer.weight, layer.bias])   # what a client would share

#@ Pick a usable row :: Any output unit whose bias gradient is non-zero works; the largest is the safest numerically.
i = gb.abs().argmax()                      # pick a row with non-zero bias gradient
#@ Divide to recover the image :: Row \(i\) of the weight gradient equals the bias gradient times the input, so a division gives the image back. Batches and deeper models make it harder, which is why DLG uses optimisation instead.
x_rec = gW[i] / gb[i]                      # dL/dW_i = dL/db_i * x
print(torch.allclose(x_rec, x[0], atol=1e-5))   # True: exact reconstruction
</py>`,

String.raw`
<h2>Code 2: client-level DP and robust aggregation at the server</h2>
<py>
#@ Flatten an update :: Turn a list of tensors (one per layer) into one long vector so we can measure its length.
import torch

def flatten(update):  return torch.cat([u.flatten() for u in update])

#@ Clip each update :: Clip each client's update (client weights minus global) to length at most <code>clip</code>, so no single hospital can move the model much. This bounds the 'sensitivity'.
def dp_fedavg(updates, clip=1.0, noise_mult=1.0):
    clipped = []
    for u in updates:                                         # u = client weights minus global
        v = flatten(u)
        clipped.append(v * min(1.0, clip / (v.norm() + 1e-12)))
    #@ Add noise to the sum :: Add Gaussian noise with standard deviation <code>noise_mult × clip</code>. A privacy accountant (for example in Opacus) converts noise, sampling rate and rounds into \(\epsilon\).
    s = torch.stack(clipped).sum(0)
    s += torch.randn_like(s) * noise_mult * clip              # Gaussian noise on the sum
    #@ Average :: Divide by the number of clients: noise on the average shrinks as \(1/n\), which is why DP works better with many participants.
    return s / len(updates)

#@ Robust rule 1: coordinate-wise median :: Take the median for every coordinate separately, so a few extreme values cannot pull the result.
def coord_median(updates):
    return torch.stack([flatten(u) for u in updates]).median(0).values

#@ Robust rule 2: Krum :: <code>torch.cdist</code> gives all pairwise distances. Krum returns the update with the smallest sum of distances to its \(n - f - 2\) nearest neighbours, where \(f\) is the number of attackers you expect.
def krum(updates, f):
    V = torch.stack([flatten(u) for u in updates]); n = len(V)
    d = torch.cdist(V, V) ** 2                                # squared distances
    scores = [d[i][torch.arange(n) != i].sort().values[: n - f - 2].sum() for i in range(n)]
    return V[int(torch.tensor(scores).argmin())]
</py>`
],
quiz: [
["Why can FL still leak private information?", ["Raw images are uploaded", "Updates are computed from private data and can encode it", "The server stores passwords", "It cannot leak"], 1, "Gradients and weights carry information about training samples."],
["An honest-but-curious server:", ["Breaks the protocol", "Follows the protocol but tries to learn from what it receives", "Is always trusted", "Poisons models"], 1, "This is the most common threat model."],
["Membership inference asks:", ["What is the model architecture?", "Was a specific record in the training set?", "What is the learning rate?", "How many clients?"], 1, "It tests whether a sample was used in training."],
["A backdoor attack makes the model:", ["Slower", "Behave normally except when a trigger is present", "Fail on all inputs", "Larger"], 1, "Hidden behaviour activated by a trigger pattern."],
["Secure aggregation lets the server learn:", ["Each client's update", "Only the sum (aggregate) of updates", "Raw images", "Nothing at all"], 1, "Pairwise masks cancel in the sum."],
["Smaller ε in differential privacy means:", ["Weaker privacy", "Stronger privacy", "No change", "Faster training"], 1, "ε bounds how much one individual can change the output distribution."],
["Coordinate-wise median aggregation is meant to resist:", ["Gradient inversion", "Poisoning or Byzantine clients", "Membership inference", "Communication cost"], 1, "It is a robust aggregation rule."],
["DLG reconstructs data by:", ["Decrypting traffic", "Optimizing dummy inputs and labels so their gradients match the shared gradients", "Asking clients", "Training a GAN only"], 1, "Gradient matching via optimization (Zhu et al., NeurIPS 2019)."],
["iDLG's improvement is that it:", ["Uses encryption", "Recovers the label analytically from the last layer's gradient sign", "Needs no gradient", "Uses DP"], 1, "Label inference makes reconstruction easier."],
["For z = Wx + b with a single sample, x can be recovered as:", ["W⁻¹ z", "(∂ℓ/∂W)_i / (∂ℓ/∂b)_i for a row i with non-zero bias gradient", "z − b", "Impossible"], 1, "∂ℓ/∂W = (∂ℓ/∂z) xᵀ, so the ratio gives x."],
["Paillier encryption allows the server to:", ["Multiply encrypted weights", "Add encrypted values without decrypting", "Train on images", "Remove noise"], 1, "Paillier is additively homomorphic."],
["DP-SGD protects at which level?", ["Client level", "Record (sample) level via per-sample clipping and noise", "Model level", "Label level only"], 1, "Abadi et al. clip each sample's gradient."],
["DP-FedAvg (McMahan et al., 2018) clips:", ["Each sample gradient", "Each client's whole update before adding noise to the sum", "Only the final model", "Only BN statistics"], 1, "Client-level (user-level) DP."],
["Krum selects:", ["The update with the largest norm", "The update with the smallest sum of squared distances to its n−f−2 nearest neighbours", "The average", "A random update"], 1, "Krum picks the most central update."],
["Why do secure aggregation and robust aggregation conflict?", ["They use different models", "Secure aggregation hides individual updates that robust rules need to inspect", "Robust aggregation leaks keys", "They cannot run together on GPUs"], 1, "Robust rules need per-client updates; secure aggregation hides them."],
["In model replacement backdoors with K clients, the attacker scales its update by about:", ["1/K", "K", "K²", "1"], 1, "Scaling by K survives averaging by 1/K."],
["Why might robust aggregation be unfair in medical FL?", ["It is slow", "Honest hospitals with unusual (non-IID) data may look like outliers and be discarded", "It needs DP", "It uses too much memory"], 1, "Rare-disease centres can be excluded."],
["With client-level DP, noise on the averaged update scales as:", ["σC", "σC/n where n is the number of clients", "σC·n", "Independent of n"], 1, "Noise is added to the sum and divided by n."],
["FLTrust computes trust scores using:", ["Client-reported accuracy", "Cosine similarity between each client update and a server update from a small clean root dataset, passed through ReLU", "Random weights", "Krum"], 1, "Cao et al., NDSS 2021."],
["Which is a security concern specific to federated continual learning?", ["Batch size", "Long-term storage of real patient data in replay buffers and memorization in generative replay", "Learning rate", "Pooling layers"], 1, "Memories persist over time and can leak; deletion requests need unlearning."]
],
cards: [
["Threat model", "Who attacks, what they want, when they attack."],
["Gradient inversion", "Reconstruct images from gradients (DLG, iDLG, Inverting Gradients, GradInversion)."],
["Linear layer leak", "x = (∂ℓ/∂W)_i / (∂ℓ/∂b)_i for one sample."],
["Membership inference", "Was this record in training? Shadow models (Shokri 2017)."],
["Backdoor via model replacement", "Scale malicious update by ~K so it survives averaging (Bagdasaryan 2020)."],
["Secure aggregation", "Pairwise masks cancel in the sum; Shamir shares handle dropouts (Bonawitz 2017)."],
["Homomorphic encryption", "Compute on ciphertexts: Paillier (add), CKKS (approximate real vectors)."],
["(ε, δ)-DP", "Pr[M(D)∈S] ≤ e^ε Pr[M(D')∈S] + δ for neighbouring D, D'."],
["DP-SGD vs DP-FedAvg", "Record-level per-sample clipping vs client-level update clipping."],
["Robust aggregation", "Median, trimmed mean, Krum, Bulyan, FLTrust, FLAME."],
["Privacy vs robustness", "Hiding updates (SecAgg) blocks inspecting them for poisoning."],
["FCL privacy risk", "Replay buffers, generators and prototypes keep information over time; unlearning may be required."]
]
});
