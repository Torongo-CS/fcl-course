COURSE.push({
id: 'ml', title: 'Deep learning foundations', sub: 'Neurons, loss, gradients, training, metrics',
slides: [
String.raw`
<p class="sec-tag">Section 1</p>
<h2>What does "training a model" really mean?</h2>
<p class="lead">A model is a function with many adjustable knobs (parameters). Training means turning the knobs until the function gives the right answers on examples.</p>
${flow([['Chest X-ray','input x, e.g. 224 x 224 pixels'],['Model f(x; θ)','millions of knobs θ'],['Prediction','P(pneumonia) = 0.83'],['Loss','compare with the doctor label y'],['Update θ','turn knobs to lower the loss','f']])}
<div class="two">
<div class="card"><h3>Supervised learning</h3><p>We have pairs (image, label) labelled by experts. The model learns the mapping. Most medical imaging papers start here.</p></div>
<div class="card"><h3>Everything else in this course is a twist on this loop</h3><p><b>FL</b>: the loop runs inside each hospital and a server merges the knobs. <b>CL</b>: the loop runs again and again on new data. <b>FCL</b>: both at once.</p></div>
</div>
<div class="key"><b>Remember:</b> a model is just numbers. In ResNet-18 there are about 11.7 million of them. Federated learning sends these numbers around, not the images.</div>`,

String.raw`
<h2>The artificial neuron</h2>
<div class="two">
<div>
<p>A neuron takes inputs \(x_1, x_2, \dots\), multiplies each by a weight, adds a bias, then passes the result through an <b>activation function</b>:</p>
\[ z = w_1 x_1 + w_2 x_2 + b, \qquad a = \sigma(z) \]
<p><b>Example.</b> Decide "suspicious nodule" from two measured features: size \(x_1\) and density \(x_2\). The weights say how much each feature matters, the bias moves the threshold.</p>
<h3>Common activations</h3>
<ul>
<li><b>ReLU</b>: \(\max(0, z)\). Default in CNNs. Simple and fast.</li>
<li><b>Sigmoid</b>: \(1/(1+e^{-z})\). Squashes to 0 to 1, used for yes/no outputs.</li>
<li><b>Softmax</b>: turns a list of scores into probabilities that add to 1, used for many classes.</li>
<li><b>GELU</b>: smooth ReLU, used in transformers.</li>
</ul>
<p>Without activations, stacking layers is useless: many linear layers collapse to one linear layer.</p>
</div>
<div>${sim('neuron')}</div>
</div>`,

String.raw`
<h2>Loss functions: measuring how wrong we are</h2>
<div class="two">
<div class="card"><h3>Cross-entropy (classification)</h3>
\[ \mathcal{L}_{CE} = -\sum_{c} y_c \log p_c \]
<p>Only the probability given to the correct class matters. If the true class is pneumonia and the model says:</p>
<ul><li>\(p = 0.9\): loss \(= -\log 0.9 = 0.105\) (small)</li><li>\(p = 0.5\): loss \(= 0.693\)</li><li>\(p = 0.1\): loss \(= 2.303\) (large)</li></ul>
<p>Confident and wrong is punished hardest.</p></div>
<div class="card"><h3>Dice loss (segmentation)</h3>
\[ \text{Dice} = \frac{2|A \cap B|}{|A| + |B|}, \qquad \mathcal{L}_{Dice} = 1 - \text{Dice} \]
<p>A = predicted tumour pixels, B = true tumour pixels. Dice is 1 for a perfect overlap, 0 for none. It handles the fact that a tumour may be only 1% of the image, where plain pixel accuracy would look great even for an empty prediction. Popularised for medical segmentation by V-Net (Milletari et al., 2016).</p></div>
</div>
<div class="two">
<div class="card"><h3>Mean squared error (regression)</h3><p>\(\frac{1}{N}\sum (y - \hat y)^2\). For predicting numbers, like bone age.</p></div>
<div class="card"><h3>Focal loss (imbalance)</h3><p>\(-(1-p_t)^\gamma \log p_t\): down-weights easy examples so rare hard ones matter more (Lin et al., ICCV 2017).</p></div>
</div>`,

String.raw`
<h2>Gradient descent: walking downhill in fog</h2>
<div class="two">
<div>
<p>Imagine standing on a hill in thick fog. You cannot see the valley, but you can feel the slope under your feet. Take a small step downhill. Repeat.</p>
\[ \theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}(\theta) \]
<ul>
<li>\(\nabla_\theta \mathcal{L}\): the slope (gradient), pointing uphill.</li>
<li>\(\eta\): learning rate, the step size.</li>
</ul>
<p><b>Try it:</b> with the bowl-shaped loss, a learning rate above 1.0 makes the ball jump further and further away (divergence). With the bumpy loss, small steps can get stuck in a local dip.</p>
<p>In real networks \(\theta\) has millions of dimensions, but the idea is identical.</p>
</div>
<div>${sim('gd')}</div>
</div>`,

String.raw`
<h2>Stochastic gradient descent, worked out exactly</h2>
<p class="lead">Take the simplest real model, a straight line \(\hat y = w x + b\), and the mean squared error loss. Then every gradient can be written down by hand.</p>
<div class="two">
<div class="card"><h3>1. The loss on a batch of B examples</h3>
\[ \mathcal{L}(w,b) = \frac{1}{B}\sum_{i=1}^{B} \big(\underbrace{w x_i + b}_{\hat y_i} - y_i\big)^2 \]
<h3>2. Its gradient (chain rule on each square)</h3>
\[ \frac{\partial \mathcal{L}}{\partial w} = \frac{2}{B}\sum_{i=1}^{B} (\hat y_i - y_i)\,x_i \qquad \frac{\partial \mathcal{L}}{\partial b} = \frac{2}{B}\sum_{i=1}^{B} (\hat y_i - y_i) \]
<p>Read it in words: each example pushes \(w\) by its <b>error</b> \((\hat y_i - y_i)\) times its <b>input</b> \(x_i\). Big error, big push.</p>
<h3>3. The update</h3>
\[ w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial \mathcal{L}}{\partial b} \]</div>
<div class="card"><h3>One step with real numbers</h3>
<p>Batch of 2 patients: \((x_1, y_1) = (1, 3)\) and \((x_2, y_2) = (2, 5)\). Start \(w = 1,\ b = 0\), learning rate \(\eta = 0.1\).</p>
<ol class="steps">
<li>Predictions: \(\hat y_1 = 1\), \(\hat y_2 = 2\). Errors: \(-2\) and \(-3\).</li>
<li>Loss: \(\frac{1}{2}\big((-2)^2 + (-3)^2\big) = 6.5\).</li>
<li>\(\frac{\partial \mathcal{L}}{\partial w} = \frac{2}{2}\big((-2)(1) + (-3)(2)\big) = -8\), and \(\frac{\partial \mathcal{L}}{\partial b} = \frac{2}{2}(-2 - 3) = -5\).</li>
<li>Update: \(w = 1 - 0.1(-8) = 1.8\), and \(b = 0 - 0.1(-5) = 0.5\).</li>
<li>Check: new predictions 2.3 and 4.1, new loss \(\frac{1}{2}(0.49 + 0.81) = 0.65\). Ten times smaller after one step.</li>
</ol></div>
</div>
<h3>Full batch, stochastic, mini-batch: only the B changes</h3>
${tbl(['Name','Examples per step','Gradient is','Trade-off'],[
['Gradient descent (full batch)','all N','the exact average over the whole training set','accurate but one step costs a full pass; impossible for big image sets'],
['Stochastic gradient descent','1 random example','a very noisy estimate','cheap steps, zig-zag path'],
['Mini-batch SGD (what everyone uses)','B random examples, e.g. 32 to 256','an <b>unbiased</b> estimate: on average it equals the full gradient','noise shrinks roughly as \\(1/\\sqrt{B}\\); fits GPU memory']])}
<p>"Stochastic" means random: the batch is a random sample, so each step's gradient is a random estimate \(g_B\) with \(\mathbb{E}[g_B] = \nabla \mathcal{L}\). A little noise is even helpful: it can shake the model out of sharp, poor minima (Keskar et al., ICLR 2017 studied large vs small batches).</p>
<p><b>For classification</b> the same recipe holds. With a sigmoid output \(p = \sigma(wx + b)\) and cross-entropy loss, the gradient is \(\frac{\partial \mathcal{L}}{\partial w} = (p - y)\,x\): again <i>error times input</i>. The next simulations show both.</p>`,

String.raw`
<h2>Simulation: watch mini-batch SGD fit a line</h2>
<p class="lead">Press "One step" a few times and read the numbers: they are exactly the formulas from the previous slide. Then switch the batch size between 1 and 24 and compare the paths.</p>
${sim('sgd')}
<div class="key"><b>What to notice:</b> with B = 24 (full batch) the path on the right is smooth and heads straight for the star. With B = 1 every step follows one patient's opinion, so the path zig-zags, yet it still ends up near the star. Mini-batches sit in between, which is why they are the default.</div>`,

String.raw`
<h2>Backpropagation: the chain rule, done by the computer</h2>
<p class="lead">To know how to change each weight, we need \(\partial \mathcal{L} / \partial w\) for every weight. Backpropagation computes all of them in one backward pass using the chain rule (Rumelhart, Hinton and Williams, Nature 1986).</p>
<div class="two">
<div class="card"><h3>A tiny worked example</h3>
<p>Model: \(\hat y = w x\). Loss: \(\mathcal{L} = (\hat y - y)^2\).</p>
<p>Chain rule: \(\dfrac{\partial \mathcal{L}}{\partial w} = \dfrac{\partial \mathcal{L}}{\partial \hat y}\cdot\dfrac{\partial \hat y}{\partial w} = 2(\hat y - y)\cdot x\)</p>
<p>Numbers: \(x = 2,\ y = 3,\ w = 1\). Then \(\hat y = 2\), loss \(= 1\), gradient \(= 2(2-3)(2) = -4\).</p>
<p>Negative gradient means "increase w". With \(\eta = 0.1\): \(w = 1 - 0.1(-4) = 1.4\), so \(\hat y = 2.8\), closer to 3.</p></div>
<div>
${flow([['Forward','compute outputs layer by layer, keep intermediate values'],['Loss','one number'],['Backward','multiply local derivatives from the output back to every weight'],['Update','optimizer changes the weights','f']],'v')}
</div>
</div>
<p>In PyTorch this is one line: <code>loss.backward()</code>. You almost never write gradients by hand, but understanding the chain rule explains vanishing gradients (section 3) and gradient leakage attacks (section 7).</p>`,

String.raw`
<h2>Simulation: the forward pass and the backward pass</h2>
<p class="lead">Every training step is two sweeps through the network. Forward: compute and <b>remember</b> every value. Backward: start from the loss and multiply local derivatives, layer by layer, until every weight has its gradient.</p>
${sim('backprop')}
<div class="two">
<div class="card"><h3>The three rules you see in the panel</h3>
<ul>
<li>Output: \(\frac{\partial \mathcal{L}}{\partial z_{out}} = \hat y - y\) (sigmoid with cross-entropy).</li>
<li>A weight's gradient = (gradient at the neuron it feeds) × (the value flowing through it): \(\frac{\partial \mathcal{L}}{\partial v_h} = \frac{\partial \mathcal{L}}{\partial z_{out}} a_h\).</li>
<li>Going back through a sigmoid multiplies by \(\sigma'(z) = a(1-a)\), at most 0.25.</li>
</ul></div>
<div class="card"><h3>Why it matters later</h3>
<p>That last factor, at most 0.25 per sigmoid layer, is why gradients vanish in deep sigmoid networks and why ReLU and ResNet's skip connections were needed (section 3).</p>
<p>The gradient of the first layer contains the input \(x\) itself. That is why shared gradients can leak patient images (section 7).</p></div>
</div>`,

String.raw`
<h2>Simulation: different inputs use different parts of the network</h2>
<p class="lead">A network is not one big lump. With ReLU, each input switches some neurons on and leaves others at exactly zero. Only the switched-on paths take part in the answer, and only they receive gradient.</p>
${sim('routes')}
<div class="two">
<div class="card"><h3>The maths behind the grey lines</h3>
<p>For a hidden neuron \(k\): \(z_k = \sum_i w_{ki} x_i + b_k\), \(a_k = \max(0, z_k)\).</p>
\[ \frac{\partial \mathcal{L}}{\partial w_{ki}} = \frac{\partial \mathcal{L}}{\partial a_k}\cdot \underbrace{\mathbb{1}[z_k > 0]}_{\text{ReLU slope}} \cdot\, x_i \]
<p>If the neuron is off (\(z_k \le 0\)) or the pixel is black (\(x_i = 0\)), the gradient is exactly 0 and that weight does not move.</p></div>
<div class="card"><h3>Why this matters for continual learning</h3>
<p>Real CNNs learn such detectors by themselves: some filters react to edges, others to textures, others to whole organs (Zeiler and Fergus, ECCV 2014 visualised this).</p>
<p>When a new task uses the <b>same</b> neurons as an old task, training on the new task rewrites them and the old task is forgotten. Several continual-learning methods protect or separate these paths: EWC, PackNet, HAT (section 10).</p></div>
</div>`,

String.raw`
<h2>Mini-batches, epochs and the random seed</h2>
<div class="two">
<div>
<ul>
<li><b>Mini-batch</b>: a small random group of examples (for example 64 images) used for one gradient step.</li>
<li><b>Iteration (step)</b>: one update from one batch.</li>
<li><b>Epoch</b>: one full pass over the training data. With 4,708 training images and batch size 64 that is \(\lceil 4708/64 \rceil = 74\) steps; the last batch has only 36 images.</li>
</ul>
<h3>What is a random seed?</h3>
<p>Computers do not make true randomness. They use a <b>pseudo-random generator</b>: a formula that turns a starting number, the <b>seed</b>, into a long sequence of numbers that look random. Same seed, same sequence, every time.</p>
<p>In deep learning the seed decides:</p>
<ul>
<li>the <b>initial weights</b> of the network;</li>
<li>the <b>shuffle order</b>, and so which images share a batch;</li>
<li>random <b>augmentations</b> and <b>dropout</b> masks;</li>
<li>in FL, <b>which clients</b> are sampled each round.</li>
</ul>
</div>
<div>${sim('batches')}</div>
</div>
<py>
#@ Fix the seeds at the very top of your script :: One line per library that draws random numbers. Run the script twice: you get the same shuffles, the same initial weights and (almost) the same results.
import random, numpy as np, torch
random.seed(0); np.random.seed(0); torch.manual_seed(0)
#@ Optional: exact repeatability on GPU :: Some fast GPU routines are not bit-for-bit repeatable. This flag makes PyTorch use repeatable versions, or raise an error if none exists. It can be slower.
torch.use_deterministic_algorithms(True)
</py>
<div class="key"><b>Research rule:</b> one seed is one lucky or unlucky draw. Papers report the mean ± standard deviation over several seeds (for example 0, 1, 2). If two methods differ by less than that spread, you cannot claim one is better.</div>`,

String.raw`
<h2>Optimizers: four ways to use the same gradient</h2>
<p class="lead">All optimizers receive the same gradient \(g_t = \nabla_\theta \mathcal{L}\) from the batch. They differ in how they turn it into a step.</p>
<div class="two">
<div class="card"><h3>SGD</h3>
\[ \theta \leftarrow \theta - \eta\, g_t \]
<p>Step straight downhill. In a long narrow valley it bounces between the steep walls and crawls along the flat floor.</p></div>
<div class="card"><h3>SGD with momentum (Polyak 1964)</h3>
\[ v \leftarrow \beta v + g_t, \qquad \theta \leftarrow \theta - \eta\, v \]
<p>\(\beta \approx 0.9\). A heavy ball: steps that keep pointing the same way add up, zig-zags cancel out.</p></div>
<div class="card"><h3>RMSprop (Tieleman and Hinton, 2012)</h3>
\[ s \leftarrow \rho s + (1-\rho)\, g_t^2, \qquad \theta \leftarrow \theta - \eta \frac{g_t}{\sqrt{s} + \epsilon} \]
<p>Each weight gets its own step size: steep directions are slowed down, flat ones sped up.</p></div>
<div class="card"><h3>Adam (Kingma and Ba, ICLR 2015)</h3>
\[ m \leftarrow \beta_1 m + (1-\beta_1) g_t, \quad v \leftarrow \beta_2 v + (1-\beta_2) g_t^2 \]
\[ \theta \leftarrow \theta - \eta \frac{\hat m}{\sqrt{\hat v} + \epsilon}, \quad \hat m = \tfrac{m}{1-\beta_1^t},\ \hat v = \tfrac{v}{1-\beta_2^t} \]
<p>Momentum plus RMSprop, with a bias correction for the first steps. Defaults \(\beta_1 = 0.9,\ \beta_2 = 0.999\). <b>AdamW</b> (Loshchilov and Hutter, ICLR 2019) adds correct weight decay.</p></div>
</div>`,

String.raw`
<h2>Simulation: an optimizer race</h2>
<p class="lead">Same start, same landscape, four optimizers. Try all three landscapes, then switch to noisy gradients to see what mini-batch noise does.</p>
${sim('optim')}
<div class="two">
<div class="card"><h3>What you should see</h3>
<ul>
<li><b>Narrow valley</b>: SGD zig-zags between the steep walls and crawls along the flat floor; after 80 steps it is still far from the star while the others have arrived.</li>
<li><b>Saddle</b>: the start sits on a flat ridge. RMSprop and Adam rescale the tiny gradient and escape within about 20 steps; plain SGD needs more than 60.</li>
<li><b>Bumpy</b>: plain SGD and RMSprop settle in a small dip; momentum and Adam roll over the bumps towards the centre.</li>
</ul>
<p>No optimizer wins everywhere. Adam is a safe first choice; well-tuned SGD with momentum is still common for CNNs.</p></div>
<div class="card"><h3>Why this matters for federated learning</h3>
<p>In FedAvg, each hospital runs several local steps (local epochs \(E\)) before talking to the server. More local steps = less communication, but the hospital model drifts towards its own data.</p>
<p>Adam keeps internal state (moving averages). In FL you must decide: reset it each round, keep it locally, or move adaptivity to the server. "Adaptive Federated Optimization" (Reddi et al., ICLR 2021) puts Adam on the server: FedAdam.</p>
<p>In continual learning the learning rate controls how fast old knowledge is overwritten.</p></div>
</div>`,

String.raw`
<h2>Generalization: doing well on patients you never saw</h2>
<div class="two">
<div>
<p><b>Overfitting</b>: the model memorises training images (even their noise) and fails on new ones. Training loss keeps going down; validation loss goes up.</p>
<h3>Tools against overfitting</h3>
<ul>
<li><b>Data augmentation</b>: flips, rotations, intensity changes, elastic deformations (heavily used by U-Net).</li>
<li><b>Weight decay</b>: penalise large weights, \(\lambda\|\theta\|^2\).</li>
<li><b>Dropout</b> (Srivastava et al., JMLR 2014): randomly switch off neurons during training.</li>
<li><b>Early stopping</b> on a validation set.</li>
<li><b>Pre-training</b> on large data, then fine-tuning.</li>
</ul>
</div>
<div class="card"><h3>Medical trap: split by patient, not by image</h3>
<p>One patient may have many images (follow-ups, slices of a CT). If the same patient's images are in both training and test sets, the model can recognise the patient instead of the disease. Results look great and are fake.</p>
<p>Always use three sets split at <b>patient level</b>: train (learn), validation (tune choices), test (report once).</p>
<p>In FL, the cleanest test is also <b>per hospital</b>, plus ideally one hospital never seen in training.</p></div>
</div>`,

String.raw`
<h2>Normalization layers, and why FL cares a lot</h2>
<div class="two">
<div>
<p>Normalization rescales activations to have mean 0 and variance 1, which makes deep networks train faster and more stably.</p>
<ul>
<li><b>BatchNorm</b> (Ioffe and Szegedy, ICML 2015): mean and variance computed over the <i>batch</i>. Keeps running averages for test time.</li>
<li><b>LayerNorm</b> (Ba et al., 2016): over the features of one sample. Used in transformers.</li>
<li><b>GroupNorm</b> (Wu and He, ECCV 2018): over groups of channels of one sample. Does not depend on the batch.</li>
<li><b>InstanceNorm</b>: per channel per sample; common in nnU-Net for 3D medical segmentation.</li>
</ul>
</div>
<div class="card"><h3>The FL problem with BatchNorm</h3>
<p>Each hospital's images have different brightness and contrast (different scanners), so their BatchNorm statistics differ. Averaging them gives statistics that fit nobody.</p>
<ul>
<li>Hsieh et al. (ICML 2020, "The Non-IID Data Quagmire") showed BatchNorm hurts under non-IID data and proposed GroupNorm instead.</li>
<li>FedBN (Li et al., ICLR 2021) keeps BatchNorm layers local to each hospital and averages everything else. It worked well for feature shift, including a medical dataset (ABIDE).</li>
</ul></div>
</div>`,

String.raw`
<h2>Metrics: accuracy is often a lie in medicine</h2>
<div class="two">
<div class="card"><h3>Example</h3><p>100 patients, 10 have cancer. A lazy model says "healthy" for everyone.</p>
<p>Accuracy \(= 90/100 = 90\%\). Sensitivity (cancers found) \(= 0/10 = 0\%\). Useless model, great-looking number.</p>
${tbl(['','Predicted sick','Predicted healthy'],[['Actually sick','TP = 0','FN = 10'],['Actually healthy','FP = 0','TN = 90']])}
</div>
<div>
<ul>
<li><b>Sensitivity (recall)</b> = TP / (TP + FN): sick people we catch.</li>
<li><b>Specificity</b> = TN / (TN + FP): healthy people we correctly clear.</li>
<li><b>Precision</b> = TP / (TP + FP): when we alarm, how often we are right.</li>
<li><b>F1</b>: harmonic mean of precision and recall.</li>
<li><b>AUROC</b>: threshold-free ranking quality; 0.5 = random, 1.0 = perfect.</li>
<li><b>Balanced accuracy</b>: average recall over classes.</li>
<li><b>Segmentation</b>: Dice, IoU, and HD95 (95th percentile Hausdorff distance, a boundary error in mm).</li>
<li><b>Calibration</b> (ECE): do 80% predictions come true 80% of the time?</li>
</ul>
</div>
</div>
${ref('Maier-Hein et al., "Metrics reloaded: recommendations for image analysis validation", Nature Methods 2024.')}`,

String.raw`
<h2>Distribution shift: the root of everything hard in this course</h2>
<p class="lead">A model learns the patterns of its training data. When the test data comes from a different distribution, performance drops.</p>
${tbl(['Type of shift','What changes','Hospital example','Where it appears later'],[
['Covariate (feature) shift','\\(p(x)\\) changes, labels mean the same','New scanner vendor makes images brighter and sharper','non-IID FL, domain-incremental CL'],
['Label (prior) shift','\\(p(y)\\) changes','Cancer clinic has 40% positives, screening centre 2%','non-IID FL (label skew)'],
['Concept shift','\\(p(y|x)\\) changes','Two hospitals use different criteria to call a nodule malignant','hard case for FL'],
['New classes','label set grows','COVID-19 added in 2020','class-incremental CL'],
['Quantity skew','amount of data differs','Big university hospital vs small clinic','weighting in FedAvg']
])}
<div class="key"><b>The big link:</b> in FL the shift is between hospitals at the same time (space). In CL the shift is within one learner over time. FCL has both at once.</div>`,

String.raw`
<h2>Before the code: tensors, shapes and dtypes</h2>
<p class="lead">Almost every beginner bug in PyTorch is a <b>shape</b> or <b>dtype</b> mismatch. A tensor is a box of numbers; its shape says how the box is arranged, its dtype says what kind of numbers are inside.</p>
<div class="two">
<div>
<h3>The shapes in our pneumonia classifier</h3>
${tbl(['Tensor','Shape','Means'],[
['one image','(1, 28, 28)','1 channel (grey), 28 rows, 28 columns'],
['a batch of images x','(64, 1, 28, 28)','64 images stacked; the first number is always the batch'],
['labels y from the loader','(64, 1)','64 rows, each a list with one number, like [[1], [0], …]'],
['labels after squeeze(1)','(64,)','64 plain numbers: [1, 0, …]'],
['logits = model(x)','(64, 2)','2 scores per image: normal, pneumonia'],
['loss','() a single number','the average loss over the batch']])}
<h3>Squeeze, pictured</h3>
<div class="flow">${'<div class="box"><b>(4, 1)</b><small>[[1], [0], [1], [1]]<br>a column: 4 rows × 1</small></div><div class="box f"><b>(4,)</b><small>[1, 0, 1, 1]<br>a flat list</small></div>'}</div>
<p><code>squeeze(1)</code> removes dimension 1 <b>only if its size is 1</b>. <code>unsqueeze(1)</code> does the opposite and adds a size-1 dimension.</p>
</div>
<div>${sim('shapes')}</div>
</div>
${tbl(['You will see','What it does','Why it matters'],[
['<code>y.squeeze(1)</code>','(N, 1) to (N,)','<code>CrossEntropyLoss</code> wants one class index per image, shape (N,). With (N, 1) it stops with an error about the target shape (it expects 0D or 1D targets).'],
['<code>y.squeeze()</code> without a number','removes <i>every</i> size-1 dimension','dangerous: a last batch of 1 image becomes a 0-D tensor. Always name the dimension.'],
['<code>.long()</code>','convert to 64-bit integers (int64)','class indices must be integers. PyTorch accepts long (and also uint8), but int32 or float labels stop with <i>expected target dtype to be Long or Byte</i>. <code>.long()</code> is the safe habit.'],
['<code>.float()</code>','convert to 32-bit decimals','images, weights and losses are float; BCE-style losses also need float targets.'],
['<code>logits.softmax(1)</code>','scores to probabilities along dimension 1 (the class axis)','each row then sums to 1. Dimension 0 would mix different images: wrong.'],
['<code>logits.argmax(1)</code>','index of the biggest score per image','the predicted class, shape (N,).'],
['<code>p[:, 1]</code>','column 1 of every row','the probability of class 1 (pneumonia), needed for AUROC.'],
['<code>loss.item()</code>','a 1-number tensor to a plain Python float','for printing and logging; it also drops the gradient history.'],
['<code>model.train()</code> / <code>model.eval()</code>','switch layer behaviour','dropout is on and BatchNorm uses batch statistics only in train mode. Forgetting <code>eval()</code> at test time gives wrong, random-looking results.'],
['<code>torch.no_grad()</code>','do not record operations for backprop','saves memory and time during evaluation.'],
['<code>opt.zero_grad()</code>','set all stored gradients to 0','PyTorch <b>adds</b> new gradients to old ones; without this, each step would use the sum of all past gradients.']])}`,

String.raw`
<h2>Code: your first medical classifier (architecture first)</h2>
<p class="lead">We train a small network to detect pneumonia on PneumoniaMNIST, a 28 x 28 version of paediatric chest X-rays from the MedMNIST v2 collection (Yang et al., Scientific Data 2023): 4,708 training and 624 test images. It runs on a laptop CPU.</p>
${flow([['Dataset','PneumoniaMNIST: images + labels'],['DataLoader','shuffles and makes batches of 64'],['Model','tiny CNN: image to 2 scores'],['Loss','cross-entropy'],['Optimizer','Adam updates weights'],['Evaluate','accuracy and AUROC on test set','f']])}
<p>Install once: <code>pip install torch torchvision medmnist scikit-learn</code></p>
<py>
#@ Import the tools :: <code>torch</code> is PyTorch; <code>torch.nn</code> holds the layers and losses. <code>DataLoader</code> makes batches. <code>torchvision.transforms</code> prepares images. <code>medmnist</code> downloads the dataset.
import torch, torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from medmnist import PneumoniaMNIST

#@ Fix the random seed :: Makes the initial weights and the shuffle order repeatable (see the seed slide). Change it to 1 and 2 later to see how much results vary.
torch.manual_seed(0)

#@ Prepare each image :: <code>ToTensor</code> turns a 28 x 28 picture with pixel values 0 to 255 into a float tensor of shape (1, 28, 28) with values 0 to 1. <code>Normalize([0.5], [0.5])</code> computes (value − 0.5) / 0.5, so pixels end up between −1 and 1. Inputs centred around 0 make training easier.
tf = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])

#@ Download the data :: Each item is a pair (image, label). The image passes through <code>tf</code>. The label comes as a small array such as <code>[1]</code> (1 = pneumonia, 0 = normal), so a batch of labels will have shape (64, 1). We fix that in the training loop.
train = PneumoniaMNIST(split='train', download=True, transform=tf)
test  = PneumoniaMNIST(split='test',  download=True, transform=tf)

#@ Make batches :: The training loader shuffles the 4,708 images every epoch and serves them 64 at a time as x of shape (64, 1, 28, 28) and y of shape (64, 1). The test loader keeps the order (no shuffling needed) and uses bigger batches because no gradients are stored.
train_dl = DataLoader(train, batch_size=64, shuffle=True)
test_dl  = DataLoader(test,  batch_size=256)
</py>`,

String.raw`
<h2>Code: model, training loop and evaluation</h2>
<p class="lead">This is the loop every later section changes. Read the greyed lines too: they show which loop each step sits inside.</p>
<py>
#@ Build the model :: Two conv blocks find patterns and halve the image each time (28 to 14 to 7). <code>Flatten</code> turns the (32, 7, 7) feature maps into 1,568 numbers, and the last <code>Linear</code> layer turns them into 2 class scores (logits). Section 2 explains every layer.
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
    nn.Flatten(), nn.Linear(32 * 7 * 7, 2))

#@ Choose the optimizer and the loss :: The optimizer gets the list of all weights it may change, and a learning rate. <code>CrossEntropyLoss</code> applies softmax and the log itself, so the model must output raw scores (logits), not probabilities.
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

#@ Repeat for 5 epochs :: The outer loop runs 5 full passes over the training data. <code>model.train()</code> switches the model to training mode at the start of every epoch. (This model has no dropout or BatchNorm, so it changes nothing here, but always write it: the evaluation code below switches to <code>eval()</code>.)
for epoch in range(5):
    model.train()

    #@ Take one batch at a time :: The inner loop asks the DataLoader for the next shuffled batch: <code>x</code> has shape (64, 1, 28, 28) and <code>y</code> has shape (64, 1). One epoch = 74 batches; the last one holds only 36 images.
    for x, y in train_dl:

        #@ Fix the labels: squeeze and long :: <code>squeeze(1)</code> turns shape (64, 1) into (64,): one class index per image, which is what <code>CrossEntropyLoss</code> requires. <code>.long()</code> makes sure they are 64-bit integers, the type PyTorch documents for class indices. Without <code>squeeze(1)</code> the loss stops with <i>0D or 1D target tensor expected</i>; with int32 or float labels it stops with <i>expected target dtype to be Long or Byte</i>. We write <code>squeeze(1)</code>, not <code>squeeze()</code>, so a batch of a single image still keeps shape (1,).
        y = y.squeeze(1).long()

        #@ Forward pass :: The images flow through every layer. <code>logits</code> has shape (64, 2): two scores per image. Along the way PyTorch records every operation, so it can run the chain rule backwards later.
        logits = model(x)

        #@ Compute the loss :: Softmax turns each row of scores into probabilities, then the loss takes −log of the probability of the true class and averages over the 64 images. The result is one number, a tensor of shape ().
        loss = loss_fn(logits, y)

        #@ Clear the old gradients :: PyTorch adds each new gradient to the one already stored in every weight. Without this line, step 100 would use the sum of 100 batches' gradients.
        opt.zero_grad()

        #@ Backward pass :: Backpropagation: the chain rule from the loss back to every weight. Afterwards each weight tensor has a <code>.grad</code> of the same shape holding \(\partial \mathcal{L}/\partial w\).
        loss.backward()

        #@ Update the weights :: Adam reads every <code>.grad</code> and moves each weight a little against it (the optimizer slide shows the formula). This is one iteration.
        opt.step()

    #@ Report progress :: After each epoch, print the loss of the last batch. <code>.item()</code> turns the 1-number tensor into a plain Python number. One batch is a noisy sample: it is normal for this number to jump up and down a little.
    print(epoch, loss.item())

#@ Switch to evaluation mode :: <code>model.eval()</code> fixes layer behaviour for testing (dropout off, BatchNorm uses its stored statistics). We collect the predicted probabilities and the true labels in two lists.
from sklearn.metrics import roc_auc_score
model.eval()
ps, ys = [], []

#@ Predict on the test set without gradients :: <code>torch.no_grad()</code> skips the bookkeeping for backprop, which saves memory. <code>softmax(1)</code> turns each row of 2 scores into 2 probabilities, and <code>[:, 1]</code> keeps the probability of pneumonia. Labels are squeezed to shape (N,) as before.
with torch.no_grad():
    for x, y in test_dl:
        ps.append(model(x).softmax(1)[:, 1])
        ys.append(y.squeeze(1))

#@ Join the batches and score :: <code>torch.cat</code> glues the per-batch tensors into one tensor of all 624 test images. Accuracy: predict pneumonia when p > 0.5 and count matches. AUROC: how well pneumonia cases are ranked above normal ones, with no threshold needed.
p, y = torch.cat(ps), torch.cat(ys)
acc = ((p > 0.5).long() == y).float().mean().item()
print('acc', acc, 'auc', roc_auc_score(y.numpy(), p.numpy()))
</py>
<div class="key"><b>Keep this loop in mind.</b> Every FL and CL method in this course only changes three things: what data goes in, what extra term is added to the loss, or what happens to the weights after <code>opt.step()</code>.</div>`

],
quiz: [
["What is a model 'parameter'?", ["A setting the user types before training, like batch size", "A number inside the model that training adjusts, like a weight", "A test image", "The label of an image"], 1, "Parameters (weights and biases) are learned. Settings chosen by people, like batch size or learning rate, are called hyperparameters."],
["Which activation is the usual default inside CNN layers?", ["Sigmoid", "ReLU", "Softmax", "Step function"], 1, "ReLU, max(0, z), is simple, fast and avoids the strong saturation of sigmoid in deep networks."],
["The true class is 'pneumonia' and the model gives it probability 0.9. What is the cross-entropy loss (natural log)?", ["0.9", "0.105", "2.303", "0.5"], 1, "-ln(0.9) is about 0.105. A probability of 0.1 would give about 2.303."],
["In gradient descent, why do we subtract the gradient?", ["The gradient points downhill", "The gradient points uphill, so we go the opposite way to reduce the loss", "To make the weights negative", "To add noise"], 1, "The gradient is the direction of steepest increase. Stepping against it lowers the loss."],
["What is one epoch?", ["One weight update", "One pass over the whole training set", "One batch", "One test run"], 1, "An epoch is a full pass over training data; it contains many iterations (batches)."],
["A model has 99% training accuracy and 70% test accuracy. This is most likely:", ["Underfitting", "Overfitting", "Perfect generalization", "A bug in the test set only"], 1, "A big gap between training and test performance is the classic sign of overfitting."],
["Why must medical datasets be split by patient?", ["To save memory", "So images of one patient are not in both training and test sets, which would inflate results", "Because labels differ per patient", "It is only needed for MRI"], 1, "Patient-level leakage lets the model recognise the patient instead of the disease, giving fake good results."],
["100 patients, 10 sick. A model says 'healthy' for all. Sensitivity is:", ["90%", "10%", "0%", "100%"], 2, "Sensitivity = TP/(TP+FN) = 0/10 = 0%, even though accuracy is 90%."],
["Dice score between predicted mask A and true mask B is:", ["|A ∩ B| / |A ∪ B|", "2|A ∩ B| / (|A| + |B|)", "|A| / |B|", "1 - |A ∩ B|"], 1, "That is the Dice coefficient. |A ∩ B| / |A ∪ B| is IoU (Jaccard)."],
["Learning rate too large on a bowl-shaped loss usually causes:", ["Faster and always better convergence", "Overshooting or divergence", "No change", "Overfitting only"], 1, "Big steps jump over the minimum and can grow without bound, as in the simulation with η above 1."],
["Why can't we just stack linear layers without activations?", ["It is too slow", "A stack of linear layers is still one linear function", "PyTorch forbids it", "It overfits"], 1, "Composing linear maps gives a linear map, so depth adds no expressive power without nonlinearity."],
["What does loss.backward() do in PyTorch?", ["Updates the weights", "Computes gradients of the loss for every parameter", "Resets the gradients", "Evaluates the test set"], 1, "backward() runs backpropagation. optimizer.step() then updates weights; zero_grad() clears old gradients."],
["What problem does BatchNorm cause in FL with hospitals using different scanners?", ["It makes models larger", "Batch statistics differ per hospital, so averaged statistics fit no one well", "It leaks labels", "It removes ReLU"], 1, "This is why Hsieh et al. (2020) suggested GroupNorm and FedBN keeps BN layers local."],
["A new scanner makes images brighter, but disease labels mean the same. This is:", ["Label shift", "Covariate (feature) shift", "Concept shift", "No shift"], 1, "p(x) changed while p(y|x) stayed the same: covariate shift."],
["For y_hat = w·x and L = (y_hat - y)², with x = 2, y = 3, w = 1, what is dL/dw?", ["4", "-4", "-2", "2"], 1, "dL/dw = 2(y_hat - y)x = 2(2-3)(2) = -4."],
["Why is focal loss useful in medical imaging?", ["It speeds up GPUs", "It down-weights easy examples so rare, hard cases get more attention", "It removes the need for labels", "It replaces Dice"], 1, "The factor (1 - p_t)^γ shrinks the loss of well-classified examples (Lin et al., 2017)."],
["Why does Adam complicate federated learning a little?", ["It needs labels at the server", "It keeps internal moving-average state that must be reset, kept locally, or moved to the server", "It cannot run on GPUs", "It only works with BatchNorm"], 1, "Optimizer state is extra per-client memory; FedOpt (Reddi et al., 2021) moves adaptivity to the server."],
["Two hospitals label the same borderline nodule differently. Which shift is this?", ["Covariate shift", "Label prior shift", "Concept shift, p(y|x) differs", "Quantity skew"], 2, "Same input, different label rule: the conditional p(y|x) differs. This is one of the hardest cases for FL."],
["You get AUROC 0.5 on a binary test set. What does it mean?", ["Perfect ranking", "Ranking no better than random", "Half of patients are sick", "Model is calibrated"], 1, "AUROC 0.5 means positives are not ranked above negatives more often than chance."],
["You run the same training script twice with torch.manual_seed(0) at the top. What is the same in both runs?", ["Nothing, training is random", "The initial weights and the shuffle order of the batches", "Only the test accuracy", "Only the learning rate"], 1, "The seed fixes the pseudo-random sequence, so weight initialisation, shuffling, augmentation and dropout draws repeat. Some GPU operations may still differ slightly unless deterministic algorithms are switched on."],
["A batch of labels has shape (64, 1). What does y.squeeze(1) give?", ["Shape (1, 64)", "Shape (64,)", "Shape (64, 1, 1)", "A single number"], 1, "squeeze(1) removes dimension 1 because its size is 1, leaving one class index per image, which CrossEntropyLoss expects."],
["Linear model y_hat = w·x + b, MSE loss on one example x = 2, y = 5, with w = 1, b = 0. What is ∂L/∂w?", ["-6", "-12", "6", "-3"], 1, "∂L/∂w = 2(y_hat − y)·x = 2(2 − 5)(2) = −12. The error (−3) times the input (2), times 2 from the square."],
["Why is a mini-batch gradient called an unbiased estimate?", ["It is always exactly equal to the full gradient", "On average over random batches it equals the full-data gradient", "It ignores outliers", "It uses all the data"], 1, "Each batch is a random sample, so its average gradient equals the full gradient in expectation; single batches are noisy around it."],
["A ReLU neuron outputs 0 for a given image. What gradient do the weights going into it receive from that image?", ["The largest gradient", "Exactly zero", "A random gradient", "The same as the other neurons"], 1, "The ReLU slope is 0 when z ≤ 0, so the chain rule multiplies by 0. Different inputs therefore train different parts of the network."],
["In a long, narrow loss valley, why does momentum beat plain SGD?", ["It uses a bigger batch", "Steps in the consistent downhill direction add up while the side-to-side zig-zags cancel out", "It skips the backward pass", "It lowers the learning rate automatically"], 1, "The velocity v = βv + g accumulates gradients that agree and averages away oscillating ones."],
["What does Adam's bias correction m̂ = m / (1 − β₁ᵗ) fix?", ["Overfitting", "The moving averages start at zero, so early estimates are too small", "Exploding gradients", "Class imbalance"], 1, "m and v start at 0, so in the first steps they underestimate the true averages; dividing by 1 − βᵗ corrects this (Kingma and Ba, 2015)."],
["Which statement about GroupNorm vs BatchNorm is correct for small, non-IID local batches?", ["GroupNorm depends on the batch, BatchNorm does not", "GroupNorm normalizes within each sample, so it does not depend on the local batch distribution", "Both are identical", "GroupNorm cannot be used in CNNs"], 1, "GroupNorm statistics come from channel groups of one sample, so they are unaffected by batch size or which hospital the batch came from."]
],
cards: [
["Parameter vs hyperparameter", "Parameters are learned (weights). Hyperparameters are chosen by you (learning rate, batch size, epochs)."],
["Gradient descent update", "θ ← θ − η ∇L(θ). Step against the slope with step size η."],
["Cross-entropy", "−Σ y_c log p_c. Only the probability of the true class matters; confident mistakes cost the most."],
["Dice score", "2|A∩B| / (|A|+|B|). Overlap measure for segmentation; 1 is perfect."],
["Backpropagation", "Chain rule applied from the output back to every weight to get all gradients in one pass."],
["Epoch vs iteration", "Iteration = one batch update. Epoch = one full pass over the training data."],
["Overfitting signs", "Training loss falls while validation loss rises; big train/test gap."],
["Patient-level split", "All images of a patient go to one split only, to avoid leakage."],
["Sensitivity vs specificity", "Sensitivity: share of sick found (TP/(TP+FN)). Specificity: share of healthy cleared (TN/(TN+FP))."],
["BatchNorm in FL", "Hospital-specific statistics clash when averaged. Fixes: GroupNorm (Hsieh 2020) or keep BN local (FedBN 2021)."],
["Covariate vs concept shift", "Covariate: p(x) changes (new scanner). Concept: p(y|x) changes (different labelling rules)."],
["Why activations", "Without non-linear activations, stacked layers equal a single linear layer."],
["MSE gradient for a line", "For ŷ = wx + b: ∂L/∂w = (2/B)Σ(ŷᵢ − yᵢ)xᵢ, ∂L/∂b = (2/B)Σ(ŷᵢ − yᵢ). Error times input."],
["Random seed", "The starting number of a pseudo-random generator. Same seed: same initial weights, shuffles, dropout. Report results over several seeds."],
["squeeze(1) and .long()", "Labels (N, 1) become (N,) integers of type int64: the target format CrossEntropyLoss needs."],
["zero_grad()", "PyTorch adds gradients up. Clear them every step, or each update uses the sum of all past gradients."],
["Momentum vs Adam", "Momentum: v = βv + g, step −ηv. Adam: momentum + per-weight scaling by √(average g²), with bias correction."],
["ReLU and gradients", "A neuron that outputs 0 passes back zero gradient, so its incoming weights do not change for that input."]
]
});
