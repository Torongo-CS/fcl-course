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
<h2>Mini-batches, epochs and optimizers</h2>
<div class="two">
<div>
<ul>
<li><b>Mini-batch</b>: compute the gradient on a small group (for example 32 images), not on the whole dataset. This is <b>stochastic gradient descent (SGD)</b>: noisy but fast.</li>
<li><b>Iteration (step)</b>: one update from one batch.</li>
<li><b>Epoch</b>: one full pass over the training data.</li>
</ul>
<h3>Popular optimizers</h3>
<ul>
<li><b>SGD with momentum</b>: keeps a running average of past gradients, like a heavy ball that rolls through small bumps.</li>
<li><b>Adam</b> (Kingma and Ba, ICLR 2015): momentum plus a per-weight adaptive step size. A safe default.</li>
<li><b>AdamW</b> (Loshchilov and Hutter, ICLR 2019): Adam with correct weight decay; standard for transformers.</li>
</ul>
</div>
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
<h2>Code: your first medical classifier (architecture first)</h2>
<p class="lead">We train a small network to detect pneumonia on PneumoniaMNIST, a 28 x 28 version of paediatric chest X-rays from the MedMNIST v2 collection (Yang et al., Scientific Data 2023). It runs on a laptop CPU.</p>
${flow([['Dataset','PneumoniaMNIST: images + labels'],['DataLoader','shuffles and makes batches of 64'],['Model','tiny CNN: image to 2 scores'],['Loss','cross-entropy'],['Optimizer','Adam updates weights'],['Evaluate','accuracy and AUROC on test set','f']])}
<p>Install once: <code>pip install torch torchvision medmnist scikit-learn</code></p>
<py>
#@ Import the tools :: PyTorch builds the network, <code>DataLoader</code> makes batches, torchvision transforms prepare images, and <code>medmnist</code> gives us the dataset.
import torch, torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from medmnist import PneumoniaMNIST

#@ Prepare each image :: <code>ToTensor</code> turns the image into numbers between 0 and 1 with shape (1, 28, 28): 1 channel, 28 rows, 28 columns. <code>Normalize</code> shifts them to roughly -1 to 1, which helps training.
tf = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])
#@ Download the data :: MedMNIST downloads the images and gives (image, label) pairs. Labels come as arrays like <code>[1]</code>, so we will squeeze them later.
train = PneumoniaMNIST(split='train', download=True, transform=tf)
test  = PneumoniaMNIST(split='test',  download=True, transform=tf)
#@ Make batches :: The DataLoader groups 64 images into one tensor of shape (64, 1, 28, 28) and shuffles them every epoch. The test loader does not need shuffling.
train_dl = DataLoader(train, batch_size=64, shuffle=True)
test_dl  = DataLoader(test,  batch_size=256)
</py>`,

String.raw`
<h2>Code: model, training loop and evaluation</h2>
<py>
#@ Build the model :: Two conv blocks find patterns and shrink the image (28 to 14 to 7). The final linear layer turns 32 x 7 x 7 = 1568 numbers into 2 class scores (logits). Section 2 explains every piece.
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28 -> 14
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
    nn.Flatten(), nn.Linear(32 * 7 * 7, 2))
#@ Choose the optimizer and the loss :: Adam with learning rate 0.001 is a common starting point. Cross-entropy is the standard loss for classification.
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

#@ Loop over the data :: One epoch is one pass over all training images. <code>model.train()</code> puts layers in training mode, then we take one batch at a time.
for epoch in range(5):
    model.train()
    for x, y in train_dl:
        #@ Fix the label shape :: Labels shaped (64, 1) become (64,) integers, which <code>CrossEntropyLoss</code> expects.
        y = y.squeeze(1).long()
        #@ Forward pass :: The model gives logits of shape (64, 2); the loss compares them with the true labels.
        logits = model(x)                                # forward
        loss = loss_fn(logits, y)
        #@ Backward pass and update :: Gradients add up by default, so we clear them first. <code>backward()</code> runs backpropagation and stores a gradient in every weight. <code>step()</code> applies the update \(\theta \leftarrow \theta - \eta \cdot \text{(Adam-adjusted gradient)}\).
        opt.zero_grad()
        loss.backward()                                  # backward
        opt.step()                                       # update
    print(epoch, loss.item())

#@ Evaluate on the test set :: At test time we switch off gradient tracking to save memory, collect the probability of class 1 for every image, and report accuracy and AUROC.
from sklearn.metrics import roc_auc_score
model.eval(); ps, ys = [], []
with torch.no_grad():
    for x, y in test_dl:
        ps.append(model(x).softmax(1)[:, 1]); ys.append(y.squeeze(1))
p, y = torch.cat(ps), torch.cat(ys)
print('acc', ((p > 0.5).long() == y).float().mean().item(), 'auc', roc_auc_score(y, p))
</py>
<div class="key"><b>Keep this loop in mind.</b> Every FL and CL method in this course only changes: what data goes in, what extra term is added to the loss, or what happens to the weights after training.</div>`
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
["Why activations", "Without non-linear activations, stacked layers equal a single linear layer."]
]
});
