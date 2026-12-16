COURSE.push({
id: 'cl', title: 'What is continual learning?', sub: 'Forgetting, scenarios, metrics, and how it touches FL',
slides: [
String.raw`
<p class="sec-tag">Section 9</p>
<h2>Continual learning: learning like a doctor, not like a hard drive</h2>
<div class="two">
<div>
<p>A radiologist learns about pneumonia in training, about COVID-19 in 2020, and about a new MRI sequence in 2023, and still remembers pneumonia. Neural networks, by default, do not.</p>
<p><b>Continual learning</b> (also lifelong or incremental learning): a model learns from a sequence of tasks or a changing data stream</p>
\[ \mathcal{D}_1,\ \mathcal{D}_2,\ \dots,\ \mathcal{D}_T \]
<p>where at time \(t\) it sees mainly \(\mathcal{D}_t\) (plus perhaps a small memory), and must do well on <b>all</b> tasks seen so far.</p>
<h3>Constraints that make it hard</h3>
<ul><li>Old data is gone or limited (privacy, storage, retention rules).</li><li>Memory and compute must not grow without limit.</li><li>Retraining from scratch every time is too expensive or impossible.</li></ul>
</div>
<div>${flow([['Task 1','pneumonia vs normal'],['Task 2','add COVID-19'],['Task 3','images from a new scanner'],['Test','all of the above, at once','f']],'v')}</div>
</div>
${ref('De Lange et al., "A Continual Learning Survey: Defying Forgetting in Classification Tasks", IEEE TPAMI 2021; Wang et al., IEEE TPAMI 2024.')}`,

String.raw`
<h2>Catastrophic forgetting</h2>
<div class="two">
<div>
<p>Train a network on task A, then on task B only. Accuracy on A often collapses, sometimes to chance level. This was observed early by McCloskey and Cohen (1989) and reviewed by French (1999, Trends in Cognitive Sciences).</p>
<h3>Why it happens</h3>
<ul>
<li>All tasks share the <b>same weights</b>.</li>
<li>Gradient descent on task B only looks at B's loss. It happily changes weights that A needed.</li>
<li>Nothing in the loss says "keep A working".</li>
</ul>
<p>In class-incremental learning there is an extra cause: the classifier becomes <b>biased towards new classes</b> because only they appear in recent training (Wu et al., CVPR 2019, BiC).</p>
</div>
<div class="card"><h3>See it live</h3><p>Section 10 has a simulation of two tasks as two loss bowls in a 2D weight space. With plain fine-tuning the weights slide into B's bowl and leave A's bowl. EWC and replay keep them in the overlap.</p>
<p>A good mental picture: there is usually a region of weights that works for both tasks. Plain training on B just does not look for it.</p></div>
</div>`,

String.raw`
<h2>The stability-plasticity dilemma</h2>
<div class="two">
<div>
<p><b>Stability</b>: keep old knowledge. <b>Plasticity</b>: learn new knowledge. Too much of one destroys the other.</p>
${tbl(['Too stable','Balanced','Too plastic'],[['freeze everything: never forgets, never learns','learns B, keeps most of A','fine-tune freely: learns B, forgets A']])}
<p>Every CL method is a way to set this balance, usually with a strength knob like \(\lambda\) in EWC or the replay ratio. The idea comes from neuroscience (Grossberg, 1980s; reviewed by Mermillod et al., Frontiers in Psychology 2013).</p>
</div>
<div class="card"><h3>The "stability gap"</h3><p>De Lange, van de Ven and Tuytelaars (ICLR 2023) found that even good methods (like replay) show a sharp temporary drop in old-task accuracy right when a new task starts, which then partly recovers. Only measuring at the end of each task hides it. Evaluate often during training if your application cannot tolerate dips, as in clinical use.</p></div>
</div>`,

String.raw`
<h2>The three scenarios (and why papers disagree on results)</h2>
<p class="lead">van de Ven, Tuytelaars and Tolias (Nature Machine Intelligence 2022) showed the same method can look great or terrible depending on the scenario. Always state which one you use.</p>
${tbl(['Scenario','At test time','Medical example','Difficulty'],[
['Task-incremental (Task-IL)','the task ID is given; separate output head per task','"this is a chest task, which disease?" vs "this is a skin task, which lesion?"','easiest'],
['Domain-incremental (Domain-IL)','same classes, input distribution changes; no task ID needed','pneumonia yes/no, but images come from scanner A, then B, then C','medium'],
['Class-incremental (Class-IL)','new classes added; one shared head over all classes; must also tell which task a sample is from','classes: normal, pneumonia; later add COVID-19, then tuberculosis','hardest']
])}
<svg class="fig" viewBox="0 0 720 150" role="img" aria-label="Task-IL has separate heads, Domain-IL one head same classes, Class-IL one growing head">
<rect x="20" y="40" width="80" height="70" rx="8" class="bxf"/><text x="60" y="80" text-anchor="middle" class="tf">body</text>
<rect x="130" y="25" width="70" height="30" rx="6" class="bx"/><text x="165" y="45" text-anchor="middle" class="tx">head 1</text>
<rect x="130" y="95" width="70" height="30" rx="6" class="bx"/><text x="165" y="115" text-anchor="middle" class="tx">head 2</text>
<path d="M100 60 L128 42 M100 90 L128 108" class="ln"/><text x="110" y="145" text-anchor="middle" class="tm">Task-IL</text>
<rect x="270" y="40" width="80" height="70" rx="8" class="bxf"/><text x="310" y="80" text-anchor="middle" class="tf">body</text>
<rect x="380" y="60" width="90" height="30" rx="6" class="bx"/><text x="425" y="80" text-anchor="middle" class="tx">normal | sick</text>
<path d="M350 75 L378 75" class="ln"/><text x="370" y="145" text-anchor="middle" class="tm">Domain-IL: inputs change</text>
<rect x="520" y="40" width="80" height="70" rx="8" class="bxf"/><text x="560" y="80" text-anchor="middle" class="tf">body</text>
<rect x="630" y="45" width="70" height="60" rx="6" class="bxa"/><text x="665" y="70" text-anchor="middle" class="tx">c1 c2</text><text x="665" y="92" text-anchor="middle" class="tx">c3 c4 …</text>
<path d="M600 75 L628 75" class="ln"/><text x="615" y="145" text-anchor="middle" class="tm">Class-IL: head grows</text>
</svg>`,

String.raw`
<h2>More settings you will meet</h2>
<div class="three">
<div class="card"><h3>Task-free / online CL</h3><p>No clear task boundaries; data arrives as a stream, often seen only once (single pass). Aljundi, Kelchtermans and Tuytelaars (CVPR 2019, "Task-Free Continual Learning"). Closest to a real hospital feed.</p></div>
<div class="card"><h3>Blurry boundaries</h3><p>Tasks overlap: some old classes keep appearing in new tasks (Bang et al., CVPR 2021, Rainbow Memory; Koh et al., ICLR 2022, i-Blurry).</p></div>
<div class="card"><h3>Few-shot class-incremental</h3><p>New classes come with only a handful of examples (Tao et al., CVPR 2020). Very relevant for rare diseases.</p></div>
<div class="card"><h3>Exemplar-free</h3><p>Storing any old samples is forbidden: a key constraint for privacy-sensitive medicine.</p></div>
<div class="card"><h3>Continual pre-training / foundation models</h3><p>Keep updating a large pre-trained model with new data, or adapt it with prompts and adapters.</p></div>
<div class="card"><h3>Continual segmentation</h3><p>New organs or structures to segment over time; old labels may be missing in new data ("background shift", Cermelli et al., CVPR 2020, MiB).</p></div>
</div>`,

String.raw`
<h2>Measuring continual learning: the accuracy matrix</h2>
<div class="two">
<div>
<p>Let \(R_{i,j}\) = test accuracy on task \(j\) after training on task \(i\). After all \(T\) tasks:</p>
\[ \text{ACC} = \frac{1}{T}\sum_{j=1}^{T} R_{T,j} \]
\[ \text{BWT} = \frac{1}{T-1}\sum_{j=1}^{T-1} \big(R_{T,j} - R_{j,j}\big) \]
\[ \text{FWT} = \frac{1}{T-1}\sum_{j=2}^{T} \big(R_{j-1,j} - \bar b_j\big) \]
<ul>
<li><b>ACC</b>: final average accuracy over all tasks.</li>
<li><b>BWT</b> (backward transfer): how learning later tasks changed earlier ones. Negative = forgetting.</li>
<li><b>FWT</b> (forward transfer): did earlier tasks help on a task before training on it? \(\bar b_j\) is accuracy of a randomly initialised model.</li>
<li><b>Forgetting</b> (Chaudhry et al., ECCV 2018): for each old task, best accuracy ever minus final accuracy, averaged.</li>
</ul>
<p class="ref">Lopez-Paz & Ranzato, "Gradient Episodic Memory for Continual Learning", NeurIPS 2017.</p>
</div>
<div>${sim('metrics')}</div>
</div>`,

String.raw`
<h2>Why medicine needs continual learning</h2>
<div class="two">
<div>
<ul>
<li><b>Scanners and protocols change</b>: Perkonigg et al. (Nature Communications 2021) showed models degrade under CT scanner and protocol changes and proposed a dynamic memory to adapt continually.</li>
<li><b>New diseases and new classes</b>: COVID-19 is the textbook case.</li>
<li><b>New hospitals and populations</b> join over time.</li>
<li><b>Data cannot be kept forever</b>: retention limits and privacy rules.</li>
<li><b>Retraining is costly</b> and every new version needs validation.</li>
</ul>
</div>
<div class="card"><h3>Regulation is moving too</h3>
<p>Lee and Lee (Lancet Digital Health 2020, "Clinical applications of continual learning machine learning") discuss benefits and risks of models that keep learning in the clinic.</p>
<p>The US FDA introduced the idea of a <b>Predetermined Change Control Plan</b>: manufacturers describe in advance how an AI device will be updated and validated. Continual learning research that comes with clear monitoring and validation is far easier to translate.</p></div>
</div>`,

String.raw`
<h2>Always report the bounds: joint training and fine-tuning</h2>
<div class="two">
<div class="card"><h3>Upper bound: joint training</h3><p>Train once on all tasks' data together (no forgetting possible). What we would get if we could keep everything. Your method should approach it.</p></div>
<div class="card"><h3>Lower bound: fine-tuning</h3><p>Train on each task in order with nothing against forgetting. Your method must clearly beat it.</p></div>
</div>
<p>In FCL the matching bounds are: <b>centralised joint training</b> (all hospitals, all tasks pooled) as the upper bound, and <b>FedAvg + fine-tuning</b> across tasks as the lower bound. Also add simple strong baselines like experience replay; <b>GDumb</b> (Prabhu et al., ECCV 2020), which only greedily stores a balanced memory and retrains on it, embarrassingly beat many complex methods.</p>`,

String.raw`
<h2>The families of continual learning methods</h2>
${tbl(['Family','Idea','Classic examples','Stores old data?'],[
['Regularization (weights)','penalise changing important weights','EWC, SI, MAS','no'],
['Regularization (function / distillation)','keep the new model\'s outputs close to the old model\'s','LwF','no'],
['Replay (rehearsal)','mix stored old samples into new training','ER, iCaRL, GEM, A-GEM, DER++','yes'],
['Generative / feature replay','generate pseudo-samples or features of old tasks','DGR, brain-inspired replay','no raw data'],
['Architecture / parameter isolation','separate parameters per task, or grow the network','PNN, PackNet, HAT, SupSup','no'],
['Optimization-based','constrain gradient directions','GEM, A-GEM, OWM','sometimes'],
['Pre-trained model based','frozen backbone + prompts, adapters or prototypes','L2P, DualPrompt, CODA-Prompt, RanPAC','no']
])}
<p>Section 10 goes through each in detail with code. Section 11 shows how each family is adapted to federated settings.</p>`,

String.raw`
<h2>How continual learning affects us in federated learning</h2>
<div class="two">
<div>
<h3>1. FL already contains forgetting</h3>
<p>During local training a hospital's model forgets what other hospitals taught the global model. That is client drift seen as forgetting:</p>
<ul>
<li><b>FedCurv</b> (Shoham et al., 2019) adds an EWC penalty using other clients' Fisher information.</li>
<li><b>FedNTD</b> (Lee et al., NeurIPS 2022) distils global knowledge during local updates.</li>
</ul>
<h3>2. Data over time makes it twice as hard</h3>
<ul>
<li><b>Temporal forgetting</b>: each client forgets its own old tasks.</li>
<li><b>Spatial forgetting / inter-client interference</b>: averaging with clients that learn different tasks overwrites knowledge.</li>
</ul>
</div>
<div class="card"><h3>3. FL constraints restrict which CL methods work</h3>
<ul>
<li>Replay buffers may break privacy rules or retention limits.</li>
<li>Methods that grow the network per task multiply communication.</li>
<li>Methods needing the task ID at test time fail in class-IL across hospitals.</li>
<li>Generators trained on the server need data or tricks (data-free distillation).</li>
</ul>
<p>That is why FCL is its own research area, not just "FL + any CL method".</p></div>
</div>`,

String.raw`
<h2>Code: see forgetting happen and build the accuracy matrix</h2>
<p class="lead">Architecture: split BloodMNIST's 8 classes into 4 tasks of 2 classes (class-incremental). Train in order with plain fine-tuning; after each task, test on every task.</p>
<py>
#@ Define the tasks :: Four tasks with two classes each. <code>task_subset</code> keeps only the images whose labels belong to that task.
import numpy as np, torch
from torch.utils.data import Subset, DataLoader

TASKS = [[0, 1], [2, 3], [4, 5], [6, 7]]
def task_subset(ds, classes):
    y = ds.labels.squeeze()
    return Subset(ds, np.where(np.isin(y, classes))[0])

#@ Measure accuracy :: Count correct predictions on a dataset with gradients switched off.
def accuracy(model, ds):
    model.eval(); correct = n = 0
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=256):
            correct += (model(x).argmax(1) == y.squeeze(-1)).sum().item(); n += len(x)
    return correct / n

#@ One head for all classes :: Class-incremental: a single 8-way head, and no task ID at test time. R is the accuracy matrix.
model = SmallCNN(in_ch=3, num_classes=8)                     # one head over all 8 classes
R = np.zeros((len(TASKS), len(TASKS)))
#@ Train task by task :: <code>train_one</code> is the loop from section 1 wrapped in a function. Nothing protects old tasks. After training on task \(i\) we test on every task and fill row \(i\) of R.
for i, cls in enumerate(TASKS):
    train_one(model, DataLoader(task_subset(train, cls), batch_size=64, shuffle=True), epochs=3)
    for j, cls_j in enumerate(TASKS):
        R[i, j] = accuracy(model, task_subset(test, cls_j))
#@ Report ACC and BWT :: Expect old tasks near 0% at the end: the head only predicts the newest classes. That is catastrophic forgetting plus classifier bias, the baseline every method in section 10 must beat.
print(np.round(R, 2))
T = len(TASKS)
print('ACC', R[-1].mean(), 'BWT', np.mean([R[-1, j] - R[j, j] for j in range(T - 1)]))
</py>`
],
quiz: [
["Continual learning means:", ["Training once on all data", "Learning from a sequence of tasks or changing data while keeping old skills", "Training forever on the same data", "Federated averaging"], 1, "Sequential learning without full access to old data."],
["Catastrophic forgetting is:", ["Slow training", "Sharp loss of old-task performance after learning a new task", "Overfitting", "Losing the dataset"], 1, "Observed since McCloskey & Cohen (1989)."],
["The stability-plasticity dilemma is the balance between:", ["Speed and memory", "Keeping old knowledge and learning new knowledge", "CPU and GPU", "Privacy and accuracy"], 1, "Too stable cannot learn; too plastic forgets."],
["Which scenario gives the task ID at test time?", ["Class-IL", "Domain-IL", "Task-IL", "None"], 2, "Task-incremental learning provides the task identity."],
["Same classes, but images come from a new scanner. Scenario?", ["Task-IL", "Domain-IL", "Class-IL", "Few-shot"], 1, "The label space is fixed, the input distribution changes."],
["Adding COVID-19 as a new class to a chest X-ray model with one head is:", ["Task-IL", "Domain-IL", "Class-IL", "Vertical FL"], 2, "New classes in a shared head: class-incremental."],
["Which is usually the hardest scenario?", ["Task-IL", "Domain-IL", "Class-IL", "They are equal"], 2, "Class-IL must discriminate across all classes without task identity."],
["BWT measures:", ["Speed", "How later learning changed earlier tasks' accuracy (negative means forgetting)", "Communication", "Model size"], 1, "Backward transfer averages R_T,j − R_j,j."],
["R = [[0.9, 0.1],[0.5, 0.8]]. ACC after 2 tasks is:", ["0.85", "0.65", "0.5", "0.8"], 1, "(0.5 + 0.8)/2 = 0.65."],
["For the same R, BWT is:", ["−0.4", "0.4", "−0.1", "0"], 0, "R_2,1 − R_1,1 = 0.5 − 0.9 = −0.4."],
["Why is fine-tuning called the lower bound?", ["It forgets most, with no protection", "It is the best", "It uses all data", "It is federated"], 0, "Sequential training without anti-forgetting measures."],
["Joint training is the upper bound because:", ["It is fastest", "It trains on all tasks' data together, so nothing is forgotten", "It uses replay", "It uses EWC"], 1, "It represents the ideal of keeping all data."],
["GDumb showed that:", ["Complex methods always win", "A simple balanced memory with retraining can beat many complex CL methods", "Replay never works", "Task IDs are useless"], 1, "Prabhu et al., ECCV 2020."],
["In class-IL, besides weight overwriting, a major cause of forgetting is:", ["Too much data", "Classifier bias toward recent classes", "GPU errors", "Normalization"], 1, "Recent classes dominate training, biasing the head (BiC, WA)."],
["The 'stability gap' refers to:", ["Gap between train and test", "A temporary sharp drop in old-task accuracy at the start of a new task, even for good methods", "Communication delay", "Gap between bounds"], 1, "De Lange et al., ICLR 2023."],
["How does CL already appear inside ordinary FL?", ["It does not", "Local training forgets global knowledge from other clients (drift as forgetting)", "Through encryption", "Only in vertical FL"], 1, "FedCurv and FedNTD exploit this view."],
["In FCL, 'spatial' forgetting means:", ["Forgetting images' spatial layout", "Losing knowledge through aggregation with clients learning different tasks", "Forgetting old tasks locally", "Memory overflow"], 1, "Inter-client interference during aggregation."],
["FWT compares R_{j−1,j} with:", ["R_{j,j}", "The accuracy of a randomly initialized model on task j", "R_{T,j}", "Joint training"], 1, "Forward transfer measures help from earlier tasks before training on task j."],
["Why are network-growing CL methods awkward in FL?", ["They forget more", "Model size and communication grow with each task", "They need labels", "They cannot use CNNs"], 1, "Every round would ship a larger model."],
["In the slide's forgetting code, why do old tasks drop to near 0% rather than just lower?", ["Bad data", "The shared head is trained only on new classes, so it never predicts old ones", "Learning rate zero", "Test set empty"], 1, "Class-IL with plain fine-tuning drives logits of absent classes down."]
],
cards: [
["Continual learning", "Learn tasks D1..DT in order, keep performing on all, with limited access to old data."],
["Catastrophic forgetting", "New-task training overwrites shared weights needed by old tasks."],
["Stability vs plasticity", "Keep old vs learn new; every method sets this balance."],
["Task-IL", "Task ID known at test, separate heads; easiest."],
["Domain-IL", "Same classes, input distribution shifts (new scanner)."],
["Class-IL", "New classes in one head; no task ID; hardest."],
["ACC", "Mean of final row: (1/T) Σ_j R_T,j."],
["BWT", "(1/(T−1)) Σ_{j<T} (R_T,j − R_j,j); negative = forgetting."],
["FWT", "(1/(T−1)) Σ_{j≥2} (R_{j−1,j} − b_j)."],
["Bounds", "Upper: joint training. Lower: fine-tuning. FCL: centralized joint vs FedAvg+FT."],
["Stability gap", "Temporary drop of old-task accuracy at each new task start."],
["CL inside FL", "Client drift = forgetting global knowledge (FedCurv, FedNTD)."]
]
});
