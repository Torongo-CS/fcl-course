COURSE.push({
id: 'lab', title: 'Coding lab: a mini FCL system', sub: '4 hospitals, 4 tasks, 4 strategies, real code',
slides: [
String.raw`
<p class="sec-tag">Section 13</p>
<h2>What we will build</h2>
<div class="two">
<div>
<p>A complete, small federated class-incremental experiment you can run on a laptop CPU in minutes:</p>
<ul>
<li><b>Data</b>: BloodMNIST (8 blood cell types, 28 x 28 colour images, from MedMNIST v2).</li>
<li><b>4 hospitals</b>: training images split with Dirichlet \(\alpha = 0.5\).</li>
<li><b>4 tasks</b>: classes {0,1}, then {2,3}, then {4,5}, then {6,7}. One shared 8-way head, no task ID at test time (class-IL).</li>
<li><b>Server</b>: FedAvg, 10 rounds per task.</li>
<li><b>Strategies</b>: fine-tune (lower bound), EWC, LwF, replay.</li>
<li><b>Output</b>: the accuracy matrix \(R\), ACC and BWT for each strategy.</li>
</ul>
</div>
<div>${flow([['data.py','load, split into tasks and hospitals'],['model.py','SmallCNN with GroupNorm'],['cl.py','EWC, KD loss, reservoir buffer (from sections 10)'],['client.py','local training with a strategy; end-of-task hook'],['run.py','tasks × rounds × clients, FedAvg, evaluation','f']],'v')}</div>
</div>
<p>Install: <code>pip install torch torchvision medmnist numpy</code>. Put all files in one folder and run <code>python run.py</code>. All functions reused from earlier sections are repeated here so the lab is self-contained.</p>`,

String.raw`
<h2>Step 1: data.py, tasks and hospitals</h2>
<py>
#@ Four tasks :: Two blood cell classes per task, as in section 9.
import numpy as np, torch
from torch.utils.data import Subset, DataLoader
import torchvision.transforms as T
from medmnist import BloodMNIST

TASKS = [[0, 1], [2, 3], [4, 5], [6, 7]]

#@ Load BloodMNIST :: Train and test splits, normalized to roughly -1 to 1.
def load():
    tf = T.Compose([T.ToTensor(), T.Normalize([.5] * 3, [.5] * 3)])
    return (BloodMNIST(split='train', download=True, transform=tf),
            BloodMNIST(split='test', download=True, transform=tf))

#@ Non-IID split :: The Dirichlet split from section 8, returning index arrays.
def dirichlet_split(labels, n_clients, alpha, seed=0, min_size=20):
    rng = np.random.default_rng(seed)
    while True:
        idx = [[] for _ in range(n_clients)]
        for c in np.unique(labels):
            ids = np.where(labels == c)[0]; rng.shuffle(ids)
            cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(n_clients))) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)): idx[k] += part.tolist()
        if min(map(len, idx)) >= min_size: return [np.array(i) for i in idx]

#@ Hospital × task loaders :: First decide which images belong to which hospital (non-IID). Then cut each hospital's images into the 4 tasks by class. <code>loaders[k][t]</code> = hospital k's data for task t. Some can be empty when α is small: real life too.
def client_task_loaders(train, n_clients=4, alpha=0.5, bs=32, seed=0):
    y = train.labels.squeeze()
    parts = dirichlet_split(y, n_clients, alpha, seed)
    return [[DataLoader(Subset(train, p[np.isin(y[p], cls)].tolist()),
                        batch_size=bs, shuffle=True) for cls in TASKS] for p in parts]

#@ Test sets per task :: One shared test set per task, used to fill the accuracy matrix.
def task_test_sets(test):
    y = test.labels.squeeze()
    return [Subset(test, np.where(np.isin(y, cls))[0].tolist()) for cls in TASKS]
</py>`,

String.raw`
<h2>Step 2: model.py and cl.py (the tools)</h2>
<py>
#@ model.py: the network :: Three conv blocks with GroupNorm (FL-friendly). Global average pooling is written as <code>.mean((2, 3))</code>: average over height and width.
# ---- model.py
import torch.nn as nn
def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                                      nn.GroupNorm(8, o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
class SmallCNN(nn.Module):
    def __init__(self, in_ch=3, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(block(in_ch, 32), block(32, 64), block(64, 128))
        self.head = nn.Linear(128, num_classes)
    def forward(self, x): return self.head(self.features(x).mean((2, 3)))

#@ cl.py: distillation loss :: The same KD loss as section 10, used by LwF.
# ---- cl.py
import random, torch, torch.nn.functional as F
def kd_loss(s, t, T=2.0):
    return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction='batchmean') * T * T

#@ Reservoir buffer :: As in section 10: a fair random sample of everything seen, at a fixed size.
class Reservoir:
    def __init__(self, size): self.size, self.seen, self.x, self.y = size, 0, [], []
    def add(self, xs, ys):
        for x, y in zip(xs, ys):
            if len(self.x) < self.size: self.x.append(x); self.y.append(y)
            else:
                j = random.randint(0, self.seen)
                if j < self.size: self.x[j], self.y[j] = x, y
            self.seen += 1
    def sample(self, k):
        ids = random.sample(range(len(self.x)), min(k, len(self.x)))
        return torch.stack([self.x[i] for i in ids]), torch.stack([self.y[i] for i in ids])

#@ EWC: build the Fisher :: One (Fisher, anchor) pair per finished task, exactly as in section 10, with a simpler per-sample loop.
class EWC:
    def __init__(self): self.terms = []
    def consolidate(self, model, loader, n_batches=10):
        fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        model.eval(); count = 0
        for b, (x, _) in enumerate(loader):
            if b >= n_batches: break
            for xi in x:                                                # per-sample squared grads
                model.zero_grad()
                logp = F.log_softmax(model(xi[None]), 1)[0]
                y = torch.multinomial(logp.exp(), 1).item()
                logp[y].backward()
                for n, p in model.named_parameters(): fisher[n] += p.grad.detach() ** 2
                count += 1
        anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.terms.append(({n: f / max(count, 1) for n, f in fisher.items()}, anchor))
    #@ EWC penalty :: Fisher times squared distance to each anchor, summed.
    def penalty(self, model):
        return sum((F_[n] * (p - A[n]) ** 2).sum() for F_, A in self.terms
                   for n, p in model.named_parameters())
</py>`,

String.raw`
<h2>Step 3: client.py, one hospital with a strategy</h2>
<py>
#@ Each hospital's memory :: A hospital holds its task loaders and its own memory: buffer, EWC terms, or an old model. Memory never leaves the hospital.
import copy, torch, torch.nn.functional as F
from cl import kd_loss, Reservoir, EWC
from data import TASKS

class Client:
    def __init__(self, loaders, method, lam, buf_size=200):
        self.loaders, self.method, self.lam = loaders, method, lam
        self.buf = Reservoir(buf_size) if method == 'replay' else None
        self.ewc = EWC() if method == 'ewc' else None
        self.old, self.seen = None, []                                  # old model, old classes

    #@ Skip if no data :: If this hospital has no data for the current task, it sits this round out.
    def train(self, global_model, t, epochs=1, lr=0.05):
        loader = self.loaders[t]
        if len(loader.dataset) == 0: return None, 0
        #@ Normal local training :: Copy the global model and train with SGD on this task's data.
        model = copy.deepcopy(global_model); model.train()
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        for _ in range(epochs):
            for x, y in loader:
                y = y.squeeze(-1).long()
                logits = model(x)
                loss = F.cross_entropy(logits, y)
                #@ Add EWC :: A spring penalty towards the global weights at the end of each previous task.
                if self.method == 'ewc' and self.ewc.terms:
                    loss = loss + self.lam / 2 * self.ewc.penalty(model)
                #@ Add LwF :: Distil the previous global model's answers on old classes, computed on the new images.
                if self.method == 'lwf' and self.old is not None:
                    with torch.no_grad(): old_logits = self.old(x)
                    loss = loss + self.lam * kd_loss(logits[:, self.seen], old_logits[:, self.seen])
                #@ Add replay :: An extra batch from the hospital's own buffer of old images.
                if self.method == 'replay' and self.buf.x:
                    bx, by = self.buf.sample(len(x))
                    loss = loss + F.cross_entropy(model(bx), by)
                #@ Update and return :: Backpropagate, step, then return weights and data size for FedAvg.
                opt.zero_grad(); loss.backward(); opt.step()
        return model.state_dict(), len(loader.dataset)

    #@ End of task :: Called after the last round of a task. Note the anchors and the old model are the <b>global</b> model after aggregation, the knowledge everyone agreed on.
    def end_task(self, global_model, t):
        loader = self.loaders[t]
        if self.method == 'replay':
            for x, y in loader: self.buf.add(x, y.squeeze(-1).long())
        if self.method == 'ewc' and len(loader.dataset):
            self.ewc.consolidate(copy.deepcopy(global_model), loader)
        if self.method == 'lwf':
            self.old = copy.deepcopy(global_model).eval()
        self.seen += TASKS[t]
</py>`,

String.raw`
<h2>Step 4: run.py, the federated continual loop</h2>
<py>
#@ Imports :: The pieces from data.py, model.py and client.py.
import copy, random, numpy as np, torch
from torch.utils.data import DataLoader
from data import TASKS, load, client_task_loaders, task_test_sets
from model import SmallCNN
from client import Client

#@ FedAvg and accuracy helpers :: The same as in sections 4 and 9.
def fedavg(states, sizes):
    tot = sum(sizes); out = copy.deepcopy(states[0])
    for k in out:
        if out[k].is_floating_point():
            out[k] = sum(s[k] * (n / tot) for s, n in zip(states, sizes))
    return out

def accuracy(model, ds):
    model.eval(); c = n = 0
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=512):
            c += (model(x).argmax(1) == y.squeeze(-1)).sum().item(); n += len(x)
    return c / n

#@ Set up the experiment :: Fix all random seeds (later run seeds 0, 1, 2 and report mean ± std). Load data, create 4 hospitals and an empty accuracy matrix R.
def run(method, lam=0.0, rounds=10, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train, test = load()
    clients = [Client(l, method, lam) for l in client_task_loaders(train, seed=seed)]
    tests = task_test_sets(test)
    g = SmallCNN()
    T = len(TASKS); R = np.zeros((T, T))
    #@ Tasks, then rounds :: Outer loop: tasks arrive one after another (all hospitals switch together: synchronous FCL). Inner loop: communication rounds; each hospital trains, then FedAvg over hospitals that had data.
    for t in range(T):                                                     # tasks
        for r in range(rounds):                                            # rounds
            res = [c.train(g, t) for c in clients]
            res = [(s, n) for s, n in res if n > 0]
            g.load_state_dict(fedavg(*zip(*res)))
        #@ End of task and evaluation :: Buffers, Fisher and old model are updated at each hospital, then the global model is tested on every task seen so far.
        for c in clients: c.end_task(g, t)
        R[t] = [accuracy(g, ds) if j <= t else 0 for j, ds in enumerate(tests)]
        print(method, 'after task', t, np.round(R[t, :t + 1], 3))
    #@ Final metrics :: ACC = mean accuracy over all tasks at the end. BWT = how much old tasks changed (negative means forgetting).
    acc = R[-1].mean(); bwt = np.mean([R[-1, j] - R[j, j] for j in range(T - 1)])
    return R, acc, bwt

#@ Compare four methods :: Strengths \(\lambda\) are starting points only; tune them on a validation split, never on the test set.
if __name__ == '__main__':
    for method, lam in [('finetune', 0), ('ewc', 100), ('lwf', 1.0), ('replay', 0)]:
        R, acc, bwt = run(method, lam)
        print(f'{method:9s} ACC={acc:.3f}  BWT={bwt:.3f}')
</py>`,

String.raw`
<h2>What to expect, and why</h2>
<div class="two">
<div>
<p>Run it and fill your own table (numbers depend on seed, hardware and versions, so we do not print fake ones here):</p>
${tbl(['Strategy','Expected pattern','Reason'],[
['Fine-tune','old tasks near 0% at the end; strongly negative BWT','class-IL head only sees new classes'],
['EWC','small improvement over fine-tune in this class-IL setup','weight penalties do not fix the classifier bias; van de Ven et al. (2022) report the same for class-IL'],
['LwF','better than fine-tune, worse than replay','distillation on new images keeps some old-class scores alive'],
['Replay (200 per hospital)','clearly the best ACC and least forgetting','real old samples correct both features and head']
])}
</div>
<div class="card"><h3>Exercises (each is a mini research question)</h3>
<ol>
<li>Change α to 0.1 and 5.0. How do forgetting and accuracy change?</li>
<li>Buffer 20, 50, 200, 1000. Plot ACC vs memory.</li>
<li>Add the FedProx term to the client loss. Does it help FCL?</li>
<li>Combine replay + LwF (closer to iCaRL). Better?</li>
<li>Replace FedAvg with FedBN-style local normalization (needs BatchNorm). Try domain-incremental tasks: OrganAMNIST, OrganCMNIST, OrganSMNIST share 11 labels but different views.</li>
<li>Make it asynchronous: hospitals start task t+1 at different rounds.</li>
<li>Measure communication (MB) and time per round.</li>
</ol></div>
</div>`,

String.raw`
<h2>Debugging and good habits (this is where beginners lose weeks)</h2>
<div class="two">
<div class="card"><h3>When something looks wrong</h3>
<ul>
<li><b>Overfit one tiny batch first</b>: a correct model reaches ~100% training accuracy on 32 images. If not, there is a bug.</li>
<li><b>Print shapes</b> at every step when you change the model.</li>
<li><b>Loss is NaN</b>: lower the learning rate, check a huge λ, check division by zero in normalizations.</li>
<li><b>FL accuracy stuck at chance</b>: check that you load the aggregated state into the model you evaluate; check labels shape (N,1) vs (N,).</li>
<li><b>Centralised sanity check</b>: 1 client with all data must match normal training.</li>
<li><b>IID sanity check</b>: with α = 1000, FedAvg should be close to centralised.</li>
</ul></div>
<div class="card"><h3>Habits</h3>
<ul>
<li>Log every run's config (α, seed, λ, rounds) with its results in a CSV or Weights & Biases.</li>
<li>Keep code in git; tag the commit used for each table.</li>
<li>Write the experiment script so one command reproduces a table.</li>
<li>Start small (MedMNIST, small CNN) and scale only once results make sense.</li>
<li>Use the same evaluation function for all methods.</li>
<li>Read the official code of a paper before reimplementing it; differences hide in details.</li>
</ul></div>
</div>`,

String.raw`
<h2>Moving to a real framework: the same client in Flower</h2>
<p class="lead">Flower's API evolves between versions, so check the documentation of the version you install; the client idea below stays the same.</p>
<py>
#@ Send weights as NumPy :: Flower moves weights as lists of NumPy arrays.
import flwr as fl, torch

class HospitalClient(fl.client.NumPyClient):
    def __init__(self, model, loader, test_loader):
        self.model, self.loader, self.test_loader = model, loader, test_loader
    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.model.state_dict().values()]
    def set_parameters(self, params):
        keys = self.model.state_dict().keys()
        self.model.load_state_dict({k: torch.tensor(v) for k, v in zip(keys, params)})
    #@ Local training :: <code>fit</code> = our <code>Client.train</code>: load global weights, train, return weights and \(n_k\). Your CL logic (buffer, EWC, old model) lives inside this class.
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train_one(self.model, self.loader, epochs=int(config.get('epochs', 1)))
        return self.get_parameters({}), len(self.loader.dataset), {}
    #@ Local evaluation :: <code>evaluate</code> lets the server collect per-hospital metrics.
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = test_one(self.model, self.test_loader)
        return float(loss), len(self.test_loader.dataset), {'accuracy': float(acc)}

#@ Pick a server strategy :: Built-in strategies include FedAvg, FedProx, FedAdam, FedYogi, Krum, trimmed mean, and DP wrappers. Run clients and server in simulation or as separate processes on hospital machines.
strategy = fl.server.strategy.FedAvg(fraction_fit=1.0, min_fit_clients=4)
</py>`
],
quiz: [
["In the lab, how many classes does the shared head output?", ["2", "4", "8", "11"], 2, "One 8-way head over all BloodMNIST classes (class-IL)."],
["What does loaders[k][t] contain?", ["Test data for task t", "Hospital k's training data for task t", "All data", "The buffer"], 1, "Data is split first by hospital, then by task."],
["Why might a hospital return (None, 0) in a round?", ["It crashed", "It has no data for the current task, so it skips the round", "It is malicious", "The buffer is full"], 1, "Empty task loaders are allowed with small α."],
["Which strategy keeps real old images at each hospital?", ["EWC", "LwF", "Replay", "Fine-tune"], 2, "Replay uses a reservoir buffer."],
["Where does EWC's anchor come from in the lab?", ["Each client's local model", "The global model after the last round of the task", "Random", "The server's optimizer"], 1, "end_task consolidates a copy of the global model."],
["What does the outer loop in run.py iterate over?", ["Rounds", "Tasks", "Clients", "Batches"], 1, "Tasks arrive sequentially; rounds are inside."],
["Why fix random seeds?", ["Speed", "Reproducibility and fair comparison", "Privacy", "Accuracy"], 1, "Same seed, same split and initialization."],
["Why might EWC help little in this lab?", ["It is buggy", "In class-IL, weight penalties do not fix the classifier's bias toward new classes", "It uses too much memory", "It needs DP"], 1, "Consistent with van de Ven et al. (2022)."],
["In LwF, which logits are distilled?", ["All 8", "Only logits of classes seen before the current task", "Only new classes", "None"], 1, "logits[:, self.seen]."],
["How should λ values be chosen?", ["On the test set", "On a validation split", "Randomly", "Always 1"], 1, "Tuning on test data inflates results."],
["A good first sanity check for a new model is:", ["Train for a week", "Overfit one small batch to near 100% training accuracy", "Use DP", "Increase α"], 1, "If it cannot overfit a tiny batch, there is a bug."],
["With α = 1000 and 1 task, FedAvg should be:", ["Much worse than centralized", "Close to centralized training", "Random", "Better than centralized always"], 1, "Near-IID data makes FedAvg behave like centralized SGD."],
["Why does the fedavg function skip non-floating tensors?", ["They are secret", "Integer buffers cannot be averaged meaningfully", "They are on GPU", "They are labels"], 1, "Keeps counters from the first state."],
["What does R[t] = [... if j <= t else 0 ...] mean?", ["Future tasks are evaluated", "Only tasks seen so far are evaluated after task t", "All tasks are skipped", "Only task t"], 1, "Unseen tasks are not meaningful for class-IL accuracy."],
["To make the lab domain-incremental, you would:", ["Add more classes per task", "Keep the same labels but change the input domain per task (e.g. Organ A/C/S MNIST views)", "Remove the server", "Use one client"], 1, "Same label space, different image distributions."],
["Why compute Fisher with the global model at the end of a task rather than a local model?", ["It is faster", "The global model is what all hospitals agreed on and what will be trained next round", "Local models are not saved", "Fisher requires the server"], 1, "Anchoring to the shared model keeps penalties consistent across clients."],
["In Flower's NumPyClient, fit() must return:", ["Only weights", "Updated parameters, number of training examples, and a metrics dict", "Loss only", "Nothing"], 1, "(parameters, n_k, metrics)."],
["Which change would make the lab 'asynchronous FCL'?", ["Use FedProx", "Let hospitals start task t+1 at different rounds", "Increase buffer", "Lower lr"], 1, "Different task timing per client."],
["You see accuracy stuck at chance in FL but not centrally. A likely bug is:", ["Too many epochs", "Not loading the aggregated state into the evaluated model, or wrong label shape", "Using GroupNorm", "Seeds fixed"], 1, "Classic integration mistakes."],
["Why report results over several seeds?", ["Reviewers like big tables", "Single runs can vary a lot; mean ± std shows if differences are real", "It saves time", "Seeds change the model"], 1, "Variance across splits and inits can exceed method differences."]
],
cards: [
["Lab setup", "BloodMNIST, 4 hospitals (Dirichlet 0.5), 4 class-IL tasks, FedAvg, 10 rounds/task."],
["Split order", "First by hospital (non-IID), then by task (classes)."],
["Client memory", "Buffer (replay), Fisher+anchors (EWC) or old model (LwF) stay at the hospital."],
["End-of-task hook", "Update buffer, consolidate EWC on global model, snapshot old model, extend seen classes."],
["Expected ranking", "Replay > LwF > EWC ≈ fine-tune in class-IL."],
["Sanity checks", "Overfit tiny batch; 1 client = centralized; α large ≈ centralized."],
["Tuning rule", "Tune λ, buffer and lr on validation, never on test."],
["Reproducibility", "Seeds, config logging, git tags, one-command scripts."],
["Flower client", "get_parameters, fit (return params, n_k, metrics), evaluate."]
]
});
