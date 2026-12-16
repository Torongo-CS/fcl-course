COURSE.push({
id: 'kit', title: 'Backbones, datasets and tools', sub: 'Best CNNs and ViTs for FL, benchmarks, libraries',
slides: [
String.raw`
<p class="sec-tag">Section 8</p>
<h2>What makes a backbone "FL-friendly"?</h2>
<div class="three">
<div class="card"><h3>Small to send</h3><p>Every round uploads the trainable part. ResNet-18 ≈ 47 MB, ViT-B ≈ 344 MB in float32. Fewer trainable numbers = cheaper rounds.</p></div>
<div class="card"><h3>Robust normalization</h3><p>BatchNorm statistics clash across hospitals. Prefer GroupNorm or LayerNorm, or keep BN local (FedBN).</p></div>
<div class="card"><h3>Good starting point</h3><p>Pre-trained weights shrink the gap between IID and non-IID FL a lot (Nguyen et al., ICLR 2023, "Where to Begin?"; Chen et al., ICLR 2023, "On the Importance and Applicability of Pre-Training for Federated Learning").</p></div>
<div class="card"><h3>Robust to heterogeneity</h3><p>Transformers handled non-IID clients better than CNNs in Qu et al. (CVPR 2022, "Rethinking Architecture Design for Tackling Data Heterogeneity in Federated Learning"). Pieri et al. (CVPR 2023) ran a large study and also found architecture choice matters as much as the FL algorithm.</p></div>
<div class="card"><h3>Fits hospital hardware</h3><p>A 3D model must fit a single mid-range GPU at the smallest site. MobileNet or EfficientNet for weak clients.</p></div>
<div class="card"><h3>Ready for continual learning</h3><p>Prompt and adapter methods need a frozen pre-trained ViT; replay and EWC work on any backbone.</p></div>
</div>`,

String.raw`
<h2>Recommended backbones by task</h2>
${tbl(['Task','Solid choices','Notes'],[
['2D classification (X-ray, skin, fundus)','ResNet-18 / 50 (GroupNorm or FedBN), DenseNet-121, EfficientNet-B0, ConvNeXt-T','ResNet-18 is the FL/FCL paper default; DenseNet-121 common in chest X-ray'],
['Classification with pre-trained transformers','ViT-S/16, ViT-B/16, Swin-T, DeiT-S','needed for prompt-based CL (L2P, DualPrompt, CODA-Prompt)'],
['2D segmentation','U-Net (GN/IN), nnU-Net 2D configuration','prostate MRI and fundus FL benchmarks use 2D U-Nets'],
['3D segmentation (CT, MRI)','3D U-Net, nnU-Net 3D, Swin-UNETR, UNETR','FeTS federation used 3D U-Net style models'],
['Whole-slide pathology','frozen feature extractor (UNI, CTransPath) + attention MIL (CLAM)','only the small MIL head is federated'],
['Weak client devices','MobileNetV2/V3, EfficientNet-Lite','depthwise separable convs'],
['Low communication','frozen foundation model + LoRA / adapters / prompts / linear head','kilobytes to a few MB per round']
])}
<div class="key"><b>A safe default for your first FCL experiment:</b> ResNet-18 with GroupNorm, ImageNet-initialised if possible, on 2D medical images at 64 to 224 pixels. Then try a frozen ViT-S/16 with prompts or LoRA as a second backbone.</div>`,

String.raw`
<h2>How much does each round cost? Do the arithmetic</h2>
<div class="two">
<div>
\[ \text{MB per upload} \approx \frac{\#\text{trainable parameters} \times 4\ \text{bytes}}{10^6} \]
${tbl(['What is trained','Parameters','Upload'],[['Small CNN (section 2)','~19 k','0.08 MB'],['ResNet-18','11.7 M','~47 MB'],['ResNet-50','25.6 M','~102 MB'],['ViT-B/16 full','~86 M','~344 MB'],['ViT-B LoRA r=8 on q,v','~0.29 M','~1.2 MB'],['ViT-B linear head, 10 classes','7.7 k','0.03 MB']])}
</div>
<div class="card"><h3>Parameter-efficient fine-tuning (PEFT) in FL</h3>
<ul>
<li><b>LoRA</b> (Hu et al., ICLR 2022): add a low-rank update \(W + BA\) with \(B \in \mathbb{R}^{d\times r}, A \in \mathbb{R}^{r\times d}\), train only \(A, B\).</li>
<li><b>Adapters</b> (Houlsby et al., ICML 2019): small bottleneck MLPs inserted into each block.</li>
<li><b>Visual prompt tuning</b> (Jia et al., ECCV 2022): learnable extra tokens.</li>
<li>Federated versions: PromptFL (Guo et al., IEEE TMC 2023), FedPrompt (Zhao et al., ICASSP 2023), FFA-LoRA (Sun et al., ICLR 2024) which freezes \(A\) to make LoRA averaging consistent under DP.</li>
</ul>
<p>Subtle point: averaging \(A\) and \(B\) separately is not the same as averaging \(BA\). That is a known open issue.</p></div>
</div>`,

String.raw`
<h2>General FL benchmarks you will see in papers</h2>
${tbl(['Dataset','What','How it is split','Why used'],[
['MNIST, Fashion-MNIST','28 x 28 digits / clothing','Dirichlet or 2 classes per client','quick sanity checks'],
['FEMNIST (LEAF)','handwritten characters, 62 classes','naturally by writer (3,550 writers)','realistic feature skew'],
['CIFAR-10 / CIFAR-100','32 x 32 natural images','Dirichlet α = 0.1 to 1.0 is standard','the most common FL vision benchmark'],
['Tiny-ImageNet','200 classes, 64 x 64','Dirichlet','harder, used in FCL too'],
['Shakespeare (LEAF)','next character prediction','by speaking role','language FL'],
['FedScale (Lai et al., ICML 2022)','many real-world federated datasets','natural client splits','system-realistic evaluation']
])}
${ref('Caldas et al., "LEAF: A Benchmark for Federated Settings", 2018; Hsu, Qi & Brown, 2019.')}`,

String.raw`
<h2>Medical datasets for federated learning</h2>
${tbl(['Dataset','Modality / task','Natural clients'],[
['FLamby (Ogier du Terrail et al., NeurIPS 2022 D&B)','7 healthcare datasets with real splits: Fed-Camelyon16 (pathology, 2 hospitals), Fed-LIDC-IDRI (lung CT nodule segmentation), Fed-IXI (brain MRI), Fed-TCGA-BRCA (survival), Fed-KITS2019 (kidney CT), Fed-ISIC2019 (skin lesions, 6 centres), Fed-Heart-Disease (tabular)','yes, by original centre'],
['FeTS 2021/2022 (Pati et al.)','brain tumour MRI segmentation, BraTS cases partitioned by institution','yes'],
['Multi-site prostate MRI (Liu et al., MICCAI 2020)','prostate segmentation, 6 sources (RUNMC, BMC, HCRUDB, UCL, BIDMC, HK)','yes; used in FedDG, HarmoFL, IOP-FL'],
['Retinal fundus multi-site (as in FedDG, CVPR 2021)','optic disc and cup segmentation, 4 sources','yes'],
['Camelyon17 (and WILDS version, Koh et al., ICML 2021)','lymph node histology patches, 5 hospitals','yes'],
['M&Ms (Campello et al., IEEE TMI 2021)','cardiac MRI from multiple vendors and centres','yes, vendor shift'],
['ISIC 2019 / HAM10000','dermoscopy classification','partly (by source)'],
['ChestX-ray14, CheXpert, MIMIC-CXR','chest X-ray, 14 findings','different hospitals can be treated as clients'],
['MedMNIST v2 (Yang et al., Scientific Data 2023)','12 2D and 6 3D small standardized datasets','no; Dirichlet splits; great for fast prototyping']
])}
<p class="ref">Chest X-ray sizes: ChestX-ray14 112,120 images of 30,805 patients (Wang et al., CVPR 2017); CheXpert 224,316 radiographs of 65,240 patients (Irvin et al., AAAI 2019); MIMIC-CXR 377,110 images (Johnson et al., Scientific Data 2019).</p>`,

String.raw`
<h2>Continual learning benchmarks (general and medical)</h2>
<div class="two">
<div>
<h3>General CL</h3>
<ul>
<li><b>Permuted MNIST</b>: each task scrambles pixels with a fixed permutation (domain-incremental).</li>
<li><b>Split MNIST / Split CIFAR-10 / CIFAR-100</b>: classes divided into tasks (for example CIFAR-100 into 10 tasks of 10 classes).</li>
<li><b>Split Tiny-ImageNet, ImageNet-Subset</b>.</li>
<li><b>CORe50</b> (Lomonaco & Maltoni, CoRL 2017): object videos for continual object recognition.</li>
<li><b>ImageNet-R, DomainNet</b>: used by prompt-based CL.</li>
</ul>
<h3>FCL benchmarks in key papers</h3>
<ul>
<li>FedWeIT: Overlapped CIFAR-100 and "NonIID-50" (tasks built from 8 datasets).</li>
<li>GLFC / LGA, TARGET, MFCL: CIFAR-100, Tiny-ImageNet, ImageNet-Subset split into class-incremental tasks across clients.</li>
</ul>
</div>
<div class="card"><h3>Medical continual learning</h3>
<ul>
<li><b>LifeLonger</b> (Derakhshani et al., MICCAI 2022): continual disease classification benchmark on MedMNIST with task-, class- and domain-incremental settings.</li>
<li>Perkonigg et al. (Nature Communications 2021): dynamic memory for continual learning under CT scanner and protocol shifts.</li>
<li>González et al. (2020, "What is Wrong with Continual Learning in Medical Image Segmentation?"): sequential multi-site hippocampus and prostate segmentation.</li>
<li>Baweja et al. (2018): EWC for sequential brain MRI segmentation tasks.</li>
</ul>
<p><b>Build your own medical FCL benchmark:</b> domain-incremental = the 6 prostate sites arriving one after another at different clients; class-incremental = MedMNIST classes added over time; task-incremental = new organs to segment.</p></div>
</div>`,

String.raw`
<h2>Tools: which library does what</h2>
${tbl(['Purpose','Library','Note'],[
['FL research and deployment','Flower (Beutel et al., 2020)','framework-agnostic, easy simulation, large community'],
['Medical FL deployment','NVIDIA FLARE (Roth et al., 2022)','used in hospital federations; HE and DP options; works with MONAI'],
['Medical FL','Fed-BioMed (Inria), OpenFL (Intel; used in FeTS)','built for healthcare'],
['FL research','FedML, FATE, TensorFlow Federated, PySyft','varied focus; PySyft for privacy'],
['Medical FL benchmark','FLamby','datasets, splits, baselines'],
['Personalized FL','PFLlib, pFL-Bench','many PFL algorithms in one codebase'],
['Continual learning','Avalanche (Lomonaco et al., CVPR Workshops 2021), Mammoth, PyCIL (Zhou et al., 2023)','strategies, benchmarks, metrics'],
['Privacy','Opacus (DP-SGD for PyTorch), TenSEAL (HE)','privacy accounting'],
['Medical imaging','MONAI, TorchIO, nnU-Net, medmnist','transforms, 3D networks, data'],
['Vision models','timm, torchvision','pre-trained CNNs and ViTs']
])}
<div class="key"><b>Advice:</b> write FedAvg and EWC from scratch once (section 13) to understand them, then use Flower plus Avalanche-style code for real projects. Reviewers like seeing results reproduced with established libraries.</div>`,

String.raw`
<h2>Code: load MedMNIST and split it across hospitals with Dirichlet</h2>
<py>
#@ Imports :: BloodMNIST: 8 types of blood cells, 28 x 28 colour images.
import numpy as np, torch
from torch.utils.data import Subset, DataLoader
import torchvision.transforms as T
from medmnist import BloodMNIST                       # 8 blood cell types, 28x28 RGB

#@ Retry until every client has data :: Very small α can leave a client nearly empty, so we repeat the split until each client has at least <code>min_size</code> samples.
def dirichlet_split(labels, n_clients, alpha, seed=0, min_size=10):
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    while True:
        idx = [[] for _ in range(n_clients)]
        for c in classes:
            ids = np.where(labels == c)[0]; rng.shuffle(ids)
            #@ Draw class proportions :: For each class, draw how its images are shared among clients.
            p = rng.dirichlet(alpha * np.ones(n_clients))
            #@ Cut and hand out :: Turn the proportions into cut points and give each slice to a client.
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, part in enumerate(np.split(ids, cuts)):
                idx[k] += part.tolist()
        if min(len(i) for i in idx) >= min_size: return idx

#@ Load and split the data :: MedMNIST stores labels as an (N, 1) array; squeeze to (N,). Then split into 4 hospitals and make one loader per hospital.
tf = T.Compose([T.ToTensor(), T.Normalize([.5]*3, [.5]*3)])
train = BloodMNIST(split='train', download=True, transform=tf)
labels = train.labels.squeeze()
parts = dirichlet_split(labels, n_clients=4, alpha=0.5)
loaders = [DataLoader(Subset(train, p), batch_size=32, shuffle=True) for p in parts]
#@ Print the class counts :: Always print and report the class counts per client; it makes your setup reproducible and honest.
for k, p in enumerate(parts):
    print(k, len(p), np.bincount(labels[p], minlength=8))  # class counts per hospital
</py>`,

String.raw`
<h2>Code: an FL-friendly ResNet-18 and a LoRA layer</h2>
<py>
#@ ResNet-18 with GroupNorm :: torchvision lets you pass any normalization layer. GroupNorm(2, c) was used by Hsieh et al. for non-IID FL. (ImageNet BN weights then no longer load directly.)
import torch, torch.nn as nn, torchvision

def resnet18_gn(num_classes, in_ch=3):
    m = torchvision.models.resnet18(weights=None,
            norm_layer=lambda c: nn.GroupNorm(2, c))
    #@ Grey images and a new head :: For grey X-rays, swap the first conv to 1 input channel. Then add a new classifier head for your number of classes.
    if in_ch != 3:
        m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

#@ Freeze the original layer :: LoRA wraps an existing linear layer and freezes its weights.
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters(): p.requires_grad = False
        #@ Two small matrices :: A is r x in and B is out x r, with r = 8 much smaller than the layer. B starts at zero, so at the start the LoRA layer equals the original layer exactly.
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
    #@ LoRA forward :: Output = frozen output + low-rank correction \(xA^\top B^\top\), scaled.
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

#@ Send only what is trained :: Only trainable tensors go to the server: this is where the bandwidth saving comes from.
def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in names}
</py>`
],
quiz: [
["Why is GroupNorm often preferred over BatchNorm in FL?", ["It has more parameters", "It does not depend on batch statistics that differ across clients", "It is faster on GPUs", "It removes the need for labels"], 1, "GroupNorm normalizes within a sample, avoiding clashing BN statistics."],
["ResNet-18 in float32 is about how big per upload?", ["4.7 MB", "47 MB", "470 MB", "4.7 GB"], 1, "11.7 M × 4 bytes ≈ 47 MB."],
["Which dataset suite provides natural medical FL splits like Fed-ISIC2019 and Fed-KITS2019?", ["LEAF", "FLamby", "MedMNIST", "CORe50"], 1, "FLamby (NeurIPS 2022 Datasets and Benchmarks)."],
["FEMNIST is split naturally by:", ["Hospital", "Writer", "Class", "Random"], 1, "Each writer is a client (LEAF)."],
["MedMNIST v2 is best described as:", ["A natural multi-hospital FL benchmark", "A collection of small standardized 2D and 3D medical datasets for fast prototyping", "A CL library", "A DP tool"], 1, "12 2D and 6 3D datasets (Yang et al., 2023)."],
["Which library is NVIDIA's FL framework?", ["Flower", "FLARE", "Avalanche", "Opacus"], 1, "NVIDIA FLARE (Federated Learning Application Runtime Environment)."],
["Avalanche is a library for:", ["Differential privacy", "Continual learning", "Homomorphic encryption", "Segmentation"], 1, "ContinualAI's Avalanche."],
["Which finding about pre-training in FL is supported by Nguyen et al. and Chen et al. (ICLR 2023)?", ["Pre-training hurts FL", "Pre-trained initialization greatly reduces the gap caused by non-IID data", "Only random init works", "Pre-training removes the need for aggregation"], 1, "Both papers report large benefits from pre-training."],
["Which domain-shift FL benchmark has 6 prostate MRI sources?", ["M&Ms", "Multi-site prostate MRI from Liu et al., MICCAI 2020", "ISIC", "BraTS"], 1, "Used in FedDG, HarmoFL and IOP-FL."],
["LoRA trains:", ["All weights", "Two small low-rank matrices A and B added to frozen weights", "Only BN", "Only the input layer"], 1, "W + BA with W frozen."],
["Why is B initialized to zero in LoRA?", ["To save memory", "So the model starts exactly equal to the pre-trained model", "To speed up GPU", "Required by PyTorch"], 1, "BA = 0 at start."],
["For whole-slide pathology in FL, a common efficient design is:", ["Train a 3D U-Net end to end", "Frozen feature extractor plus a federated attention-MIL head", "Federate raw gigapixel images", "Use MNIST"], 1, "Only a small head is trained and shared."],
["Opacus provides:", ["FL orchestration", "DP-SGD and privacy accounting for PyTorch", "Segmentation models", "Datasets"], 1, "Meta's Opacus library."],
["LifeLonger (MICCAI 2022) is:", ["An FL framework", "A continual disease classification benchmark on MedMNIST", "A DP method", "A ViT"], 1, "Task-, class- and domain-incremental medical CL benchmark."],
["Why may separately averaging LoRA's A and B be problematic?", ["They are integers", "avg(B)·avg(A) ≠ avg(B·A), so the aggregated update is not the average of client updates", "They are frozen", "They are too large"], 1, "The product of averages differs from the average of products."],
["Qu et al. (CVPR 2022) argue that for heterogeneous FL:", ["Architecture choice matters; transformers are more robust", "Only optimizers matter", "CNNs are always better", "BN is essential"], 0, "They showed architecture can mitigate heterogeneity."],
["You need a fast first FCL experiment on a laptop. A good choice is:", ["3D Swin-UNETR on full BraTS", "Small CNN or ResNet-18-GN on MedMNIST with Dirichlet splits", "ViT-H on MIMIC-CXR", "Federated GANs on WSIs"], 1, "Small images and models iterate fast."],
["Which statement about Dirichlet split code is good practice?", ["Hide per-client counts", "Print and report per-client class counts and the seed", "Use a different α per run silently", "Never retry empty clients"], 1, "Transparency makes experiments reproducible."],
["What does FFA-LoRA change compared with plain LoRA in federated settings?", ["Trains A only", "Freezes A (trains B) to keep aggregation consistent, especially under DP", "Removes the base model", "Uses BN"], 1, "Sun et al., ICLR 2024."],
["Natural splits (real hospitals) are preferred in medical papers because:", ["They are smaller", "They reflect real feature and label shifts that synthetic splits may miss", "They need no labels", "They are always IID"], 1, "Reviewers value realistic heterogeneity."]
],
cards: [
["FL-friendly backbone", "Small trainable part, GN/LN or local BN, pre-trained, heterogeneity-robust, fits client GPUs."],
["Default first backbone", "ResNet-18 with GroupNorm; then a frozen ViT-S/16 with prompts or LoRA."],
["Upload size", "trainable params × 4 bytes."],
["LoRA", "W frozen; learn B (zeros) and A (small random): W + (α/r)BA."],
["FLamby", "Real multi-centre medical FL datasets with fixed splits and baselines."],
["Medical natural-split sets", "FLamby, FeTS, prostate MRI 6 sites, fundus 4 sites, Camelyon17, M&Ms."],
["MedMNIST v2", "Small standardized 2D/3D medical datasets; use Dirichlet splits."],
["CL benchmarks", "Permuted/Split MNIST, Split CIFAR-100, Tiny-ImageNet, CORe50, ImageNet-R, DomainNet."],
["Medical CL works", "LifeLonger, Perkonigg 2021, González 2020, Baweja 2018."],
["Tool map", "Flower/FLARE (FL), Avalanche/PyCIL (CL), PFLlib (PFL), Opacus/TenSEAL (privacy), MONAI (medical)."]
]
});
