COURSE.push({
id: 'research', title: 'Research skills and roadmap', sub: 'Read papers, design experiments, find your gap',
slides: [
String.raw`
<p class="sec-tag">Section 14</p>
<h2>How to read a research paper (three passes)</h2>
<p class="lead">Keshav (ACM SIGCOMM Computer Communication Review, 2007, "How to Read a Paper") suggests three passes. Do not read papers front to back on the first try.</p>
${flow([['Pass 1: 10 minutes','title, abstract, intro, headings, figures, conclusion. Answer: what problem, which category, is it relevant?'],['Pass 2: 1 hour','read the method and the main figures and tables carefully; skip proofs; note unknown terms and references'],['Pass 3: several hours','re-derive equations, check assumptions, imagine reimplementing it; read the code','f']])}
<div class="two">
<div class="card"><h3>Questions to answer for every FL/CL paper</h3>
<ol><li>Which setting exactly? (Use the checklists: FL axes in section 5, CL scenario in section 9.)</li><li>What is shared, stored, and assumed (task ID? public data? pre-training?)</li><li>What is the new idea in one sentence?</li><li>Which baselines, and were they tuned fairly?</li><li>Which datasets and splits? Natural or synthetic?</li><li>What do ablations show actually matters?</li><li>What are the costs: memory, communication, compute, privacy?</li><li>What do they not test? That is your gap.</li></ol></div>
<div class="card"><h3>Keep a reading log</h3>
${tbl(['Field','Example'],[['Paper','GLFC, CVPR 2022'],['Setting','federated class-incremental, new clients can join'],['Idea','gradient compensation + relation KD + proxy server'],['Stores','exemplars locally'],['Datasets','CIFAR-100, ImageNet-Subset, Tiny-ImageNet'],['Weakness','no medical data; exemplar storage'],['My idea','test on multi-site medical data without exemplars']])}
<p>One row per paper in a spreadsheet becomes your related-work section later.</p></div>
</div>`,

String.raw`
<h2>Decoding an equation: a worked example</h2>
<p class="lead">Take FedProx's local objective and read it like a sentence.</p>
\[ \min_{w}\; h_k(w; w^t) = F_k(w) + \frac{\mu}{2}\,\|w - w^t\|^2 \]
${tbl(['Piece','Read as','Meaning'],[
['\\(\\min_w\\)','find the weights w that make the following smallest','this is the client\'s training goal'],
['\\(h_k(w; w^t)\\)','the objective of client k, which depends on w and also on the fixed w^t','semicolon separates the variable from a fixed input'],
['\\(F_k(w)\\)','average loss on client k\'s data','usual training loss'],
['\\(\\frac{\\mu}{2}\\)','a strength knob; the 1/2 only makes the derivative neat','hyperparameter'],
['\\(\\|w - w^t\\|^2\\)','squared distance between current weights and the global weights from round t','penalty for drifting']
])}
<div class="two">
<div class="card"><h3>Tricks</h3><ul><li>Take the gradient in your head: here \(\nabla F_k(w) + \mu (w - w^t)\): "normal gradient plus a pull back to \(w^t\)".</li><li>Check edge cases: \(\mu = 0\)? \(\mu \to \infty\)?</li><li>Find each symbol's definition; papers define it once, often far away.</li><li>Map the equation to one line of code.</li></ul></div>
<div class="card"><h3>Common shapes to recognise</h3><ul><li><b>Loss + distance penalty</b>: FedProx, Ditto, EWC, L2.</li><li><b>Loss + KL to a teacher</b>: LwF, KD, FedNTD.</li><li><b>Weighted sum over clients</b>: FedAvg.</li><li><b>Projection</b>: A-GEM, FOT.</li><li><b>Expectation over data</b>: \(\mathbb{E}_{x\sim\mathcal{D}}\) is just an average over samples.</li></ul></div>
</div>`,

String.raw`
<h2>Finding a research gap you can actually close</h2>
<div class="two">
<div>
<p><b>The grid method:</b> rows = technical challenges, columns = medical constraints. Each empty cell is a possible paper.</p>
${tbl(['','3D volumes','no data storage','label mismatch','few sites, small data','foundation models'],[
['local forgetting','?','TARGET-like on CT?','?','?','prompts on MedSAM?'],
['spatial forgetting','?','?','partial labels + FCL','?','?'],
['personalization','?','?','?','FedWeIT for 5 hospitals?','?'],
['privacy over time','?','DP + generators','?','?','?']
])}
</div>
<div class="card"><h3>Ways good gaps appear</h3>
<ul>
<li>A strong method was only tested on CIFAR: test it on real multi-site medical data and fix what breaks.</li>
<li>Two fields solved halves of a problem: combine them (e.g. FedBN + LwF for scanner changes).</li>
<li>A method makes an unrealistic assumption (task ID, public data, synchronous tasks): remove it.</li>
<li>Nobody measured something important: fairness across sites over time, calibration after updates, communication.</li>
<li>Your own observation in experiments ("replay fails for the smallest hospital") becomes the question.</li>
</ul>
<p>Pressure-test it: Is it new? Is it feasible with your data and GPUs in 6 months? Would a clinician or reviewer care?</p></div>
</div>`,

String.raw`
<h2>Designing experiments reviewers trust</h2>
<div class="two">
<div>
<ol class="steps">
<li><b>Research question</b> in one sentence and a hypothesis that could fail.</li>
<li><b>Datasets</b>: at least one natural multi-site medical dataset and one standard benchmark for comparison.</li>
<li><b>Baselines</b>: lower and upper bounds, naive combinations, 2 to 4 recent strong methods with official code.</li>
<li><b>Same budget for all</b>: backbone, pre-training, rounds, memory, tuning effort.</li>
<li><b>Metrics</b>: ACC, forgetting/BWT, per-site results, communication, memory, compute; Dice/HD95 for segmentation.</li>
<li><b>Repeats</b>: 3 to 5 seeds, also different task orders; mean ± std; a significance test when differences are small.</li>
<li><b>Ablations</b>: remove each component of your method; vary key hyperparameters.</li>
<li><b>Failure analysis</b>: where does your method not help, and why?</li>
</ol>
</div>
<div class="card"><h3>Pitfalls that sink papers</h3>
<ul>
<li>Patient-level leakage between train and test.</li>
<li>Tuning hyperparameters on the test set.</li>
<li>Giving your method the task ID or bigger memory but not the baselines.</li>
<li>Comparing with numbers copied from papers that used other splits.</li>
<li>Only one seed.</li>
<li>Reporting only average accuracy when the clinical risk is the worst site.</li>
<li>Ignoring the cost of extra models or generators.</li>
</ul>
<p>Use the NeurIPS paper checklist and, for medical work, reporting guidelines such as CLAIM (Mongan et al., Radiology: AI 2020).</p></div>
</div>`,

String.raw`
<h2>Writing and publishing</h2>
<div class="two">
<div>
<h3>A standard paper structure</h3>
<ol>
<li><b>Introduction</b>: clinical motivation, the gap, your idea in one paragraph, contributions as bullet points.</li>
<li><b>Related work</b>: FL, CL, FCL, medical works; say how you differ.</li>
<li><b>Problem setting</b>: formal definition with symbols (copy the precision of FedWeIT's or GLFC's setup).</li>
<li><b>Method</b>: one overview figure, then each part with its equation.</li>
<li><b>Experiments</b>: setup, main table, ablations, analysis, costs.</li>
<li><b>Limitations</b> and conclusion.</li>
</ol>
</div>
<div class="card"><h3>Where to publish</h3>
<p><b>Medical imaging</b>: MICCAI, IPMI, MIDL, ISBI; journals Medical Image Analysis, IEEE Transactions on Medical Imaging, npj Digital Medicine, Nature Machine Intelligence.</p>
<p><b>Machine learning / vision</b>: NeurIPS, ICML, ICLR, CVPR, ICCV, ECCV, AAAI, IJCAI.</p>
<p><b>Specialised</b>: CoLLAs (Conference on Lifelong Learning Agents), federated learning workshops at major conferences, MICCAI workshops such as DeCaF (distributed and collaborative learning) and continual learning workshops.</p>
<p>Release code and splits. It increases citations and trust.</p></div>
</div>`,

String.raw`
<h2>A 16-week roadmap from here to your first result</h2>
${tbl(['Weeks','Learn','Build','Read'],[
['1-2','Python, PyTorch, training loop, metrics','section 1 classifier on PneumoniaMNIST','Goodfellow ch. 6-8 or d2l.ai'],
['3-4','CNNs, ResNet, U-Net, ViT','ResNet-18 classifier; 2D U-Net on a small segmentation set','He 2016, Ronneberger 2015, Dosovitskiy 2021'],
['5-6','FedAvg, non-IID, FedProx, SCAFFOLD','FedAvg from scratch; Dirichlet splits; FedProx','McMahan 2017, Li 2020, Karimireddy 2020, Kairouz 2021'],
['7','Personalized FL','FedBN / FedPer on a multi-site dataset','Tan 2022 survey, FedBN, Ditto, FedRep'],
['8','Security and privacy','gradient leakage demo; DP-FedAvg with Opacus or by hand','Zhu 2019, Bonawitz 2017, McMahan 2018'],
['9-10','Continual learning','EWC, LwF, ER, DER++ on Split MedMNIST','Kirkpatrick 2017, Li & Hoiem 2017, Buzzega 2020, van de Ven 2022'],
['11-12','FCL methods','section 13 lab; run one FCL paper\'s official code','FedWeIT, GLFC, TARGET, FOT, the FCL surveys'],
['13-14','Reproduce on medical data','one FCL method on prostate MRI or FLamby splits','the medical FL papers in section 8'],
['15-16','Your idea','one targeted change + ablation + write-up','the papers closest to your idea']
])}`,

String.raw`
<h2>Essential reading list, in order</h2>
<div class="three">
<div class="card"><h3>Foundations</h3><ol><li>He et al., ResNet, CVPR 2016</li><li>Ronneberger et al., U-Net, MICCAI 2015</li><li>Isensee et al., nnU-Net, Nature Methods 2021</li><li>Dosovitskiy et al., ViT, ICLR 2021</li><li>Hinton et al., Distilling knowledge, 2015</li></ol></div>
<div class="card"><h3>Federated learning</h3><ol><li>McMahan et al., FedAvg, AISTATS 2017</li><li>Kairouz et al., Advances and Open Problems, 2021</li><li>Li et al., FedProx, MLSys 2020</li><li>Karimireddy et al., SCAFFOLD, ICML 2020</li><li>Li et al., FedBN, ICLR 2021</li><li>Rieke et al., npj Digital Medicine 2020</li><li>Pati et al., FeTS, Nature Communications 2022</li></ol></div>
<div class="card"><h3>Personalization and security</h3><ol><li>Tan et al., Towards PFL, TNNLS 2022</li><li>Collins et al., FedRep, ICML 2021</li><li>Li et al., Ditto, ICML 2021</li><li>Zhu et al., DLG, NeurIPS 2019</li><li>Bonawitz et al., Secure aggregation, CCS 2017</li><li>McMahan et al., DP language models (DP-FedAvg), ICLR 2018</li></ol></div>
<div class="card"><h3>Continual learning</h3><ol><li>Kirkpatrick et al., EWC, PNAS 2017</li><li>Li & Hoiem, LwF, TPAMI 2017</li><li>Rebuffi et al., iCaRL, CVPR 2017</li><li>Buzzega et al., DER, NeurIPS 2020</li><li>van de Ven et al., Three types, Nature MI 2022</li><li>Wang et al., L2P, CVPR 2022</li><li>Wang et al., CL survey, TPAMI 2024</li></ol></div>
<div class="card"><h3>Federated continual learning</h3><ol><li>Yoon et al., FedWeIT, ICML 2021</li><li>Dong et al., GLFC, CVPR 2022</li><li>Ma et al., CFeD, IJCAI 2022</li><li>Qi et al., FedCIL, ICLR 2023</li><li>Zhang et al., TARGET, ICCV 2023</li><li>Babakniya et al., MFCL, NeurIPS 2023</li><li>Bakman et al., FOT, ICLR 2024</li><li>Wuerkaixi et al., AF-FCL, ICLR 2024</li><li>Yang et al., FCL survey, TKDE 2024</li></ol></div>
<div class="card"><h3>Medical continual learning</h3><ol><li>Lee & Lee, Lancet Digital Health 2020</li><li>Perkonigg et al., Nature Communications 2021</li><li>González et al., 2020 (segmentation)</li><li>Derakhshani et al., LifeLonger, MICCAI 2022</li><li>Kumari et al., review of CL in medical image analysis, 2023</li></ol></div>
</div>`,

String.raw`
<h2>Starter project ideas (pick one, make it yours)</h2>
${tbl(['Idea','Question','Data','Difficulty'],[
['Scanner-shift FCL','Does local normalization (FedBN) + LwF beat replay when sites change scanners over time?','prostate MRI 6 sites or Camelyon17 hospitals arriving in sequence','moderate'],
['Exemplar-free medical FCIL','Do data-free generator methods (TARGET/MFCL) still work on medical images? What breaks?','MedMNIST, ISIC','moderate-hard'],
['Prompt-based FCL on medical ViTs','Do L2P/CODA-style prompts help when the backbone is a medical foundation model?','chest X-ray, fundus','moderate'],
['Small-hospital fairness over time','Which FCL methods forget most at the smallest site? Can a fairness-aware weighting fix it?','FLamby splits','moderate'],
['Privacy of replay buffers','How much do DP and buffer size trade off in federated replay?','MedMNIST','moderate'],
['Partial-label continual segmentation','Hospitals label different organs at different times; how to avoid background shift?','abdominal CT organ datasets','hard']
])}
<div class="key"><b>Last advice:</b> one clean, honest, well-evaluated idea beats three half-tested ones. Start with the lab code, reproduce one paper, and let a surprise in your own results point you to your contribution.</div>`
],
quiz: [
["In Keshav's first pass you should:", ["Re-derive all proofs", "Read title, abstract, intro, headings, figures and conclusion", "Reimplement the code", "Read references"], 1, "The first pass is a quick overview."],
["Which is a sign of an unfair comparison?", ["Same budgets for all methods", "Your method gets a larger memory buffer than baselines", "Several seeds", "Official code for baselines"], 1, "Budgets must match."],
["An ablation study:", ["Removes components of your method to see what matters", "Adds more data", "Changes datasets", "Uses DP"], 0, "It isolates each component's effect."],
["Why are natural multi-site medical datasets valuable?", ["They are smaller", "They contain real distribution shifts between hospitals", "They are always IID", "They need no labels"], 1, "Realistic heterogeneity convinces reviewers."],
["Tuning hyperparameters on the test set:", ["Is standard", "Inflates results and is a serious flaw", "Is required by MICCAI", "Saves time safely"], 1, "Use a validation set."],
["Which venue focuses on lifelong learning?", ["CoLLAs", "ISBI", "SIGGRAPH", "ACL"], 0, "Conference on Lifelong Learning Agents."],
["What should a reading log capture?", ["Only the title", "Setting, idea, what is stored/shared, datasets, weaknesses, your idea", "Author photos", "Page count"], 1, "It becomes your related work and gap list."],
["In h_k(w; w^t), the semicolon indicates:", ["Division", "w^t is a fixed input, not optimized", "Multiplication", "Summation"], 1, "Variables before; fixed parameters after."],
["The gradient of (μ/2)||w − w^t||² is:", ["μ(w − w^t)", "μ", "w^t", "(μ/2)w"], 0, "Derivative of a squared norm."],
["CLAIM is:", ["A FL algorithm", "A checklist for AI in medical imaging reporting", "A dataset", "A CL metric"], 1, "Mongan et al., Radiology: AI 2020."],
["A good research question is:", ["Vague", "One sentence with a falsifiable hypothesis", "A list of methods", "Only a dataset name"], 1, "Testable and focused."],
["Which pitfall is specific to medical data?", ["Learning rate", "Patient-level leakage between splits", "Using GPUs", "Seeds"], 1, "Patients with many images cause leakage."],
["Why report the worst site, not only the average?", ["It is smaller", "Clinical risk and fairness depend on the worst-served hospital", "It is required by FedAvg", "It hides problems"], 1, "Averages hide poorly served sites."],
["Copying baseline numbers from other papers is risky because:", ["They are copyrighted", "Splits, preprocessing and budgets may differ", "They are always too high", "It is illegal"], 1, "Re-run baselines under your exact setup."],
["The grid method for finding gaps crosses:", ["Authors and years", "Technical challenges and medical constraints", "GPUs and datasets", "Methods and fonts"], 1, "Empty cells are candidate questions."],
["A method was evaluated only on CIFAR-100. A strong next step for a medical researcher is:", ["Ignore it", "Test on real multi-site medical data, analyse failures, and fix them", "Copy its numbers", "Change its name"], 1, "Transfer and stress-test in the target domain."],
["Why use several task orders in CL experiments?", ["Speed", "Results can depend on which tasks come first", "Reviewers dislike one order", "It changes the backbone"], 1, "Order affects forgetting and transfer."],
["Which statement about significance is right?", ["One seed is enough", "Small differences need repeated runs and ideally a statistical test", "Std is not needed", "Higher mean always wins"], 1, "Variance can exceed the difference."],
["Which FCL paper property should you check before comparing with it?", ["Font", "Scenario, number of clients/tasks, memory budget, pre-training, task-ID use", "Number of authors", "Year only"], 1, "These decide comparability."],
["Best first move for a new FCL researcher according to this course?", ["Invent a complex method immediately", "Reproduce one paper with the lab code, then improve based on your own observations", "Only read surveys", "Collect new data first"], 1, "Reproduce, observe, then contribute."]
],
cards: [
["Three-pass reading", "Overview (10 min), content (1 h), deep re-derivation (hours)."],
["8 paper questions", "Setting, shared/stored, idea, baselines, data, ablations, costs, what is missing."],
["Equation reading", "Name each symbol, take the gradient, test edge cases, map to code."],
["Gap grid", "Rows: technical challenges. Columns: medical constraints. Empty cells = ideas."],
["Experiment musts", "Bounds, strong baselines, equal budgets, seeds, ablations, per-site, costs."],
["Pitfalls", "Leakage, test tuning, unequal budgets, copied numbers, single seed."],
["Medical venues", "MICCAI, IPMI, MIDL, ISBI, MedIA, IEEE TMI."],
["ML venues", "NeurIPS, ICML, ICLR, CVPR, ICCV, ECCV, AAAI, CoLLAs."],
["Roadmap", "DL → CNN/ResNet/U-Net/ViT → FL → PFL → security → CL → FCL → reproduce → your idea."]
]
});
