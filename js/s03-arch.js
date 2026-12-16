COURSE.push({
id: 'arch', title: 'ResNet, U-Net, ViT and friends', sub: 'The architectures every paper builds on',
slides: [
String.raw`
<p class="sec-tag">Section 3</p>
<h2>A short history of the networks you will meet</h2>
${flow([['LeNet 1998','first practical CNN, digits'],['AlexNet 2012','GPU, ReLU, dropout; won ImageNet'],['VGG 2014','deep stacks of 3x3'],['U-Net 2015','segmentation with skips'],['ResNet 2016','skip connections, 152 layers'],['DenseNet 2017','connect every layer']])}
${flow([['EfficientNet 2019','balanced scaling'],['ViT 2021','images as word-like patches'],['Swin 2021','windowed attention'],['nnU-Net 2021','self-configuring segmentation'],['ConvNeXt 2022','modernised CNN'],['SAM 2023, MedSAM 2024','promptable segmentation foundation models','f']])}
<p>For federated continual learning in medical imaging, the most used are: <b>ResNet-18/50</b> for classification, <b>U-Net and nnU-Net</b> for segmentation, and <b>pre-trained ViTs</b> for the newer prompt-based continual learning methods.</p>
${ref('Krizhevsky et al., NeurIPS 2012; Simonyan & Zisserman, ICLR 2015; Ronneberger et al., MICCAI 2015; He et al., CVPR 2016; Huang et al., CVPR 2017; Tan & Le, ICML 2019; Dosovitskiy et al., ICLR 2021; Liu et al., ICCV 2021; Isensee et al., Nature Methods 2021; Liu et al., CVPR 2022; Kirillov et al., ICCV 2023; Ma et al., Nature Communications 2024.')}`,

String.raw`
<h2>ResNet: the problem it solved</h2>
<div class="two">
<div>
<p>Before 2015, people expected deeper networks to be better. He et al. found the opposite: on CIFAR-10, a 56-layer plain network had <b>higher training error</b> than a 20-layer one.</p>
<p>That is not overfitting (training error is worse, not just test error). It is an <b>optimization problem</b>, called the degradation problem. Gradients shrink as they pass back through many layers (vanishing gradients), so early layers barely learn.</p>
<h3>The fix: learn the change, not the whole thing</h3>
<p>Instead of asking a block to learn the mapping \(H(x)\), let it learn the <i>residual</i> \(F(x) = H(x) - x\) and add the input back:</p>
\[ y = F(x) + x \]
<p>If the best thing is "do nothing", the block just pushes \(F\) towards 0, which is easy. The <b>shortcut</b> (skip connection) also gives gradients a direct highway back to early layers.</p>
</div>
<svg class="fig" viewBox="0 0 300 360" role="img" aria-label="Residual block: input goes through two conv layers and is added back to itself">
<rect x="90" y="20" width="120" height="36" rx="8" class="bxf"/><text x="150" y="43" text-anchor="middle" class="tf">x</text>
<rect x="70" y="90" width="160" height="40" rx="8" class="bx"/><text x="150" y="115" text-anchor="middle" class="tx">3x3 conv, BN, ReLU</text>
<rect x="70" y="160" width="160" height="40" rx="8" class="bx"/><text x="150" y="185" text-anchor="middle" class="tx">3x3 conv, BN</text>
<circle cx="150" cy="250" r="18" class="bxa"/><text x="150" y="256" text-anchor="middle" class="tx" style="font-size:20px">+</text>
<rect x="90" y="300" width="120" height="36" rx="8" class="bxf"/><text x="150" y="323" text-anchor="middle" class="tf">ReLU → y</text>
<path d="M150 56 L150 88" class="ln" marker-end="url(#ah)"/><path d="M150 130 L150 158" class="ln" marker-end="url(#ah)"/><path d="M150 200 L150 230" class="ln" marker-end="url(#ah)"/><path d="M150 268 L150 298" class="ln" marker-end="url(#ah)"/>
<path d="M210 38 C 285 38, 285 250, 170 250" class="la" marker-end="url(#aha)"/>
<text x="255" y="150" class="tm" text-anchor="middle">shortcut</text><text x="255" y="166" class="tm" text-anchor="middle">(identity)</text>
<text x="40" y="150" class="tm" text-anchor="middle">F(x)</text>
</svg>
</div>
${ref('He, Zhang, Ren & Sun, "Deep Residual Learning for Image Recognition", CVPR 2016.')}`,

String.raw`
<h2>Simulation: why shortcuts keep gradients alive</h2>
<p class="lead">A toy model. In a plain network the gradient reaching layer \(l\) is a product of one factor per later layer. If each factor is below 1, the product shrinks exponentially. A residual block's derivative is \(1 + F'(x)\): the "1" comes from the shortcut, so the product stays near 1.</p>
${sim('resnet')}
<p>Veit, Wilber and Belongie (NeurIPS 2016) showed a ResNet behaves like an ensemble of many shorter paths, and most gradient flows through the short ones. That is the deeper reason it trains.</p>`,

String.raw`
<h2>ResNet blocks and family</h2>
<div class="two">
<div>
<h3>Basic block (ResNet-18, 34)</h3><p>Two 3x3 convs plus shortcut.</p>
<h3>Bottleneck block (ResNet-50, 101, 152)</h3><p>1x1 conv shrinks channels (for example 256 to 64), 3x3 conv works on the thin tensor, 1x1 conv expands back to 256. Much cheaper for deep networks.</p>
<h3>When shapes change</h3><p>If the block halves the size or changes channel count, the shortcut uses a 1x1 conv with stride 2 (a "projection") so \(F(x)\) and \(x\) can be added.</p>
</div>
<div>${tbl(['Model','Block','Parameters'],[['ResNet-18','basic','11.7 M'],['ResNet-34','basic','21.8 M'],['ResNet-50','bottleneck','25.6 M'],['ResNet-101','bottleneck','44.5 M'],['ResNet-152','bottleneck','60.2 M']])}
<p class="ref">torchvision model card numbers (ImageNet, 1000 classes).</p></div>
</div>
<div class="key"><b>FL and FCL papers love ResNet-18:</b> small enough to send every round, deep enough to be realistic. GLFC, TARGET and many federated class-incremental papers use ResNet-18. Watch out for its BatchNorm in non-IID settings (section 8).</div>`,

String.raw`
<h2>Code: a residual block, then its pieces explained</h2>
<p class="lead">Architecture: main path = conv, norm, ReLU, conv, norm. Shortcut = identity, or 1x1 conv if the shape changes. Add, then ReLU.</p>
<py>
#@ The two conv layers :: Two 3x3 convs, each followed by BatchNorm. The first conv may use stride 2 to halve the image size when we move to a deeper stage.
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(c_out)
        #@ The shortcut :: By default the shortcut does nothing (identity). If size or channels change, a 1x1 conv with the same stride makes the shapes match.
        self.short = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                nn.BatchNorm2d(c_out))

    #@ The main path :: \(F(x)\): conv, norm, ReLU, conv, norm.
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        #@ Add the shortcut :: The heart of ResNet: <code>out + self.short(x)</code>, then ReLU. One plus sign changed deep learning.
        return F.relu(out + self.short(x))
</py>
<p>Using a ready-made one: <code>torchvision.models.resnet18(weights="IMAGENET1K_V1")</code>. To swap BatchNorm for GroupNorm: <code>resnet18(norm_layer=lambda c: nn.GroupNorm(2, c))</code> (but then ImageNet BatchNorm weights no longer fit exactly).</p>`,

String.raw`
<h2>U-Net: the workhorse of medical segmentation</h2>
<div class="two">
<div>
<p><b>Segmentation</b> means a label for every pixel: tumour or not, liver or kidney. We need both <i>what</i> (context, needs a big receptive field) and <i>where exactly</i> (fine detail).</p>
<ul>
<li><b>Encoder</b> (left side, contracting): conv blocks + pooling. Size goes down, channels go up. Learns <i>what</i>.</li>
<li><b>Decoder</b> (right side, expanding): up-convolutions. Size goes back up. Rebuilds <i>where</i>.</li>
<li><b>Skip connections</b>: copy encoder feature maps across and <b>concatenate</b> them with decoder maps. They bring back fine edges lost by pooling.</li>
</ul>
<p>Original paper: input 572 x 572, output 388 x 388 (unpadded convs), trained on only 30 electron microscopy images with heavy elastic-deformation augmentation. It won the ISBI 2015 cell tracking challenge.</p>
</div>
<div class="card"><h3>Skip in ResNet vs skip in U-Net</h3>
<p><b>ResNet:</b> short skip, <i>adds</i> \(x\) to the output of 2-3 layers. Purpose: easier optimization.</p>
<p><b>U-Net:</b> long skip, <i>concatenates</i> encoder maps to decoder maps at the same resolution. Purpose: recover spatial detail.</p>
<p>Different goals, both called "skip connection". Papers often mix them: ResUNet uses residual blocks inside a U-Net.</p></div>
</div>
${ref('Ronneberger, Fischer & Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015.')}`,

String.raw`
<h2>Simulation: follow the tensor shapes through a U-Net</h2>
<p class="lead">Pick an input size and padding mode. Click any block to see what it does. "Valid" reproduces the original paper's 572 to 388.</p>
${sim('unet')}`,

String.raw`
<h2>Code: a compact U-Net (padded, modern style)</h2>
<py>
#@ One level = two convs :: Each level has two 3x3 convs. Padding 1 keeps the size, so the output matches the input (unlike the 2015 paper).
import torch, torch.nn as nn

def double_conv(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.InstanceNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.InstanceNorm2d(c_out), nn.ReLU(inplace=True))

#@ Build the encoder :: Channels double at every level going down (32, 64, 128, 256, 512). Max pooling halves the image size between levels.
class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=2, base=32):
        super().__init__()
        ch = [base, base*2, base*4, base*8, base*16]           # 32,64,128,256,512
        self.downs = nn.ModuleList()
        c = in_ch
        for c_out in ch:
            self.downs.append(double_conv(c, c_out)); c = c_out
        self.pool = nn.MaxPool2d(2)
        #@ Build the decoder :: The decoder walks back up. <code>ConvTranspose2d</code> with stride 2 doubles the size and halves the channels.
        self.ups, self.dec = nn.ModuleList(), nn.ModuleList()
        for c_skip in reversed(ch[:-1]):                       # 256,128,64,32
            self.ups.append(nn.ConvTranspose2d(c, c_skip, 2, stride=2))
            self.dec.append(double_conv(c_skip * 2, c_skip)); c = c_skip
        #@ Output layer :: A 1x1 conv turns the final feature maps into one score map per class.
        self.out = nn.Conv2d(c, n_classes, 1)

    #@ Encoder pass :: Save each level's output before pooling. These saved maps are the skip connections.
    def forward(self, x):
        skips = []
        for i, down in enumerate(self.downs):                  # encoder
            x = down(x)
            if i < len(self.downs) - 1:
                skips.append(x); x = self.pool(x)
        #@ Decoder pass with skips :: Upsample, then <code>torch.cat</code> joins the decoder features with the saved encoder features of the same size. That doubles the channels, which <code>double_conv(c_skip*2, c_skip)</code> expects.
        for up, dec in zip(self.ups, self.dec):                # decoder
            x = up(x)
            x = torch.cat([x, skips.pop()], dim=1)             # skip
            x = dec(x)
        return self.out(x)                                     # (B, n_classes, H, W)

#@ Check the shape :: A 128 x 128 input gives a 128 x 128 output with one channel per class, so every pixel gets a prediction.
print(UNet()(torch.zeros(1, 1, 128, 128)).shape)               # torch.Size([1, 2, 128, 128])
</py>`,

String.raw`
<h2>The U-Net family you will see in papers</h2>
${tbl(['Model','Main idea','When used'],[
['3D U-Net (Çiçek et al., MICCAI 2016)','same design with 3D convs','CT, MRI volumes'],
['V-Net (Milletari et al., 3DV 2016)','3D, residual stages, Dice loss','prostate MRI'],
['Attention U-Net (Oktay et al., MIDL 2018)','attention gates filter skip features','small organs like pancreas'],
['UNet++ (Zhou et al., DLMIA 2018)','nested dense skip pathways','better feature fusion'],
['nnU-Net (Isensee et al., Nature Methods 2021)','auto-configures preprocessing, patch size, depth, training','very strong default baseline; won many challenges'],
['TransUNet (Chen et al., 2021)','CNN encoder + transformer bottleneck','multi-organ CT'],
['UNETR (Hatamizadeh et al., WACV 2022)','ViT encoder, CNN decoder','3D segmentation'],
['Swin-UNETR (Hatamizadeh et al., BrainLes 2022)','Swin transformer encoder','BraTS brain tumours'],
['MedSAM (Ma et al., Nature Communications 2024)','SAM fine-tuned on about 1.57 million medical image-mask pairs','promptable segmentation with a box']
])}
<div class="key"><b>Research tip:</b> reviewers expect nnU-Net as a baseline for any segmentation claim. For FL segmentation, many works use a plain 2D U-Net on prostate MRI or fundus images so experiments stay affordable.</div>`,

String.raw`
<h2>DenseNet, EfficientNet and MobileNet: other CNNs worth knowing</h2>
<div class="three">
<div class="card"><h3>DenseNet</h3><p>Each layer receives the feature maps of <b>all</b> earlier layers in the block (concatenated). Strong feature reuse, few parameters. DenseNet-121 is the backbone of CheXNet (Rajpurkar et al., 2017) and many chest X-ray works.</p><p class="ref">Huang et al., CVPR 2017.</p></div>
<div class="card"><h3>EfficientNet</h3><p>Scales depth, width and input resolution together with one "compound" factor instead of only making the network deeper. B0 has about 5.3 M parameters.</p><p class="ref">Tan & Le, ICML 2019.</p></div>
<div class="card"><h3>MobileNet</h3><p><b>Depthwise separable convolution</b>: one 3x3 filter per channel, then a 1x1 conv to mix channels. Cost falls by roughly \(1/C_{out} + 1/K^2\), about 8 to 9 times fewer operations for 3x3. Good for weak client devices.</p><p class="ref">Howard et al., 2017; Sandler et al., CVPR 2018.</p></div>
</div>
<p><b>ConvNeXt</b> (Liu et al., CVPR 2022) took a ResNet and step by step adopted transformer design choices (large 7x7 depthwise kernels, LayerNorm, GELU, fewer activations), matching Swin transformers. It shows that design details, not only attention, drive accuracy.</p>`,

String.raw`
<h2>Vision Transformer (ViT): an image is worth 16 x 16 words</h2>
<div class="two">
<div>
<ol class="steps">
<li><b>Patchify</b>: cut a 224 x 224 image into 16 x 16 patches: \(14 \times 14 = 196\) patches.</li>
<li><b>Embed</b>: flatten each patch (16·16·3 = 768 numbers) and multiply by a learned matrix to get a token vector of size D (768 in ViT-Base).</li>
<li><b>Add position embeddings</b> so the model knows where each patch was.</li>
<li><b>Add a [CLS] token</b>: an extra learned token whose final state is used for classification.</li>
<li><b>Transformer encoder</b> x 12: LayerNorm, multi-head self-attention, residual add, LayerNorm, MLP, residual add.</li>
<li><b>Head</b>: linear layer on the [CLS] output.</li>
</ol>
</div>
<div class="card"><h3>Self-attention in one formula</h3>
\[ \text{Attn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V \]
<p>Each token makes a query \(q\) ("what am I looking for?"), a key \(k\) ("what do I contain?") and a value \(v\) ("what I will share"). Token \(i\) gathers a weighted mix of all values, weighted by how well its query matches each key.</p>
<p>So from layer 1, a patch on the left lung can look at the right lung. A CNN needs many layers for that.</p>
<p>Cost: attention compares every token with every token: \(N^2\) pairs (196² ≈ 38k).</p></div>
</div>
${ref('Vaswani et al., "Attention Is All You Need", NeurIPS 2017; Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021.')}`,

String.raw`
<h2>Simulation: patches and attention</h2>
<p class="lead">A synthetic chest image is cut into patches. Click a patch to make it the query and see which patches it attends to. This toy uses brightness similarity instead of learned \(Q\) and \(K\), but the softmax weighting is the real mechanism.</p>
${sim('vit')}`,

String.raw`
<h2>Code: the two core pieces of a ViT</h2>
<py>
#@ Cut the image into patches :: A conv with kernel = stride = 16 is a neat trick: it cuts non-overlapping 16x16 patches and applies the same linear projection to each.
import torch, torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(self, img=224, patch=16, in_ch=3, dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        n = (img // patch) ** 2
        #@ The [CLS] token :: A learned vector, copied for every image in the batch. Its final value is used for classification.
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        #@ Position embeddings :: Learned, one per token (196 patches + 1 CLS), so the model knows where each patch came from.
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
    #@ Patch embedding forward :: The image becomes 196 patch vectors, the CLS token is put in front (197 tokens), and position embeddings are added.
    def forward(self, x):                        # x: (B, 3, 224, 224)
        x = self.proj(x).flatten(2).transpose(1, 2)                         # (B, 196, 768)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)          # (B, 197, 768)
        return x + self.pos

#@ The transformer block :: Two LayerNorms, PyTorch's built-in multi-head attention (it computes Q, K, V internally) and a small MLP.
class Block(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
    def forward(self, x):
        #@ Attention with a residual :: Pre-norm residual: normalize, attend, add back the input (the ResNet idea again).
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        #@ MLP with a residual :: Then an MLP, again added to its input. Stack 12 of these blocks for ViT-Base (about 86 M parameters).
        return x + self.mlp(self.n2(x))
</py>
<p>In practice use <code>timm</code>: <code>timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=2)</code>.</p>`,

String.raw`
<h2>CNN or transformer? What the evidence says</h2>
<div class="two">
<div>
${tbl(['','CNN','ViT'],[
['Built-in assumptions (inductive bias)','locality, translation equivariance','almost none; learns them'],
['Data needed from scratch','moderate','large (ViT used JFT-300M pre-training)'],
['Long-range context','needs depth','from the first layer'],
['Cost vs resolution','linear','quadratic in tokens (Swin fixes with windows)'],
['Typical medical use','classification, segmentation','pre-trained backbones, foundation models']
])}
</div>
<div class="card"><h3>Variants to know</h3>
<ul>
<li><b>DeiT</b> (Touvron et al., ICML 2021): trains ViT on ImageNet-1k only, with a distillation token.</li>
<li><b>Swin</b> (Liu et al., ICCV 2021): attention inside local windows that shift between layers, plus a CNN-like pyramid. Good for dense prediction.</li>
<li><b>Self-supervised ViTs</b>: DINO (Caron et al., ICCV 2021), MAE (He et al., CVPR 2022).</li>
</ul></div>
</div>
<div class="key"><b>For FL and FCL:</b> Qu et al. (CVPR 2022) found transformers are more robust to heterogeneous (non-IID) client data than CNNs. Prompt-based continual learning (L2P, DualPrompt, CODA-Prompt) needs a frozen pre-trained ViT. So ViTs matter a lot in recent FCL papers.</div>`,

String.raw`
<h2>Foundation models: the newest building block</h2>
<div class="two">
<div>
<p>A <b>foundation model</b> is trained on huge, broad data and then adapted to many tasks.</p>
<ul>
<li><b>CLIP</b> (Radford et al., ICML 2021): image and text encoders trained on 400 million image-text pairs; enables zero-shot classification by text prompts. Medical cousins: BiomedCLIP (Zhang et al., 2023, PubMed Central figure-caption pairs).</li>
<li><b>SAM</b> (Kirillov et al., ICCV 2023): promptable segmentation trained on SA-1B (about 11 M images, 1.1 B masks).</li>
<li><b>MedSAM</b> (Ma et al., Nature Communications 2024): SAM adapted to medical images across many modalities.</li>
<li><b>RETFound</b> (Zhou et al., Nature 2023): retinal foundation model trained self-supervised on about 1.6 M retinal images.</li>
<li><b>UNI</b> (Chen et al., Nature Medicine 2024): pathology foundation model.</li>
</ul>
</div>
<div class="card"><h3>Why they change FCL research</h3>
<p>Freeze the big backbone and train only a tiny part: <b>LoRA</b> (Hu et al., ICLR 2022), <b>adapters</b> (Houlsby et al., ICML 2019), <b>prompts</b> (VPT, Jia et al., ECCV 2022).</p>
<ul>
<li>Communication: send kilobytes to megabytes, not hundreds of megabytes.</li>
<li>Forgetting: the frozen backbone cannot forget.</li>
<li>Privacy: fewer shared numbers to attack.</li>
</ul>
<p>Open question for you: do natural-image foundation models transfer well to every modality, and how to continually adapt them across hospitals?</p></div>
</div>`
],
quiz: [
["What did ResNet add to deep networks?", ["Pooling layers", "Shortcut (skip) connections that add the input to the block output", "Attention", "Dropout"], 1, "y = F(x) + x is the residual connection."],
["What does U-Net produce?", ["One label per image", "A label for every pixel (segmentation map)", "Text", "A bounding box only"], 1, "U-Net is a segmentation network with pixel-wise output."],
["In U-Net, skip connections:", ["Add input to output of two layers", "Concatenate encoder feature maps with decoder maps of the same resolution", "Skip training steps", "Remove pooling"], 1, "Long skips concatenate encoder features to recover spatial detail."],
["In a ViT with 224x224 input and 16x16 patches, how many patch tokens are there?", ["14", "196", "256", "224"], 1, "(224/16)² = 14² = 196 (197 with the CLS token)."],
["Which network is the common backbone of CheXNet?", ["VGG-16", "DenseNet-121", "ViT-B", "U-Net"], 1, "CheXNet (Rajpurkar et al., 2017) used DenseNet-121."],
["What is nnU-Net best known for?", ["Being a transformer", "Automatically configuring a U-Net pipeline for a new dataset and being a strong baseline", "Federated training", "Classification only"], 1, "Isensee et al., Nature Methods 2021: self-configuring and winning many challenges."],
["The 'degradation problem' means:", ["Deeper plain networks had higher training error than shallower ones", "Images lose quality", "Models overfit", "GPUs wear out"], 0, "He et al. saw a 56-layer plain net train worse than a 20-layer one: an optimization problem."],
["Why is the identity path important for gradients?", ["It removes ReLU", "Its derivative is 1, so gradients reach early layers without shrinking through every layer", "It doubles the learning rate", "It adds noise"], 1, "The derivative of x + F(x) is 1 + F'(x), so the product across blocks does not vanish."],
["A bottleneck block uses:", ["3x3, 3x3", "1x1 reduce, 3x3, 1x1 expand", "7x7 only", "attention"], 1, "The 1x1 convs shrink and restore channels so the 3x3 runs on a thin tensor."],
["In the original U-Net, why is the output (388) smaller than the input (572)?", ["Stride 2 at the end", "Unpadded (valid) 3x3 convolutions lose 2 pixels each", "Cropping by the user", "Pooling cannot be undone"], 1, "Each valid 3x3 conv removes a 1-pixel border; skips are cropped to match."],
["Self-attention weights for token i come from:", ["softmax of q_i · k_j / √d over all tokens j", "Max pooling", "Kernel sums", "Random numbers"], 0, "Attention compares the query of i with the keys of all tokens, scales and applies softmax."],
["Why does ViT need more data than CNN when trained from scratch?", ["It has more pooling", "It has weaker built-in assumptions (inductive bias) like locality, so it must learn them", "It cannot use GPUs", "It is smaller"], 1, "CNNs assume locality and translation equivariance; ViT must learn such structure from data."],
["Depthwise separable convolution reduces cost because:", ["It uses bigger kernels", "It splits spatial filtering per channel and channel mixing (1x1)", "It removes channels", "It uses attention"], 1, "MobileNet's split cuts computation by about 1/C_out + 1/K²."],
["Why use a 1x1 conv in a ResNet shortcut sometimes?", ["To add non-linearity", "To match channel count or spatial size so the addition is possible", "To pool", "To replace BN"], 1, "A projection shortcut makes x the same shape as F(x)."],
["What does the [CLS] token do in ViT?", ["Marks image borders", "A learned token whose final representation is used for classification", "Holds the label", "Counts patches"], 1, "Its output after the encoder goes to the classification head."],
["Attention cost grows with the number of tokens N as:", ["N", "N log N", "N²", "constant"], 2, "Every token attends to every token: N² pairs. Swin limits this with windows."],
["Why are frozen foundation models plus LoRA attractive for FCL?", ["They need no data", "Tiny trainable parts reduce communication, and the frozen backbone cannot forget", "They remove privacy concerns completely", "They only work on CPUs"], 1, "Communication shrinks and much knowledge is protected, though privacy still needs care."],
["Qu et al. (CVPR 2022) reported that, compared with CNNs, transformers in FL are:", ["Much less robust to non-IID data", "More robust to heterogeneous client data", "Impossible to federate", "Identical"], 1, "They found ViT-style models handle data heterogeneity better."],
["LoRA rank 8 on query and value matrices of all 12 layers of ViT-B (d = 768). Roughly how many trainable parameters?", ["3 thousand", "0.3 million", "30 million", "86 million"], 1, "Each matrix adds r(d + d) = 8 × 1536 = 12,288; × 2 matrices × 12 layers ≈ 295k."],
["ConvNeXt's main lesson was:", ["CNNs are obsolete", "A CNN modernised with transformer-era design choices can match Swin transformers", "Attention is required for ImageNet", "Pooling should be removed"], 1, "Liu et al. (CVPR 2022) showed design details close the gap."]
],
cards: [
["Residual connection", "y = F(x) + x. The block learns a change; the shortcut keeps gradients flowing."],
["Degradation problem", "Deeper plain nets train worse (higher training error); fixed by residuals."],
["Basic vs bottleneck", "Basic: 3x3+3x3 (ResNet-18/34). Bottleneck: 1x1,3x3,1x1 (ResNet-50+)."],
["U-Net parts", "Encoder (what), decoder (where), long skips that concatenate same-resolution features."],
["ResNet skip vs U-Net skip", "ResNet: short, add, for optimization. U-Net: long, concatenate, for spatial detail."],
["nnU-Net", "Self-configuring U-Net pipeline; the baseline reviewers expect for segmentation."],
["ViT steps", "Patchify, linear embed, add position + CLS, transformer blocks, head."],
["Attention formula", "softmax(QKᵀ/√d)V"],
["CNN vs ViT bias", "CNN assumes locality and equivariance; ViT learns them, needs more data or pre-training."],
["Swin transformer", "Attention in shifted local windows with a hierarchical pyramid."],
["Depthwise separable conv", "Per-channel 3x3 then 1x1 mixing; much cheaper (MobileNet)."],
["Foundation model + PEFT", "Freeze big pre-trained model, train LoRA/adapters/prompts: small communication, less forgetting."]
]
});
