COURSE.push({
id: 'cnn', title: 'How CNNs actually work', sub: 'Convolution, pooling, receptive field, live simulation',
slides: [
String.raw`
<p class="sec-tag">Section 2</p>
<h2>Why not just use a normal (fully connected) network for images?</h2>
<div class="two">
<div>
<p>A 224 x 224 colour image has \(224 \times 224 \times 3 = 150{,}528\) numbers. One fully connected layer with 1000 neurons needs about <b>150 million</b> weights, and it treats a pixel in the top-left corner as unrelated to its neighbour.</p>
<p>A Convolutional Neural Network (CNN) uses three smart ideas (LeCun et al., Proc. IEEE 1998, "LeNet"):</p>
<ol>
<li><b>Local connectivity</b>: each neuron looks only at a small patch, like 3 x 3 pixels. Edges and textures are local.</li>
<li><b>Weight sharing</b>: the same small filter slides over the whole image. A nodule detector useful in the top-left is useful in the bottom-right too.</li>
<li><b>Hierarchy</b>: early layers find edges, later layers combine them into shapes and objects.</li>
</ol>
</div>
<div class="card"><h3>Count the savings</h3>
<p>A 3 x 3 filter on a 3-channel image has \(3 \times 3 \times 3 + 1 = 28\) weights. 64 such filters = <b>1,792</b> weights, whatever the image size.</p>
<p>Compare 150 million. Fewer weights means less overfitting, less memory, and in FL, less to send over the network.</p>
<p><b>Translation equivariance:</b> if the tumour moves 10 pixels right, the feature map moves 10 pixels right too.</p></div>
</div>`,

String.raw`
<h2>Convolution by hand: one number at a time</h2>
<div class="two">
<div>
<p>Place a 3 x 3 <b>kernel</b> (filter) on the top-left 3 x 3 patch of the image. Multiply each pair of overlapping numbers and add them up. That sum is one output pixel. Slide one step right and repeat.</p>
\[ \text{out}(i,j) = \sum_{u=0}^{2}\sum_{v=0}^{2} \text{in}(i+u,\, j+v)\cdot k(u,v) + b \]
<p><b>Example: a vertical edge detector</b></p>
<p>Image patch (bright left, dark right) and kernel:</p>
${tbl(['Patch','','Kernel'],[['9 9 0','','1 0 −1'],['9 9 0','times','1 0 −1'],['9 9 0','','1 0 −1']])}
<p>Sum \(= (9\cdot1 + 9\cdot0 + 0\cdot(-1)) \times 3 = 27\). A big number means "a vertical edge is here". On a flat patch (all 9s) the sum would be 0.</p>
</div>
<div class="card"><h3>Key facts</h3>
<ul>
<li>The kernel values are <b>learned</b>, not designed by hand. Classic hand-made kernels (Sobel, blur) are only for intuition.</li>
<li>Deep learning libraries actually compute cross-correlation (no kernel flip) but everyone calls it convolution.</li>
<li>Output of one kernel = one <b>feature map</b> (also called activation map or channel).</li>
<li>A layer has many kernels, so it produces many feature maps.</li>
</ul></div>
</div>`,

String.raw`
<h2>Simulation: slide a kernel over a tiny X-ray</h2>
<p class="lead">Click pixels in the input to draw. Click kernel cells to change them. Press Step to move the kernel one position and watch the arithmetic, or Run to fill everything.</p>
${sim('conv')}
<p>Try: the vertical-edge kernel lights up the left and right borders of the shape. Switch to horizontal edges. Set stride 2 and see the output shrink. Turn on padding and the output keeps the input size.</p>`,

String.raw`
<h2>Padding, stride and the output size formula</h2>
<div class="two">
<div>
<ul>
<li><b>Padding \(P\)</b>: add a border of zeros so the kernel can sit on edge pixels and the output keeps its size.</li>
<li><b>Stride \(S\)</b>: how many pixels the kernel jumps each step. Stride 2 halves the size.</li>
<li><b>Kernel size \(K\)</b>, input size \(N\).</li>
</ul>
\[ O = \left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1 \]
<h3>Check yourself with real networks</h3>
<ul>
<li>N = 32, K = 3, P = 1, S = 1: O = (32 + 2 − 3)/1 + 1 = <b>32</b> ("same" padding).</li>
<li>ResNet first layer: N = 224, K = 7, P = 3, S = 2: O = ⌊(224 + 6 − 7)/2⌋ + 1 = <b>112</b>.</li>
<li>Original U-Net: N = 572, K = 3, P = 0: O = <b>570</b> (shrinks by 2 each conv).</li>
</ul>
</div>
<div class="card"><h3>Channels and weight shapes</h3>
<p>Input with \(C_{in}\) channels (1 for X-ray, 3 for RGB). A conv layer with \(C_{out}\) kernels has weight tensor of shape</p>
\[ C_{out} \times C_{in} \times K \times K \]
<p>Each kernel spans <i>all</i> input channels. Parameters:</p>
\[ C_{out}\,(C_{in} K^2 + 1) \]
<p>Example: 3 to 64 channels, 3 x 3: \(64 \times (27 + 1) = 1792\).</p>
<p>In PyTorch: <code>nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)</code>.</p></div>
</div>`,

String.raw`
<h2>Activation and pooling</h2>
<div class="two">
<div>
<h3>ReLU after every conv</h3>
<p>\(\text{ReLU}(z) = \max(0, z)\) keeps positive responses ("pattern found") and zeros the rest. It adds the non-linearity that makes depth useful.</p>
<h3>Max pooling</h3>
<p>Split the feature map into 2 x 2 windows and keep only the largest value. The map shrinks by half in each direction.</p>
${tbl(['Window','Max'],[['1 3 / 2 8','8'],['0 4 / 1 1','4']])}
<p>Why: fewer numbers to process, a larger view for later layers, and small shifts of the pattern do not change the result much (local invariance).</p>
<p><b>Average pooling</b> takes the mean instead. <b>Global average pooling</b> (Lin et al., "Network in Network", ICLR 2014) averages each whole feature map into one number, used before the final classifier in ResNet.</p>
</div>
<div>${flow([['Conv 3x3','find local patterns'],['ReLU','keep positive evidence'],['Pool 2x2','shrink, keep strongest'],['Repeat','deeper = more abstract']],'v')}</div>
</div>`,

String.raw`
<h2>Receptive field: how much of the image a neuron "sees"</h2>
<div class="two">
<div>
<p>A neuron in layer 1 with a 3 x 3 kernel sees 3 x 3 pixels. A neuron in layer 2 sees 3 x 3 neurons of layer 1, each of which saw 3 x 3 pixels, so it sees <b>5 x 5</b> pixels. Three layers: <b>7 x 7</b>.</p>
\[ r_l = r_{l-1} + (k_l - 1)\prod_{i<l} s_i \]
<p>(\(k\) = kernel size, \(s\) = stride.) Pooling and stride make the receptive field grow fast.</p>
<p><b>VGG's insight</b> (Simonyan and Zisserman, ICLR 2015): three stacked 3 x 3 convs see the same 7 x 7 area as one 7 x 7 conv, but use \(3 \cdot 9C^2 = 27C^2\) weights instead of \(49C^2\), and have three ReLUs instead of one.</p>
</div>
<div class="card"><h3>Why it matters in medicine</h3>
<p>To call a lung nodule malignant, a radiologist looks at the nodule <i>and</i> its surroundings. The deep neurons must have a receptive field large enough to cover the lesion and context.</p>
<p>For segmentation of large organs in 3D CT, nnU-Net (Isensee et al., Nature Methods 2021) chooses network depth so the receptive field covers the image patch.</p></div>
</div>
<svg class="fig" viewBox="0 0 640 170" role="img" aria-label="Receptive field grows from 1 to 3 to 5 pixels across layers">
<g><rect x="20" y="40" width="150" height="110" class="bx"/><rect x="65" y="65" width="60" height="60" class="bxa" style="fill:none"/><rect x="85" y="85" width="20" height="20" class="bxf"/><text x="95" y="30" text-anchor="middle" class="tx">Input: 5 x 5 seen</text></g>
<g><rect x="245" y="40" width="150" height="110" class="bx"/><rect x="290" y="65" width="60" height="60" class="bxa" style="fill:none"/><rect x="310" y="85" width="20" height="20" class="bxf"/><text x="320" y="30" text-anchor="middle" class="tx">Layer 1: 3 x 3 seen</text></g>
<g><rect x="470" y="40" width="150" height="110" class="bx"/><rect x="535" y="85" width="20" height="20" class="bxf"/><text x="545" y="30" text-anchor="middle" class="tx">Layer 2: one neuron</text></g>
<path d="M455 95 L355 95" class="la" marker-end="url(#aha)"/><path d="M230 95 L130 95" class="la" marker-end="url(#aha)"/>
</svg>`,

String.raw`
<h2>What CNN layers learn: from edges to diagnosis</h2>
${flow([['Layer 1-2','edges, blobs, intensity changes'],['Layer 3-4','textures: rib patterns, vessel branches, tissue grain'],['Layer 5+','parts: nodule-like round shapes, organ boundaries'],['Head','combine parts into "pneumonia: 0.92"','f']])}
<div class="two">
<div><p>Zeiler and Fergus ("Visualizing and Understanding Convolutional Networks", ECCV 2014) projected activations back to pixel space and showed this hierarchy: early filters look like edges and colour blobs, deeper ones respond to object parts.</p>
<p><b>Transfer learning</b> works because early features (edges, textures) are general. A network pre-trained on ImageNet photos already has useful edge detectors for X-rays, so we fine-tune it instead of starting from random weights. Raghu et al. (NeurIPS 2019, "Transfusion") studied this for medical imaging and found that much of the benefit comes from feature reuse and good weight scaling, and that small models can do well too.</p></div>
<div class="card"><h3>Seeing what the model looks at</h3><p><b>CAM</b> (Zhou et al., CVPR 2016) and <b>Grad-CAM</b> (Selvaraju et al., ICCV 2017) make heatmaps of the image regions that drove a decision. Doctors use them to check the model is not looking at a hospital tag or a ruler. They are also the basis of weakly supervised segmentation (section 12).</p></div>
</div>`,

String.raw`
<h2>From feature maps to a prediction, with real shapes</h2>
<p class="lead">A full small CNN on a 28 x 28 grey X-ray. Shapes are (channels, height, width).</p>
${flow([['Input','(1, 28, 28)'],['Conv 3x3, 16 + ReLU','(16, 28, 28)'],['MaxPool 2','(16, 14, 14)'],['Conv 3x3, 32 + ReLU','(32, 14, 14)'],['MaxPool 2','(32, 7, 7)'],['Flatten','1568 numbers'],['Linear','2 logits'],['Softmax','P(normal), P(pneumonia)','f']])}
${tbl(['Layer','Weights','Calculation'],[['Conv 1','160','16 × (1·9 + 1)'],['Conv 2','4,640','32 × (16·9 + 1)'],['Linear','3,138','1568 × 2 + 2'],['Total','7,938','tiny, sends in a few kB']])}
<p>Modern networks replace Flatten + Linear with global average pooling + Linear, which makes them work for any input size and cuts parameters.</p>`,

String.raw`
<h2>2D, 3D and 2.5D: CNNs for CT and MRI volumes</h2>
<div class="three">
<div class="card"><h3>2D</h3><p>Treat each slice as an image. Cheap, can use ImageNet pre-training, but ignores the neighbouring slices.</p></div>
<div class="card"><h3>3D</h3><p>Kernels of 3 x 3 x 3 slide in depth too: <code>nn.Conv3d</code>. Captures 3D shape of tumours and organs. Costs about 3 times more weights per kernel and much more memory, so we train on patches (e.g. 128 x 128 x 128).</p></div>
<div class="card"><h3>2.5D</h3><p>Feed a few neighbouring slices as channels of a 2D network. A cheap middle ground.</p></div>
</div>
<div class="key"><b>FL note:</b> 3D models are larger and slower. In FL, hospitals with small GPUs may struggle, and sending big models costs bandwidth. The FeTS brain-tumour federation (Pati et al., Nature Communications 2022) used 3D U-Net style models across 71 sites.</div>
<p>Anisotropic voxels (for example 0.7 x 0.7 x 5 mm) are common in MRI; nnU-Net handles them by choosing different kernel sizes or pooling per axis.</p>`,

String.raw`
<h2>Code: a clean CNN class, explained step by step</h2>
<p class="lead">Architecture first: two "conv blocks" (conv, norm, ReLU, pool) then global average pooling and a linear head. We use GroupNorm because it behaves well in federated training.</p>
${flow([['x (B,1,28,28)'],['Block 1','conv 1 to 32, GN, ReLU, pool'],['Block 2','conv 32 to 64, GN, ReLU, pool'],['GAP','average each map: (B,64)'],['Linear','(B, num_classes)','f']])}
<py>
#@ A reusable conv block :: A helper that builds one block (conv, norm, ReLU, pool), so we do not repeat code. <code>bias=False</code> because the norm layer that follows has its own shift. GroupNorm with 8 groups normalizes inside each image, independent of the batch, which avoids BatchNorm's problems in FL.
import torch.nn as nn

def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=8, num_channels=c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2))

#@ Create the layers :: Every PyTorch model is a class that inherits <code>nn.Module</code>; layers created in <code>__init__</code> become trainable parameters automatically. Adaptive average pooling to size 1 is global average pooling. The last linear layer is the <b>head</b>: personalized FL often keeps it local (section 6) and continual learning often grows or corrects it (section 10).
class SmallCNN(nn.Module):
    def __init__(self, in_ch=1, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(block(in_ch, 32), block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, num_classes)

    #@ Define the data flow :: <code>forward</code> says how an image moves through the layers. The comments show the shape after each line.
    def forward(self, x):
        h = self.features(x)          # (B, 64, 7, 7) for 28x28 input
        h = self.pool(h).flatten(1)   # (B, 64)
        return self.head(h)           # (B, num_classes) logits

#@ Count the parameters :: About 19 thousand here. Times 4 bytes, that is what one FL upload costs.
model = SmallCNN()
print(sum(p.numel() for p in model.parameters()))
</py>`
],
quiz: [
["What does a convolution kernel do?", ["Sorts pixels", "Slides over the image computing weighted sums of local patches", "Deletes noise", "Resizes the image"], 1, "Each output value is the sum of element-wise products of the kernel and a local patch."],
["What is weight sharing in CNNs?", ["Hospitals share weights", "The same kernel is applied at every position of the image", "All layers use the same weights", "Weights are copied to the GPU"], 1, "One kernel is reused across the image, giving far fewer parameters and translation equivariance."],
["Max pooling 2x2 on the window [1, 3; 2, 8] gives:", ["14", "3.5", "8", "1"], 2, "Max pooling keeps the largest value, 8."],
["What does padding do?", ["Adds zeros around the border so the kernel can cover edge pixels and output size can be kept", "Adds noise", "Removes the border", "Doubles the channels"], 0, "Zero padding lets the output keep its spatial size (e.g. P = 1 for a 3x3 kernel)."],
["A feature map is:", ["The input image", "The output of one kernel over the image", "The loss curve", "The label map"], 1, "Each kernel produces one feature map (channel)."],
["Stride 2 generally:", ["Doubles the output size", "Halves the output size", "Has no effect", "Adds channels"], 1, "The kernel jumps 2 pixels at a time, so the output is about half the size per dimension."],
["Why is ReLU applied after convolution?", ["To normalize", "To add non-linearity so stacked layers can learn complex functions", "To pool", "To compute the loss"], 1, "Without it, stacked convolutions are still a single linear operation."],
["Output size for N = 224, K = 7, P = 3, S = 2?", ["224", "112", "109", "56"], 1, "floor((224 + 6 - 7)/2) + 1 = floor(111.5) + 1 = 112."],
["How many parameters in nn.Conv2d(3, 64, 3) with bias?", ["576", "1,728", "1,792", "192"], 2, "64 × (3·3·3 + 1) = 64 × 28 = 1792."],
["Two stacked 3x3 conv layers (stride 1) give a receptive field of:", ["3 x 3", "5 x 5", "6 x 6", "9 x 9"], 1, "r = 3 + (3 - 1) = 5."],
["Why did VGG prefer stacked 3x3 convs to one 7x7?", ["Fewer weights (27C² vs 49C²) and more non-linearities for the same receptive field", "Faster on CPUs only", "They see a larger area", "7x7 is not allowed"], 0, "Three 3x3 layers cover 7x7 with fewer weights and three ReLUs."],
["Global average pooling turns a (64, 7, 7) tensor into:", ["(64,)", "(7, 7)", "(1, 7, 7)", "(64, 49)"], 0, "It averages each of the 64 maps to a single number."],
["Why does transfer learning from ImageNet help for X-rays?", ["X-rays are colour photos", "Early layers learn general edges and textures that are reusable", "ImageNet contains X-rays", "It removes the need for labels"], 1, "Low-level features are generic; fine-tuning adapts higher layers."],
["The weight tensor of nn.Conv2d(16, 32, 3) has shape:", ["(16, 32, 3, 3)", "(32, 16, 3, 3)", "(32, 3, 3)", "(3, 3, 16)"], 1, "PyTorch stores (C_out, C_in, K, K)."],
["What is a main downside of 3D CNNs for federated hospitals?", ["They cannot segment", "High memory and compute, and larger models to communicate", "They need RGB input", "They do not use kernels"], 1, "3D kernels and volumes increase memory, compute and model size."],
["Grad-CAM produces:", ["New training images", "A heatmap of regions that influenced a class score", "Segmentation labels from experts", "Model weights"], 1, "It weights feature maps by averaged gradients to highlight important regions."],
["Translation equivariance means:", ["Output does not change at all when input shifts", "If the input shifts, the feature map shifts the same way", "The model ignores position", "The model rotates images"], 1, "Convolution is equivariant; pooling adds some local invariance."],
["Receptive field after conv(k=3,s=1), then pool(k=2,s=2), then conv(k=3,s=1)?", ["5", "6", "8", "7"], 2, "r1 = 3; pool: r = 3 + (2-1)·1 = 4, stride product becomes 2; conv: r = 4 + (3-1)·2 = 8."],
["A conv layer maps 64 to 64 channels with 3x3x3 kernels (3D, no bias). Parameters?", ["36,864", "110,592", "1,728", "4,096"], 1, "64 × 64 × 27 = 110,592, three times the 2D 3x3 count of 36,864."],
["Why does the slide's SmallCNN use bias=False in conv layers?", ["Bias is illegal with ReLU", "The following normalization layer subtracts the mean and has its own learnable shift, so a conv bias is redundant", "To make it non-linear", "To reduce receptive field"], 1, "GroupNorm/BatchNorm remove the mean and add a learnable offset, making the conv bias redundant."]
],
cards: [
["Three CNN ideas", "Local connectivity, weight sharing, hierarchical features."],
["Output size formula", "O = floor((N + 2P − K)/S) + 1"],
["Conv parameter count", "C_out × (C_in × K² + 1) with bias."],
["Feature map", "Output of one kernel across the image; one channel of the next layer's input."],
["Max pooling", "Keep the largest value per window; shrinks maps and adds small-shift invariance."],
["Receptive field", "Input region that affects one neuron; grows with depth, kernel size and stride."],
["VGG 3x3 insight", "3 stacked 3x3 = 7x7 view, 27C² vs 49C² weights, more ReLUs."],
["Global average pooling", "Average each feature map to one number; replaces large Flatten+Linear."],
["Feature hierarchy", "Edges, then textures, then parts, then objects (Zeiler & Fergus 2014)."],
["2D vs 3D CNN", "3D kernels see depth (CT/MRI) but cost more memory, compute and bandwidth."],
["Grad-CAM", "Heatmap from gradient-weighted feature maps showing what drove a prediction."],
["Head of a network", "Final classifier layer(s); often kept local in personalized FL and corrected in class-incremental CL."]
]
});
