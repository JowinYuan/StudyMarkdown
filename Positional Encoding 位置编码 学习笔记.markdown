# Positional Encoding 位置编码 学习笔记

### 一 引言

在自然语言处理中，**序列的顺序信息**至关重要。语言的语义往往依赖于词语的先后次序，例如 “The cat chases the dog” 与 “The dog chases the cat” 虽然包含相同的词语，但表达的含义却截然不同。传统的序列建模方法，如 RNN 及其变体 LSTM、GRU，由于按时间步逐个处理输入，天然能够捕捉序列的先后关系；CNN 则通过卷积核及层叠结构，在一定程度上学习局部的顺序特征。

Transformer 模型之所以能够取得如此卓越的效果，其中的 Attention 机制功不可没。其核心思想是**计算输入序列中每个 token 对整个序列的注意力权重**。设 $q_m$ 和 $k_n$ 分别表示序列中第 $m$ 个和第 $n$ 个词的向量，则注意力权重可表示为：
$$
a_{m,n} = \frac{\exp\left(\frac{q_m^\top k_n}{\sqrt{d}}\right)}{\sum_{j=1}^{N} \exp\left(\frac{q_m^\top k_j}{\sqrt{d}}\right)} \tag{1}
$$
需要注意的是，如果未引入任何位置信息，则 $q_m = q, k_n = k$，公式 (1) 中的注意力权重 $a_{m,n}$ **仅取决于词向量本身的内容，而与它们在序列中的位置无关**。换句话说，无论两个词在序列中的位置如何变化，它们之间的注意力权重都保持不变。然而在自然语言中，词与词之间的关系通常与它们的相对位置密切相关：相邻词语往往具有更强的语义依赖，而远距离词语的依赖可能较弱。

因此，为了使模型更好地捕捉序列顺序信息，需要在注意力计算中引入位置信息，使注意力权重能够**随词间距离变化而动态调整**。我们定义如下函数，该函数表示对词向量 $q$ 注入位置信息 $m$ ,得到 $q_m$ ： 
$$
q_m = f(q, m)
$$
 则 $q_m$ 和 $k_n$ 之间的注意力权重可以表示为：
$$
a_{m,n} = \frac{\exp\left(\frac{f(q,m)^\top f(k,n)}{\sqrt{d}}\right)}{\sum_{j=1}^{N} \exp\left(\frac{f(q,m)^\top f(k,n)}{\sqrt{d}}\right)} \tag{1}
$$


#### 1.1 位置敏感性（Position-Sensitive）

在序列建模中，如果模型的输出会随着输入序列中元素顺序的变化而变化，则该模型是**位置敏感（position-sensitive）**的；反之，**如果输出与输入顺序无关，则模型是位置不敏感（position-insensitive）**。

用数学语言可以表述如下。设模型为函数
$$
y = f(x)
$$
其中输入为词序列
$$
x = \{x_1, x_2, \cdots, x_n\}
$$
输出结果为向量$y$ 。 若对 $x$ 进行任意顺序的置换
$$
x' = \{x_{k_1}, x_{k_2}, \cdots, x_{k_n}\}
$$
都有
$$
f(x) = f(x')
$$
则说明模型 $f$ 对序列的顺序不敏感，即 **position-insensitive**。

在实际文本模型中，RNN 和 textCNN 都是位置敏感的：它们的结构天然考虑了词与词之间的顺序信息，因此输出依赖于输入的排列顺序。而基于注意力机制的 Transformer 则本质上是位置不敏感的：自注意力在计算时只关注输入元素之间的相关性，不依赖它们在序列中的绝对或相对位置。因此，使用这类位置不敏感的模型进行文本建模时，需要通过**位置编码（Positional Encoding）**显式引入词序信息，从而让模型具备位置敏感性。

#### 1.2 为什么不直接用token的索引作为它的位置编码？

直接使用 token 索引作为位置编码存在几个问题：

1. **序列长度可变**：不同句子长度不同，索引范围随之变化。长句子的索引可能很大，会影响模型的泛化能力。
2. **归一化后的索引不一致**：将索引归一化到 0–1 区间会导致同一归一化值在不同长度的序列中表示不同的实际位置，从而破坏绝对位置和相对位置关系。

因此，理想的位置信息应满足以下条件：

- **唯一性**：每个时间步骤（单词在句子中的位置）应对应唯一编码。
- **距离一致性**：任意两个时间步骤之间的距离在不同长度的句子中保持一致。
- **可推广性**：模型应能自然处理比训练时更长的序列，编码值应有界。
- **确定性**：编码应可重复计算，不依赖随机初始化。

满足这些条件的编码方式，能够让 Transformer 在保留注意力机制优势的同时，充分利用序列的顺序信息。

### 二 位置编码详解

#### 2.1 固定位置编码

固定位置编码是最早被提出的 Transformer 位置编码方法，由 Vaswani 等人在 2017 年的论文《Attention is All You Need》中提出。它通过使用正弦和余弦函数将序列中每个位置映射为一个向量，从而在向量中显式注入位置信息。

根据我们定义的注入函数 $f(q,m)$ ，固定位置编码可以表示为：
$$
q_m = f(q, m) = q + PE_m
$$
具体来说：

- $pos$ 表示序列中词元的位置索引（从 0 开始），对应输入矩阵的行号。
- $i$ 表示位置编码向量的维度索引（列号），取值范围 $0 \le i \le d_{model} - 1 $，用于生成多维向量，使每个位置能映射成与隐藏向量同维度的编码。
- 最终生成的 $\text{PE} \in \mathbb{R}^{n \times d_{\text{model}}}$ 矩阵可以直接加到输入矩阵 $X$ 上，使模型在计算自注意力时感知词序。

对于序列中位置 $pos$ 的第 $i$ 维，固定位置编码的公式如下
$$
\text{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \tag{1}
$$

$$
\text{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \tag{2}
$$

使用正余弦公式可将 $pos+k$ 位置的编码表示为 $pos$ 位置编码的线性组合：
$$
\begin{bmatrix}
\text{PE}_{(pos+k, 2i)} \\
\text{PE}_{(pos+k, 2i+1)}
\end{bmatrix}
=
\begin{bmatrix}
\cos(w_i \cdot k) & -\sin(w_i \cdot k) \\
\sin(w_i \cdot k) & \cos(w_i \cdot k)
\end{bmatrix}
\begin{bmatrix}
\text{PE}_{(pos, 2i)} \\
\text{PE}_{(pos, 2i+1)}
\end{bmatrix}, \quad
w_i = \frac{1}{10000^{2i/d_\text{model}}}
$$
**证明过程**

高中的正余弦公式
$$
sin(\alpha + \beta) = sin\alpha cos\beta + cos\alpha sin\beta \tag{3}
$$

$$
cos(\alpha + \beta) = cos\alpha cos\beta - sin\alpha sin\beta \tag{4}
$$

对于位置 $pos + k$ 的位置编码
$$
\text{PE}_{(pos+k, 2i)} = \sin(w_i \cdot (pos + k)) 
= \sin(w_i \cdot pos)\cos(w_i \cdot k) + \cos(w_i \cdot pos)\sin(w_i \cdot k) \tag{5}
$$

$$
\text{PE}_{(pos+k, 2i+1)} = \cos(w_i \cdot (pos + k)) 
= \cos(w_i \cdot pos)\cos(w_i \cdot k) - \sin(w_i \cdot pos)\sin(w_i \cdot k) \tag{6}
$$

其中 $w_i = \frac{1}{10000^{2i/d_{\text{model}}}}$

将公式 (5)、(6) 稍作调整，就有
$$
\text{PE}_{(pos+k, 2i)} 
= \cos(w_i \cdot k)\,\text{PE}_{(pos, 2i)} + \sin(w_i \cdot k)\,\text{PE}_{(pos, 2i+1)} \tag{7}
$$

$$
\text{PE}_{(pos+k, 2i+1)} 
= \cos(w_i \cdot k)\,\text{PE}_{(pos, 2i+1)} - \sin(w_i \cdot k)\,\text{PE}_{(pos, 2i)} \tag{8}
$$

其中，$pos$ 和 $pos+k$ 的相对距离 $k$ 是常数，所以将 (7)、(8)转换为矩阵表示有
$$
\begin{bmatrix}
\text{PE}_{(pos+k, 2i)} \\
\text{PE}_{(pos+k, 2i+1)}
\end{bmatrix}
=
\begin{bmatrix}
u & v \\
-v & u
\end{bmatrix}
\begin{bmatrix}
\text{PE}_{(pos, 2i)} \\
\text{PE}_{(pos, 2i+1)}
\end{bmatrix} \tag{9}
$$
其中 $u = cos(w_i \cdot k), v = sin(w_i \cdot k)$ 为常数，得证。

可以看出，对于 $pos+k$ 位置的向量在某一维 $2i$ 或 $2i+1$ 来说，可以表示为 $pos$ 位置向量在 $2i$ 与 $2i+1$ 维的**线性组合**，这样的线性组合意味着，位置向量中**蕴含了相对位置信息**。

每个位置 $pos$ 的对应的向量可以表示为以下形式，向量长度为 $d_{model}$ ，可以理解为 $d_{model} / 2$ 对正余弦对
$$
PE_{pos}=[sin(w_0 \cdot pos),cos(w_0 \cdot pos),sin(w_1 \cdot pos),cos(w_1 \cdot pos),…,sin(w_{d/2−1} \cdot pos),cos(w_{d/2−1} \cdot pos)]
$$
计算 $PE_{pos} \cdot PE_{pos+k} 时$ 
$$
\begin{align}
\text{PE}_{pos} \cdot \text{PE}_{pos+k} 
&= \sum_{i=0}^{d/2-1} \sin(w_i \, pos)\,\sin(w_i \, (pos+k)) + \cos(w_i \, pos)\,\cos(w_i \, (pos+k)) \\
&= \sum_{i=0}^{d/2-1} \cos(w_i \, (pos - (pos+k))) \\
&= \sum_{i=0}^{d/2-1} \cos(w_i \, k)
\end{align} \tag{10}
$$
其中 $w_i = \frac{1}{10000^{2i/d_{\text{model}}}}$

$PE_{pos}$ 和 $PE_{pos + k}$ 的内积会随着相对位置的递增而逐渐减小，从而表征位置的相对距离。

但是，不难发现，由于距离的对称性， **固定位置编码**方法虽然能够反映相对位置的距离关系，但是无法区分方向：
$$
\text{PE}_{pos} \cdot \text{PE}_{pos+k}  = \text{PE}_{pos+k} \cdot \text{PE}_{pos} \tag{11}
$$
![](C:\Users\Administrator\Desktop\Figure_1.png)

**为什么使用正余弦位置编码？**

1. sin、cos值在[-1, 1]之间，保证了位置编码矩阵的每个值都处于一个稳定范围
2. 每个位置的位置编码都是唯一的，这有利于绝对位置编码
3. 不同位置之间的位置编码也可以进行计算， 这有利于相对位置计算
4. 正弦位置编码具备远程衰减性，即随着两个token间距离的增大，这两个token的位置编码的内积会变小。这是符合直觉的，一般来说距离越远的两个token，关联性也就越小

#### 2.2 可学习位置编码

可学习位置编码不依赖固定公式，而是**为每个位置分配一个可优化的向量**，假设模型隐藏维度是 $d_\text{model}$，序列最大长度为 $L$ ，注入方式仍可表示为：
$$
q_m = f(q, m) = q + P_m \quad P \in \mathbb{R}^{L \times d_\text{model}}
$$
每一行 $P_{pos}$ 对应位置 $pos$ 的编码向量，初始可以随机初始化或全零，然后通过梯度下降在训练过程中更新。

输入序列 $[token_1, token_2, ..., token_N]$ 注入位置后形成最终输入表示： 
$$
E_{input} = E_{token} + P
$$
**优点**：可学习位置编码能够在训练过程中根据具体任务优化每个位置的向量表示，使模型更灵活地捕捉序列中特定位置对任务的贡献。例如，对于某些任务序列开头或结尾的 token 更重要，可学习编码可以自动强化这些位置信息。此外，可学习编码无需依赖固定公式，对不同类型的任务具有较好的适应性。

**缺点**：可学习位置编码在泛化到训练序列长度之外的序列时可能效果下降，因为模型只学到了训练长度范围内的位置向量。此外，它不自带相对位置信息，需要模型在训练中自行学习序列内部的相对关系，因此在数据量有限或序列较长的情况下可能不如固定正弦位置编码稳定。

#### 2.3 旋转位置编码

**旋转位置编码（Rotary Positional Encoding, RoPE）**的出发点是：**通过绝对位置编码的方式实现相对位置编码**，即利用旋转操作将位置 $m$ 的信息融入词向量，使向量间的内积能够自然反映相对位置关系。回顾我们此前定义的位置编码函数，该函数表示对词向量 $q$ 添加绝对位置信息 $m$ ，得到 $q_m$ :
$$
q_m = f(q, m)
$$
RoPE 希望 $q_m$ 与 $k_n$ 之间的点积，即 $f(q, m) \cdot f(k,n)$ 中能够带有相对位置信息 $(m-n)$ 。于是我们的建模目标就变成了找到一个函数 $f(q,m)$ 使得如下关系成立：
$$
f(q,m) \cdot f(k,n) = g(q,k,m-n)
$$
为了简化问题，我们先假设词向量是二维的。让我们先直接抛出问题的答案，如下面这个公式所示，其中 $m$ 为位置下标， $\theta$ 为一个常数：
$$
f(q, m) = R_mq = 
\begin{bmatrix} 
cosm\theta & -sinm\theta \\
sinm\theta & cosm\theta
\end{bmatrix} 
\begin{bmatrix}
q_0 \\
q_1
\end{bmatrix}
$$
在二维空间中，存在一个旋转矩阵 $M(\theta)$ ，当一个二维向量左乘旋转矩阵时，该向量即可实现弧度为 $\theta$ 的**逆时针旋转**操作。
$$
M(\theta) = 
\begin{bmatrix} 
cos\theta & -sin\theta \\
sin\theta & cos\theta
\end{bmatrix}
$$
所以我们得到的是一个向量旋转的函数，左侧的 $R_m$是一个旋转矩阵，$f(q,m)$ 表示在保持向量 $q$ 的模长的同时，将其逆时针旋转 $m\theta$ 。这意味着只需要将向量旋转某个角度，即可实现对该向量添加绝对位置信息，这就是旋转位置编码的由来。

同时我们验证能否通过绝对位置编码的方式来实现相对位置编码：

<img src="C:\Users\Administrator\Desktop\QianJianTec1755431527522.png" style="zoom: 15%;" />

由上式可知 $f(q,m) \cdot f(k,n)$ 的结果是一个关于 $q$ 、$k$ 、$(m-n)$ 的函数 $g(q, k, m-n)$ ，可知函数 $f(q,m)$ 实现了以绝对位置编码实现了相对位置编码。

对于高维向量，我们把高维向量两两一组，分别旋转。最终高维向量的旋转可以表示成如下公式，可以认为左侧便是高维向量的旋转矩阵：

<img src="C:\Users\Administrator\Desktop\QianJianTec1755431632089.png" style="zoom:25%;" />

其中 $\theta$ 并不是固定的角度，而是**每个维度对应的旋转步长**，通常取
$$
\theta_i = \frac{1}{10000^{2i/d_{model}}}
$$
其中 $i$ 为维度对索引。这样，每个维度对旋转的角度随维度不同而变化，从而在高维向量中实现自然的相对位置编码。

**优点：**

旋转位置编码的一个重要优势在于它能够通过**绝对位置表示实现相对位置信息的建模**。这种方式让模型在处理序列时，不仅能够更好地捕捉到不同 token 之间的相对关系，还能在面对不同长度的序列时保持稳定的表现。这种能力显著提升了模型对长文本和复杂依赖关系的理解与处理能力。

此外，RoPE 还具备**远程衰减性**。在其设计中，角度参数 $\theta_i$ 的设置使得随着 token 之间相对距离的增加，它们在注意力计算中的内积结果逐渐减小。这一特性符合自然语言直觉：相距较远的词语通常语义相关性较低。更进一步，RoPE 的**兼容性极强**，它能够无缝嵌入现有的 Transformer 架构，不需要额外的结构改动，简洁高效，便于模型扩展和优化。

### 三 旋转位置编码求解过程

后续补上。。。

### References

[【Transformer系列】深入浅出理解Positional Encoding位置编码.  ](https://blog.csdn.net/m0_37605642/article/details/132866365)

[LLM学习笔记-位置编码篇](https://www.cnblogs.com/laozhanghahaha/p/18303726) 

[如何优雅地编码文本中的位置信息？三种positional encoding方法简述](https://zhuanlan.zhihu.com/p/121126531)

[图解RoPE旋转位置编码及其特性](https://mp.weixin.qq.com/s/-1xVXjoM0imXMC7DKqo-Gw)