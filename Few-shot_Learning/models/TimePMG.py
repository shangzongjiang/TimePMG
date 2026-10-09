import torch
import torch.nn as nn
from layers.Embed import DataEmbedding_Freq_FourierInterpolate, DataEmbedding_FreqInterpolate, DataEmbedding_FreqComplex
from layers.FilterLayer import FrequencyDomainFilterLayer
from layers.Complex_Func import ComplexLayerNorm
from layers.Layers import Bottleneck_Construct

from torch_geometric.nn import MessagePassing
from torch.nn import Parameter
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import softmax
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers import LlamaConfig, LlamaModel
from transformers.models.gpt2.configuration_gpt2 import GPT2Config

import math
import torch.nn.functional as F

from collections import defaultdict


# import os
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"



class ComplexProjection(nn.Module):
    def __init__(self, d_model, freq_len):
        super(ComplexProjection, self).__init__()
        self.linear_real = nn.Linear(d_model, d_model)
        self.linear_imag = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model * 2, freq_len)

    def forward(self, x):
        real_part = self.linear_real(x.real) - self.linear_imag(x.imag)
        imag_part = self.linear_imag(x.real) + self.linear_real(x.imag)
        x = torch.cat((real_part, imag_part), dim=-1)
        x = self.linear_out(x)
        return x

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.c_out = configs.c_out
        self.c_in = configs.enc_in
        self.d_model = configs.d_model
        self.use_norm = configs.use_norm
        self.filter_type = configs.filter_type
        self.quantile = configs.quantile
        self.bandwidth = configs.bandwidth
        self.embedding = configs.embedding # "fourier_interpolate" or "interpolate" or "complex"
        self.top_K_static_freqs = configs.top_K_static_freqs
        self.static_freq_indices = None
        self.model = nn.ModuleList([FrequencyDomainFilterLayer(
            self.seq_len, self.d_model, self.c_in,
            filter_type=configs.filter_type,
            bandwidth=self.bandwidth,
            top_K_static_freqs=self.top_K_static_freqs,
            quantile=self.quantile)
            for _ in range(configs.e_layers)])

        if self.embedding == "fourier_interpolate":
            self.enc_embedding = DataEmbedding_Freq_FourierInterpolate(self.seq_len, self.d_model, self.c_in)
        elif self.embedding == "interpolate":
            self.enc_embedding = DataEmbedding_FreqInterpolate(self.seq_len, self.d_model)
        else:
            self.enc_embedding = DataEmbedding_FreqComplex(self.seq_len, self.d_model)
        self.layer = configs.e_layers
        self.layer_norm = ComplexLayerNorm(self.d_model)
        self.projection = ComplexProjection(self.d_model, configs.pred_len)
        self.top_period = getattr(configs, 'top_period', [1])
        self.top_amp = getattr(configs, 'topk_amplitudes', [1]).long()

        print(self.top_period)


        ###using GPT
        self.is_gpt=configs.is_gpt
        if configs.llm_model == 'GPT2':
            if configs.pretrain:
                model_dir = "/mnt/external/szj/szj/GPT/GPT2_s/"
                self.llm_model = GPT2Model.from_pretrained(model_dir, output_attentions=True,
                                                      output_hidden_states=True)  # loads a pretrained GPT-2 base model
            else:
                print("------------------no pretrain------------------")
                self.llm_model = GPT2Model(GPT2Config())
            self.llm_model.h = self.llm_model.h[:configs.gpt_layers]
            print("gpt2 = {}".format(self.llm_model))



        ###multi-scale world token embeddings
        self.batch_size=configs.batch_size
        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]





        self.num_tokens = 1000
        self.dim_mapping=nn.Linear(configs.enc_in,self.word_embeddings.shape[1])
        self.word_size=configs.word_size
        # word_all = torch.cat([self.vocab_size], self.word_size)
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)
        self.multi_word_layer=nn.ModuleList()
        self.hyperatten=nn.ModuleList()
        self.dec_alllen=0
        for i in range(len(self.word_size)):
            ###计算总的节点数
            if (self.seq_len)% self.top_period[i]!=0:
                length = ((self.seq_len) // self.top_period[i]) + 1
            else:
                length=self.seq_len // self.top_period[i]
            self.dec_alllen=length+self.dec_alllen+self.word_size[i]
            # self.hyperatten.append(HyperAtten(self.word_embeddings.shape[1],configs.enc_in))
            self.hyperatten.append(HyperAtten(self.word_embeddings.shape[1], self.word_embeddings.shape[1]))
            if i!=0:
                self.multi_word_layer.append(nn.Linear(self.word_size[i-1], self.word_size[i]))
                # word_all.append()
            else:
                self.multi_word_layer.append(nn.Linear(self.vocab_size, self.word_size[i]))
        # print("okk")

            """
            if (self.seq_len)% period != 0:
                length = (((self.seq_len) // period) + 1) * period
                # padding = torch.zeros((length - self.seq_len))
                # out = torch.cat([torch.tensor([self.seq_len]), padding])
                # out = torch.cat([
                #     torch.tensor([self.seq_len], dtype=padding.dtype, device=padding.device),
                #     padding
                # ])
                all_out.append(length)
            else:
                length = (self.seq_len)
                out=length // period
                # out = self.seq_len
                all_out.append(out)
            """


        self.multi_conv=Bottleneck_Construct(self.word_embeddings.shape[1],self.word_embeddings.shape[1],self.top_period)
        ###high-order CMA
        self.incidence = incidence_matrix_learn(configs)
        self.dec_mapping=nn.Linear(self.word_embeddings.shape[1], configs.enc_in)
        self.len_mapping=nn.Linear(self.dec_alllen,self.seq_len)


    # def set_static_freq_indices(self, static_freqs_idx):
    #     self.static_freq_indices = static_freqs_idx

    def set_static_freqs_idx(self, static_freqs_idx,top_period):
        for i in range(self.layer):
            try:
                self.model[i].static_filter.set_static_freqs_idx(static_freqs_idx)
                self.static_freq_indices = top_period
            except:
                pass

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        B, T, N = x_enc.size()
        # Normalization from Non-stationary Transformer.
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        x_enc = self.dim_mapping(x_enc)

        # Adaptive multi-scale decomposition (Eq. 5):
        # For each dominant period p_s, pad X_I to be divisible by p_s,
        # then ConvLayer (kernel=p_s, stride=p_s) produces T_s = seq_len//p_s subsequences
        n_scales = len(self.word_size)
        all_out = []
        for i in range(n_scales):
            period = self.static_freq_indices[i]
            if (self.seq_len) % period != 0:
                length = (((self.seq_len) // period) + 1) * period
                padding = torch.zeros([B, (length - self.seq_len), x_enc.shape[2]]).to(x_enc.device)
                out = torch.cat([x_enc, padding], dim=1)
            else:
                out = x_enc
            all_out.append(out)

        # Multi-scale temporal feature extraction via period-aware convolution
        seq_enc = self.multi_conv(all_out)

        enc_in = self.layer_norm(self.enc_embedding(x_enc, x_mark_enc))

        # Multi-scale text prototype extraction (Eq. 6):
        # Linear projections of word token embeddings at each scale
        word_all = []
        concat_all = []
        word_output = self.word_embeddings
        for i in range(n_scales):
            word_output = self.multi_word_layer[i](word_output.permute(1, 0)).permute(1, 0)
            word_all.append(word_output)
            # Expand text prototypes to match batch size dynamically
            word_expanded = word_output.unsqueeze(0).expand(B, -1, -1).permute(0, 2, 1)
            result = torch.cat((seq_enc[i].permute(0, 2, 1), word_expanded), dim=-1).permute(0, 2, 1)
            concat_all.append(result)

        # Group-wise alignment: build incidence matrix and CMC loss (Eq. 8-12)
        incidence_matrix, incidence_weights, loss_con = self.incidence(seq_enc, word_all)
        loss_con /= B

        # Hypergraph convolution for group-wise interaction (Eq. 11)
        out_all = []
        for i in range(n_scales):
            output = self.hyperatten[i](
                concat_all[i], incidence_matrix[i], incidence_weights[i])
            out_all.append(output)

        # Concatenate updated multi-scale features and feed into LLM
        multi_all = torch.cat(out_all, dim=1)

        # LLM-based forecasting module
        dec_out = self.llm_model(inputs_embeds=multi_all).last_hidden_state
        # Project back to input dimension and target length
        dec_out = self.dec_mapping(dec_out)
        dec_out = self.len_mapping(dec_out.permute(0, 2, 1)).permute(0, 2, 1)




        """
        ###original(原来的代码)
        for i in range(self.layer):
            enc_out = self.model[i](enc_in)
            enc_out = self.layer_norm(enc_out)
        #out (B, N, d_model)
        dec_in = enc_out + enc_in
        dec_out = self.projection(dec_in)
        dec_out = dec_out.transpose(2,1)[:, :, :self.c_out]
        """

        # De-Normalization from Non-stationary Transformer
        if self.use_norm:
            dec_out = dec_out * \
                      (stdev[:, 0, :].unsqueeze(1).repeat(
                          1, self.pred_len, 1))
            dec_out = dec_out + \
                      (means[:, 0, :].unsqueeze(1).repeat(
                          1, self.pred_len, 1))

        return dec_out[:, -self.pred_len:, :],loss_con




class incidence_matrix_learn(nn.Module):
    def __init__(self,configs):
        super(incidence_matrix_learn, self).__init__()
        self.seq_len = configs.seq_len
        self.window_size=configs.window_size
        self.inner_size=configs.inner_size
        self.dim=configs.d_model
        self.hyper_num=configs.hyper_num
        self.alpha=3
        self.k=configs.k
        self.embedhy=nn.ModuleList()
        self.embednod=nn.ModuleList()
        self.linhy=nn.ModuleList()
        self.linnod=nn.ModuleList()
        self.word_size = configs.word_size

        self.top_period = configs.top_period
        self.top_K_static_freqs = configs.top_K_static_freqs

        all_out=[]

        for i in range(len(self.word_size)):
            period=self.top_period[i]
            output=torch.tensor((self.seq_len // period if self.seq_len % period == 0 else math.ceil(self.seq_len / period)) + self.word_size[i])

            all_out.append(output)

        self.nodnum=all_out
            # getattr(configs, 'top_period', [1])
        # self.extend=nn.Linear
        for i in range(len(self.hyper_num)):
            # self.embednod.append(nn.Linear(self.nodnum[i], self.dim))
            self.embedhy.append(nn.Embedding(self.hyper_num[i],self.dim))
            self.linhy.append(nn.Linear(self.dim,self.dim))
            self.linnod.append(nn.Linear(self.dim,self.dim))
            self.embednod.append(nn.Embedding(self.nodnum[i],self.dim))

            # if i==0:
            #     self.embednod.append(nn.Embedding(self.seq_len,self.dim))
            # else:
            #     product=math.prod(self.window_size[:i])
            #     layer_size=math.floor(self.seq_len/product)
            #     self.embednod.append(nn.Embedding(int(layer_size),self.dim))

        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x, word):
        hyperedge_all = []
        incidence_weights = []
        batch_size = x[0].size(0)
        loss_all = x[0].new_zeros(())

        for i in range(len(self.hyper_num)):
            word_expanded = word[i].unsqueeze(0).expand(batch_size, -1, -1)
            node_features = torch.cat((x[i], word_expanded), dim=1)
            num_nodes = node_features.size(1)
            node_idx = torch.arange(num_nodes, device=x[i].device)
            edge_idx = torch.arange(self.hyper_num[i], device=x[i].device)
            node_embeddings = self.embednod[i](node_idx)
            edge_embeddings = self.embedhy[i](edge_idx)

            # Eq. (8): normalize each node's affinities over hyperedges.
            scores = self.alpha * (node_embeddings @ edge_embeddings.T)
            probabilities = F.softmax(F.relu(scores), dim=-1)
            hypergraph, edge_weight = topk_incidence_st(probabilities, self.k)

            # Eq. (12): discrete groups define positive pairs. Gradients to
            # the structure embeddings flow through GWA's floating weights.
            positives = build_pos_indices_from_edge_index(hypergraph, num_nodes)
            loss_all = loss_all + acl_loss_batched(
                node_features.reshape(-1, node_features.size(-1)),
                positives, num_nodes, tau=0.1)
            hyperedge_all.append(hypergraph)
            incidence_weights.append(edge_weight)

        return hyperedge_all, incidence_weights, loss_all


def topk_incidence_st(probabilities, k):
    """Hard Top-K topology (Eq. 9) with straight-through connection weights.

    The sparse support is discrete; retained weights are exactly one in the
    forward pass and differentiate through the soft affinities in backward.
    Softmax also couples these affinities to the unselected hyperedge logits.
    Do not reconstruct the weights from the integer indices: that breaks STE.
    """
    if k < 1 or probabilities.size(1) < 1:
        raise ValueError("Top-K and the number of hyperedges must be positive")
    selected = probabilities.topk(min(k, probabilities.size(1)), dim=1).indices
    hard = torch.zeros_like(probabilities).scatter_(1, selected, 1.0)
    incidence = hard + (probabilities - probabilities.detach())
    # Hyperedge-major order; keep original hyperedge IDs (including gaps).
    edge_index = hard.T.nonzero(as_tuple=False).T.flip(0).contiguous()
    edge_weight = incidence[edge_index[0], edge_index[1]]
    return edge_index, edge_weight


class HyperAtten(MessagePassing):
    def __init__(self,
                 in_channels,
                 out_channels,
                 use_attention=True,
                 heads=1,
                 concat=True,
                 negative_slope=0.2,
                 dropout=0.1,
                 bias=False):
        super(HyperAtten, self).__init__(aggr='add', node_dim=0)
        self.soft=nn.Softmax(dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_attention = use_attention


        if self.use_attention:
            self.heads = heads
            self.concat = concat
            self.negative_slope = negative_slope
            self.dropout = dropout
            self.weight = Parameter(
                torch.Tensor(in_channels, out_channels))

            self.att = Parameter(torch.Tensor(1, heads, 2 * int(out_channels / heads)))

        else:
            self.heads = 1
            self.concat = True
            self.weight = Parameter(torch.Tensor(in_channels, out_channels))

        if out_channels % self.heads != 0:
            raise ValueError("out_channels must be divisible by heads")
        if bias:
            output_dim = out_channels if self.concat else out_channels // self.heads
            self.bias = Parameter(torch.Tensor(output_dim))
        else:

            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.weight)
        if self.use_attention:
            glorot(self.att)
        zeros(self.bias)

    def message(self, x_j, edge_index_i, norm, alpha):
        return (norm[edge_index_i].view(-1, 1, 1, 1)
                * alpha.unsqueeze(-1) * x_j)

    def forward(self, x, hyperedge_index, incidence_weight=None):
        """Sparse attention and symmetric hypergraph propagation (Eq. 10-11).

        x: [batch, nodes, in_channels]; incidence_weight: one STE value per
        node-hyperedge connection. Omitting weights uses a fixed binary graph.
        """
        batch_size, num_nodes, _ = x.shape
        channels_per_head = self.out_channels // self.heads
        projected = torch.matmul(x, self.weight)
        x_nodes = projected.reshape(
            batch_size, num_nodes, self.heads, channels_per_head).transpose(0, 1)
        node_idx, edge_idx = hyperedge_index
        if incidence_weight is None:
            incidence_weight = projected.new_ones(node_idx.numel())
        incidence_weight = incidence_weight.to(dtype=projected.dtype, device=x.device)

        if node_idx.numel() == 0:
            # Preserve every isolated node and a valid zero-gradient path.
            out = x_nodes * 0 + incidence_weight.sum() * 0
        else:
            num_edges = int(edge_idx.max().item()) + 1
            node_degree = projected.new_zeros(num_nodes).index_add(0, node_idx, incidence_weight)
            edge_degree = projected.new_zeros(num_edges).index_add(0, edge_idx, incidence_weight)
            node_norm = node_degree.clamp_min(1).rsqrt()
            edge_norm = edge_degree.clamp_min(1).reciprocal()

            if self.use_attention:
                # Sum all members of each hyperedge without Python tensor keys.
                edge_features = x_nodes.new_zeros(
                    num_edges, batch_size, self.heads, channels_per_head)
                edge_features = edge_features.index_add(
                    0, edge_idx,
                    x_nodes[node_idx] * incidence_weight.view(-1, 1, 1, 1))
                pairs = torch.cat((x_nodes[node_idx], edge_features[edge_idx]), dim=-1)
                logits = F.leaky_relu(
                    (pairs * self.att.unsqueeze(1)).sum(dim=-1), self.negative_slope)
                alpha = softmax(logits, node_idx, num_nodes=num_nodes)
                alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            else:
                alpha = projected.new_ones(node_idx.numel(), 1, self.heads)
            # Apply differentiable incidence weights in BOTH propagation steps.
            alpha = alpha * incidence_weight.view(-1, 1, 1)
            normalized_nodes = x_nodes * node_norm.view(-1, 1, 1, 1)
            self.flow = 'source_to_target'
            edges = self.propagate(
                hyperedge_index, x=(normalized_nodes, None),
                norm=edge_norm, alpha=alpha, size=(num_nodes, num_edges))
            # Reverse the indices instead of mutating MessagePassing.flow;
            # PyG may compile its propagation direction at initialization.
            out = self.propagate(
                hyperedge_index.flip(0), x=(edges, None), norm=node_norm,
                alpha=alpha, size=(num_edges, num_nodes))

        out = F.elu(out).transpose(0, 1)
        if self.concat:
            out = out.reshape(batch_size, num_nodes, self.out_channels)
        else:
            out = out.mean(dim=2)
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self):
        return "{}({}, {})".format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)




def build_pos_indices_from_edge_index(edge_index, num_nodes_per_sample):
    """
    构建局部正样本索引，形如 [[2,3], [1,3], [1,2], ...]
    """
    node_idx, hedge_idx = edge_index
    hedge_to_nodes = defaultdict(list)

    for n, h in zip(node_idx.tolist(), hedge_idx.tolist()):
        hedge_to_nodes[h].append(n)

    pos_dict = defaultdict(set)
    for nodes in hedge_to_nodes.values():
        for i in nodes:
            for j in nodes:
                if i != j:
                    pos_dict[i].add(j)

    pos_indices = []
    for i in range(num_nodes_per_sample):
        pos_indices.append(list(pos_dict[i]))

    return pos_indices


def acl_loss_batched(node_embeddings, pos_indices_local, num_nodes_per_sample, tau=0.1):
    """
    node_embeddings: [B*N, D]
    pos_indices_local: List[List[int]], 每个样本共享的正样本集合（0~N-1 局部编号）
    """
    B = node_embeddings.shape[0] // num_nodes_per_sample
    D = node_embeddings.shape[1]
    loss = 0.0
    valid_count = 0

    for b in range(B):
        # 取出该样本的节点特征 [N, D]
        start = b * num_nodes_per_sample
        end = (b + 1) * num_nodes_per_sample
        n = node_embeddings[start:end]

        # 归一化后计算 [N, N] 相似度矩阵
        sim = torch.matmul(F.normalize(n, dim=1), F.normalize(n, dim=1).T) / tau

        for i in range(num_nodes_per_sample):
            pos_i = pos_indices_local[i]
            if len(pos_i) == 0:
                continue

            denom = torch.logsumexp(sim[i], dim=0)
            pos_sims = sim[i, pos_i]
            loss_i = - (pos_sims - denom).mean()

            loss += loss_i
            valid_count += 1

    return loss / valid_count if valid_count > 0 else node_embeddings.sum() * 0.0
