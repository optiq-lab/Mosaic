import warnings

import torch.nn as nn
import torch
import torch.nn.functional as F
from mosaic.utils.cogfig import Config
from mosaic.model.metadata import score_blocks

# x[:, :, 37:41] holds pre_y: one block-size feature slot per entry of
# blk_list. The trained nets hard-code 4 slots (blk_list == [16, 32, 64, 128]).
X_PRE_BLK = 37


class BottleneckBlock(nn.Module):
    def __init__(self, in_features, bottleneck_features, dropout=0.1):
        super().__init__()
        self.norm = nn.BatchNorm1d(in_features)
        self.down = nn.Linear(in_features, bottleneck_features)
        self.up = nn.Linear(bottleneck_features, in_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = F.silu(self.down(x))
        x = self.dropout(x)
        x = self.up(x)
        out = residual + x
        return out


class Net(nn.Module):
    def __init__(self, input_dim=41, output_dim=3):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.res = nn.Sequential(
            BottleneckBlock(256, 64, dropout=0.1),
            BottleneckBlock(256, 64, dropout=0.1),
            BottleneckBlock(256, 64, dropout=0.1),
        )
        self.norm_final = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, output_dim)

    def forward(self, x):
        B, H, D = x.size()
        x = x.view(B * H, D)
        x = F.silu(self.fc1(x))
        x = self.res(x)
        x = self.norm_final(x)
        x = self.fc2(x)
        return x.view(B, H, -1)



class predictor:
    def __init__(self, my_config: Config, num_reqs, num_layers, q_head, kv_head, head_dim, kv_last_page_len_local, lse_sink, o_sink, lse_local, o_local, gpu_lse, gpu_output):
        self.my_config = my_config
        self.num_reqs = num_reqs
        self.num_layers = num_layers
        self.device = my_config.main_device
        self.dtype = my_config.dtype
        self.q_head = q_head
        self.kv_head = kv_head
        self.head_groups = self.q_head // self.kv_head
        self.head_dim = head_dim
        self.scaling = head_dim ** (-0.5)

        torch.set_float32_matmul_precision('high')
        self.input_num = 41
        self.output_num = 3

        self.net = Net(self.input_num, self.output_num).to(device=self.device)
        net_path = self.my_config.predict_net_path / "Net.pth"
        norm_path = self.my_config.predict_net_path / "norm.pt"

        if net_path.exists():
            self.net.load_state_dict(torch.load(net_path, map_location=self.device))
        else:
            warnings.warn(
                f"Predictor weights not found: {net_path}. "
                "Using a randomly initialized Net until the predictor is trained."
            )
        self.net.eval()

        # mean/std from train data
        if norm_path.exists():
            norm_info = torch.load(norm_path)
            self.mean = norm_info["mean"].to(self.device)
            self.std = norm_info["std"].to(self.device)
        else:
            warnings.warn(
                f"Normalization stats not found: {norm_path}. "
                "Falling back to mean=0, std=1."
            )
            self.mean = torch.zeros(self.input_num, device=self.device)
            self.std = torch.ones(self.input_num, device=self.device)
        self.eps = 1e-8

        # Per-layer buffers, each with its own CUDA graph.
        self.layer_buffers = []
        self.layer_graphs = []

        for layer_idx in range(num_layers):
            layer_buffer = {
                'x': torch.zeros((self.num_reqs, self.q_head, self.input_num), device=self.device, dtype=torch.float32),
                'mean_key': torch.zeros((self.num_reqs, q_head, 1, self.head_dim), device=self.device, dtype=self.dtype),
                'pre_q': torch.zeros((self.num_reqs, q_head, 1, self.head_dim), device=self.device, dtype=self.dtype)
            }

            layer_buffer['x'][:, :, 0] = layer_idx
            layer_buffer['x'][:, :, 1] = torch.arange(self.q_head, device=self.device).view(1, self.q_head)

            self.layer_buffers.append(layer_buffer)
            self.layer_graphs.append(torch.cuda.CUDAGraph())

        # Buffers shared across all layers.
        self.kv_last_page_len_local = kv_last_page_len_local
        self.curr_q_buf = torch.zeros((num_reqs, q_head, 1, head_dim), device=self.device, dtype=self.dtype)
        self.lse_sink_buf = lse_sink
        self.o_sink_buf = o_sink
        self.lse_local_buf = lse_local
        self.o_local_buf = o_local
        self.gpu_output = gpu_output
        self.gpu_lse = gpu_lse


        self.static_input = torch.zeros((self.num_reqs, self.q_head, self.input_num), device=self.device)
        self.static_output = torch.zeros((self.output_num, self.num_reqs, self.q_head), device=self.device)

        # Capture one CUDA graph per layer.
        self._capture_all_graphs()


    @torch.compile(mode="default")
    def compile_forward_for_layer(self, buffer):

        q = self.curr_q_buf # [b, h, 1, D]
        q_norm = torch.norm(q, dim=-1, dtype=torch.float32).squeeze(-1) + self.eps # [b, h]
        w = torch.matmul(q, buffer['mean_key'].transpose(-1, -2)).float().view(-1, self.q_head) * self.scaling  # [b, h]
        m1 = w / q_norm # [b, h]
        m2 = buffer['x'][:, :, 25] # [b, h]
        lse_cpu = torch.log(buffer['x'][:, :, 2] + self.eps) + q_norm * m1 + 0.5 * (q_norm ** 2) * m2
        cosine_q = F.cosine_similarity(buffer['pre_q'], q, dim=-1).view(-1, self.q_head) # [b, h]


        curr_o_stream_norm_max = torch.amax(torch.norm(self.gpu_output, dim=-1, dtype=torch.float32), dim=-1, keepdim=True).expand(-1, self.q_head)
        x = [q_norm, self.lse_sink_buf * 0.69314718056, lse_cpu, self.lse_local_buf * 0.69314718056, torch.norm(self.o_sink_buf, dim=-1, dtype=torch.float32), torch.norm(self.o_local_buf, dim=-1, dtype=torch.float32), m1, curr_o_stream_norm_max, cosine_q]
        buffer['x'][:, :, 28:37].copy_(torch.stack(x, dim=-1), non_blocking=True)
        l_gpu = (self.kv_last_page_len_local + self.my_config.sink_size).unsqueeze(1).expand(-1, self.q_head)
        buffer['x'][:, :, 3] = l_gpu / (buffer['x'][:, :, 2] + l_gpu)

        self.static_input.copy_(torch.sign(buffer['x']) * torch.log1p(torch.abs(buffer['x'])))
        self.static_input.copy_((self.static_input - self.mean) / self.std, non_blocking=True)
        self.static_output.copy_(self.net(self.static_input).permute(2, 0, 1))
        self.static_output[0:2] = self.static_output[0:2].exp()
        self.static_output[2] = self.static_output[2].sigmoid()


    def predict(self, layer_idx, curr_reqs, query):
        self.curr_q_buf[:curr_reqs].copy_(query, non_blocking=True)
        self.layer_graphs[layer_idx].replay()

    def _capture_all_graphs(self):
        with torch.no_grad():
            for layer_idx in range(self.num_layers):
                buffer = self.layer_buffers[layer_idx]
                for _ in range(3):
                    self.compile_forward_for_layer(buffer)
                torch.cuda.synchronize()

                with torch.cuda.graph(self.layer_graphs[layer_idx]):
                    self.compile_forward_for_layer(buffer)


    def moments(self, x):
        m1 = torch.mean(x, dim=-1, keepdim=True)
        m2 = torch.var(x, dim=-1, keepdim=True, unbiased=False)
        m3 = torch.mean((x - m1)**3, dim=-1, keepdim=True)
        m4 = torch.mean((x - m1)**4, dim=-1, keepdim=True)
        return m1.squeeze(-1), m2.squeeze(-1), m3.squeeze(-1), m4.squeeze(-1)


    def calc_num_p_meta(
        self,
        qk: torch.Tensor,               # [kv_head, head_groups, 1, L]
        attn: torch.Tensor,             # [kv_head, head_groups, 1, L]
        idx: torch.Tensor,              # [kv_head, head_groups, block_num]
        value: torch.Tensor,            # [kv_head, head_groups, L, D]
        o: torch.Tensor,                # [kv_head, head_groups, 1, D]
        start_idx,
        end_idx,
        blk=16,
        v_err=0.1,
    ):
        H, G, L, D = value.size()
        m_tmp = torch.amax(qk, dim=-1, keepdim=True) # [H, G, 1, 1]
        qk_exp = torch.exp(qk - m_tmp).view(H, G, L, 1) # [H, G, L, 1]
        o_tmp = attn.view(H, G, L, 1).to(value.dtype) * value # [H, G, L, D]

        o_curr = torch.sum(o_tmp[:, :, :start_idx, :], dim=-2, keepdim=True) + torch.sum(o_tmp[:, :, end_idx:, :], dim=-2, keepdim=True) # [H, G, 1, D]
        exp_curr = torch.sum(qk_exp[:, :, :start_idx, :], dim=-2, keepdim=True) + torch.sum(qk_exp[:, :, end_idx:, :], dim=-2, keepdim=True)    # [H, G, 1, 1]

        o_block = o_tmp[:, :, start_idx:end_idx, :].reshape(H, G, -1, blk, D).sum(dim=-2) # [H, G, block_num, D]
        exp_block = qk_exp[:, :, start_idx:end_idx, :].reshape(H, G, -1, blk, 1).sum(dim=-2) # [H, G, block_num, 1]

        sorted_o_block = torch.gather(o_block, dim=-2, index=idx.unsqueeze(-1).expand(-1, -1, -1, D)) # [H, G, block_num, D]
        sorted_exp_block = torch.gather(exp_block, dim=-2, index=idx.unsqueeze(-1)) # [H, G, block_num, 1]

        o_block = torch.cumsum(sorted_o_block, dim=-2) + o_curr # [H, G, block_num, D]
        exp_block = torch.cumsum(sorted_exp_block, dim=-2) + exp_curr # [H, G, block_num, 1]

        total_exp = torch.sum(qk_exp, dim=-2, keepdim=True) # [H, G, 1, 1]
        o_max = torch.amax(torch.norm(o, dim=-1), dim=[0, 1], keepdim=True) # [1, 1, 1]
        err = torch.norm(o_block * total_exp.to(o_block.dtype) / exp_block.to(o_block.dtype) - o, dim=-1, dtype=torch.float32) / o_max # [H, G, block_num]

        mask = (err <= v_err) # [H, G, block_num]
        block_num = mask.int().argmax(dim=-1) + 1 # [H, G]

        return block_num

    def update_features(self, query, key, value, start, end, req_id, layer_idx, metadata):
        buffer = self.layer_buffers[layer_idx]

        pre_q = query[0, :, -1:, :].view(self.kv_head, self.head_groups, 1, self.head_dim) # [kv_head, head_groups, 1, D]
        key_t = key[0].unsqueeze(1).expand(-1, self.head_groups, -1, -1) # [kv_head, head_groups, L, D]
        value_t = value[0].unsqueeze(1).expand(-1, self.head_groups, -1, -1) # [kv_head, head_groups, L, D]


        key_sink = key_t[:, :, :start, :] # [kv_head, head_groups, L_sink, D]
        value_sink = value_t[:, :, :start, :] # [kv_head, head_groups, L_sink, D]
        key_cpu = key_t[:, :, start:end, :] # [kv_head, head_groups, L_cpu, D]
        value_cpu = value_t[:, :, start:end, :] # [kv_head, head_groups, L_cpu, D]
        value_local = value_t[:, :, end:, :] # [kv_head, head_groups, L_local, D]


        k_sink_norm = torch.norm(key_sink[:, :, 0, :], dim=-1, dtype=torch.float32) # [kv_head, head_groups]
        v_sink_norm = torch.norm(value_sink[:, :, 0, :], dim=-1, dtype=torch.float32) # [kv_head, head_groups]
        k_mean_norm = torch.norm(key_cpu.mean(dim=-2), dim=-1, dtype=torch.float32) # [kv_head, head_groups]
        v_mean_norm = torch.norm(value_cpu.mean(dim=-2), dim=-1, dtype=torch.float32) # [kv_head, head_groups]
        k_norm_m = self.moments(torch.norm(key_cpu, dim=-1, dtype=torch.float32)) # ([kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups])
        v_norm_m = self.moments(torch.norm(value_cpu, dim=-1, dtype=torch.float32)) # ([kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups])

        pre_q_norm = pre_q.norm(dim=-1, dtype=torch.float32) # [kv_head, head_groups, 1]
        pre_qk = torch.matmul(pre_q, key_t.transpose(-1, -2)).float() * self.scaling # [kv_head, head_groups, 1, L]
        pre_w = torch.nn.functional.softmax(pre_qk, dim=-1, dtype=torch.float32) # [kv_head, head_groups, 1, L]
        pre_o = torch.matmul(pre_w.to(value_t.dtype), value_t) # [kv_head, head_groups, 1, D]

        pre_lse_sink = torch.logsumexp(pre_qk[:, :, 0, :start], dim=-1) # [kv_head, head_groups]
        pre_w_sink = torch.nn.functional.softmax(pre_qk[:, :, :, :start], dim=-1, dtype=torch.float32) # [kv_head, head_groups, 1, sink_size]
        pre_o_sink = torch.matmul(pre_w_sink.to(value_sink.dtype), value_sink) # [kv_head, head_groups, 1, D]
        pre_o_sink_norm = torch.norm(pre_o_sink, dim=-1).view(self.kv_head, self.head_groups) # [kv_head, head_groups]

        pre_lse_cpu = torch.logsumexp(pre_qk[:, :, 0, start:end], dim=-1) # [kv_head, head_groups]
        pre_w_cpu = torch.nn.functional.softmax(pre_qk[:, :, :, start:end], dim=-1, dtype=torch.float32) # [kv_head, head_groups, l_cpu]
        pre_o_cpu = torch.matmul(pre_w_cpu.to(value_cpu.dtype), value_cpu) # [kv_head, head_groups, 1, D]
        pre_o_cpu_norm = torch.norm(pre_o_cpu, dim=-1).view(self.kv_head, self.head_groups) # [kv_head, head_groups]

        pre_lse_local = torch.logsumexp(pre_qk[:, :, 0, end:], dim=-1) # [kv_head, head_groups]
        pre_w_local = torch.nn.functional.softmax(pre_qk[:, :, :, end:], dim=-1, dtype=torch.float32) # [kv_head, head_groups, l_local]
        pre_o_local = torch.matmul(pre_w_local.to(value_local.dtype), value_local) # [kv_head, head_groups, 1, D]
        pre_o_local_norm = torch.norm(pre_o_local, dim=-1).view(self.kv_head, self.head_groups) # [kv_head, head_groups]

        m_tmp = torch.maximum(pre_lse_sink, pre_lse_local) # [kv_head, head_groups]
        pre_exp_sink  = torch.exp(pre_lse_sink - m_tmp).view(self.kv_head, self.head_groups, 1, 1) # [kv_head, head_groups, 1, 1]
        pre_exp_local = torch.exp(pre_lse_local - m_tmp).view(self.kv_head, self.head_groups, 1, 1) # [kv_head, head_groups, 1, 1]
        pre_o_stream = (pre_o_sink * pre_exp_sink + pre_o_local * pre_exp_local) / (pre_exp_sink + pre_exp_local) # [kv_head, head_groups, 1, D]
        pre_o_stream_norm = torch.norm(pre_o_stream, dim=-1).view(self.kv_head, self.head_groups) # [kv_head, head_groups]
        pre_o_stream_norm_max = pre_o_stream_norm.max().expand(self.q_head).view(self.kv_head, self.head_groups) # [kv_head, head_groups]

        pre_qk_norm = pre_qk[:, :, 0, start:end] / pre_q_norm # [kv_head, head_groups, l_cpu]
        pre_m = self.moments(pre_qk_norm) # ([kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups], [kv_head, head_groups])

        l_cpu = end - start

        # pre_y lands in the net's fixed-width block-size feature slots, so
        # blk_list needs exactly one entry per trained slot. Anything else used
        # to broadcast silently (1 entry) or fail with an opaque shape error
        # deep inside calc_num_p_meta.
        if len(self.my_config.blk_list) != self.input_num - X_PRE_BLK:
            raise ValueError(
                f"the predictor net was trained with blk_list == [16, 32, 64, 128] "
                f"({self.input_num - X_PRE_BLK} block-size features), but blk_list has "
                f"{len(self.my_config.blk_list)} entries "
                f"({self.my_config.blk_list.tolist()})"
            )

        pre_y = []
        for blk in self.my_config.blk_list.tolist():
            # pre_y must stay in blk_list order, so index the dict instead of
            # iterating it: a mismatched dict is a KeyError, never a silent
            # reordering of the feature slots.
            key1, key2 = metadata[blk]
            pre_meta_qk = score_blocks(pre_q, key1, key2, self.my_config.metadata_method) # [kv_head, head_groups, block_num]
            pre_meta_idx = torch.sort(pre_meta_qk, dim=-1, descending=True)[1] # [kv_head, head_groups, block_num]

            pre_va = self.calc_num_p_meta(
                pre_qk,
                pre_w, # [H, 1, Length]
                pre_meta_idx,   # [kv_head, head_groups, block_num]
                value_t, # [H, Length, D]
                pre_o,  # [H, 1, D]
                start,
                end,
                blk,
                self.my_config.rel_error
            ) # [kv_head, head_groups, block_num]
            pre_y.append(pre_va * blk / l_cpu)

        append_x = [k_sink_norm, v_sink_norm, k_mean_norm, v_mean_norm] + list(k_norm_m) + list(v_norm_m) + [pre_q_norm.view(self.kv_head, self.head_groups), pre_lse_sink, pre_lse_local, pre_lse_cpu, pre_o_sink_norm, pre_o_local_norm, pre_o_cpu_norm, pre_o_stream_norm_max] + list(pre_m)
        buffer['x'][req_id, :, 2] = l_cpu
        buffer['x'][req_id, :, 4:28].copy_(torch.stack(append_x, dim=-1).view(self.q_head, -1), non_blocking=True)
        buffer['x'][req_id, :, X_PRE_BLK:].copy_(torch.stack(pre_y, dim=-1).view(self.q_head, -1), non_blocking=True)

        buffer['mean_key'][req_id].copy_(key_cpu.mean(dim=-2).view(self.q_head, 1, self.head_dim), non_blocking=True)
        buffer['pre_q'][req_id].copy_(pre_q.view(self.q_head, 1, self.head_dim), non_blocking=True)
