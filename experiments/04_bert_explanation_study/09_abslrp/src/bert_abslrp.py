"""Explicit post-LN BERT inference and independent absLRP. No HF hooks or clone imports.

Weights are read from the supplied eval-mode BertForSequenceClassification.
Only batch one, absolute positions, no padding/decoder/cross attention are supported.
"""
import torch
import torch.nn.functional as F
import primitive_rules as rules


def qkv_linear(x, qw, qb, kw, kb, vw, vb):
    # One relevance boundary, like the reference's stacked qkv projection.
    return torch.stack((F.linear(x, qw, qb), F.linear(x, kw, kb), F.linear(x, vw, vb)), dim=2)


def scaled_qk(q, k, scale):
    return rules.qk_multiply(q, k) * scale


class BertAbsLRP:
    def __init__(self, model):
        self.model = model
        cfg = model.config
        if model.training:
            raise ValueError('Use model.eval() before constructing the explainer.')
        if cfg.is_decoder or getattr(cfg, 'add_cross_attention', False):
            raise ValueError('Encoder-only BERT required.')
        if getattr(cfg, 'position_embedding_type', 'absolute') != 'absolute' or cfg.hidden_act != 'gelu':
            raise ValueError('Only absolute-position, exact GELU BERT is supported.')
        self.heads = cfg.num_attention_heads
        self.dim = cfg.hidden_size // self.heads

    @staticmethod
    def _params(module):
        return module.weight.detach(), None if module.bias is None else module.bias.detach()

    def _linear(self, x, module):
        return F.linear(x, *self._params(module))

    def _ln(self, x, module):
        # True native forward; detached moments are used only by the relevance rule.
        return F.layer_norm(x, module.normalized_shape, *self._params(module), module.eps)

    def _split(self, x):
        return x.reshape(1, x.shape[1], self.heads, self.dim).transpose(1, 2)

    @staticmethod
    def _merge(x):
        return x.transpose(1, 2).contiguous().reshape(1, x.shape[2], -1)

    def forward(self, inputs, word_embeddings=None):
        """An ordinary differentiable forward, plus an operation tape for local LRP.

        Native LN/softmax derivatives are preserved here for true Gradient x Input.
        Run under no_grad for relevance tapes, which need only forward values.
        """
        ids = inputs['input_ids']
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError('Explanation batch size must be one.')
        if ids.shape[1] > self.model.config.max_position_embeddings:
            raise ValueError('Text exceeds position limit; do not truncate.')
        if 'attention_mask' in inputs and not bool(inputs['attention_mask'].eq(1).all()):
            raise ValueError('Padding and masked attention are not supported.')
        if any(m.training for m in self.model.modules()):
            raise ValueError('All modules must remain in eval mode.')
        emb = self.model.bert.embeddings
        t = F.embedding(ids, emb.word_embeddings.weight.detach()) if word_embeddings is None else word_embeddings
        positions = inputs.get('position_ids', torch.arange(ids.shape[1], device=ids.device).unsqueeze(0))
        segments = inputs.get('token_type_ids', torch.zeros_like(ids))
        p = F.embedding(positions, emb.position_embeddings.weight.detach())
        s = F.embedding(segments, emb.token_type_embeddings.weight.detach())
        added = (t + s) + p
        h = self._ln(added, emb.LayerNorm)
        tape = dict(t=t, p=p, s=s, embedding_sum=added, hidden=[h], layers=[])
        for layer in self.model.bert.encoder.layer:
            attn = layer.attention.self
            qw, qb = self._params(attn.query)
            kw, kb = self._params(attn.key)
            vw, vb = self._params(attn.value)
            qkv = qkv_linear(h, qw, qb, kw, kb, vw, vb)
            q, k, v = [self._split(qkv[:, :, i]) for i in range(3)]
            logits = scaled_qk(q, k, self.dim ** -0.5)
            probabilities = logits.softmax(dim=-1)
            context = probabilities @ v
            merged = self._merge(context)
            a = self._linear(merged, layer.attention.output.dense)
            sum1 = a + h
            u = self._ln(sum1, layer.attention.output.LayerNorm)
            ff1 = self._linear(u, layer.intermediate.dense)
            activated = F.gelu(ff1)
            f = self._linear(activated, layer.output.dense)
            sum2 = f + u
            out = self._ln(sum2, layer.output.LayerNorm)
            tape['layers'].append(dict(h=h, qkv=qkv, q=q, k=k, v=v, logits=logits,
                                       probabilities=probabilities, context=context, merged=merged,
                                       a=a, sum1=sum1, u=u, ff1=ff1, activated=activated, f=f, sum2=sum2))
            h = out
            tape['hidden'].append(h)
        cls = h[:, 0]
        pool_linear = self._linear(cls, self.model.bert.pooler.dense)
        pooled = pool_linear.tanh()
        output = self._linear(pooled, self.model.classifier)
        tape.update(cls=cls, pool_linear=pool_linear, pooled=pooled, logits=output)
        return output, tape

    def explain_seed(self, tape, seed, check_stop=None):
        audits = []

        def prop(name, op, xs, relevance, params=(), constants=()):
            normalized, raw = rules.propagate(op, xs, relevance, params, constants)
            for i, (r, unscaled) in enumerate(zip(normalized, raw)):
                mass = float(unscaled.abs().sum())
                audits.append(dict(operation=name, input=i, raw_mass=mass,
                                   normalized_mass=float(r.abs().sum()), finite=bool(torch.isfinite(r).all())))
            return normalized, raw

        def lin(name, x, relevance, module):
            return prop(name, rules.linear, (x,), relevance, self._params(module))[0][0]

        def ln(name, x, relevance, module):
            return prop(name, rules.layer_norm, (x,), relevance, self._params(module), (module.eps,))[0][0]

        r = lin('classifier', tape['pooled'], seed, self.model.classifier)
        r = prop('tanh', torch.tanh, (tape['pool_linear'],), r)[0][0]
        r = lin('pooler', tape['cls'], r, self.model.bert.pooler.dense)
        hidden_r = torch.zeros_like(tape['hidden'][-1])
        hidden_r[:, 0] = r
        n_layers = len(tape['layers'])
        hidden = [None] * (n_layers + 1)
        attention_branches, ffn_branches = [None] * n_layers, [None] * n_layers
        probability_branch, value_branch = [None] * n_layers, [None] * n_layers
        q_heads, k_heads, v_heads = [None]*n_layers, [None]*n_layers, [None]*n_layers
        for i in reversed(range(n_layers)):
            if check_stop: check_stop()
            c = tape['layers'][i]
            layer = self.model.bert.encoder.layer[i]
            name = f'layer{i+1}'
            hidden[i+1] = hidden_r
            r = ln(name+'.ln2', c['sum2'], hidden_r, layer.output.LayerNorm)
            (rf, ru), raw = prop(name+'.residual_ffn', rules.residual_addition, (c['f'],c['u']), r)
            ffn_branches[i] = torch.stack(raw,dim=1)
            rf = lin(name+'.ffn_out', c['activated'], rf, layer.output.dense)
            rf = prop(name+'.gelu', F.gelu, (c['ff1'],), rf)[0][0]
            rf = lin(name+'.ffn_in', c['u'], rf, layer.intermediate.dense)
            ru = ru + rf
            r = ln(name+'.ln1', c['sum1'], ru, layer.attention.output.LayerNorm)
            (ra, rh), raw = prop(name+'.residual_attention', rules.residual_addition, (c['a'],c['h']), r)
            attention_branches[i] = torch.stack(raw,dim=1)
            r = lin(name+'.attention_out', c['merged'], ra, layer.attention.output.dense)
            r = self._split(r)
            (rp, rv), raw = prop(name+'.attention_v', rules.attention_v_multiply, (c['probabilities'],c['v']), r)
            probability_branch[i], value_branch[i] = raw
            rp = prop(name+'.softmax', rules.softmax_attention, (c['logits'],), rp)[0][0]
            (rq,rk), _ = prop(name+'.qk', scaled_qk, (c['q'],c['k']), rp, constants=(self.dim**-0.5,))
            q_heads[i], k_heads[i], v_heads[i] = rq, rk, rv
            # Stack branches BEFORE the one qkv projection rule, as in the ViT reference.
            stacked = torch.stack([self._merge(rr) for rr in (rq,rk,rv)],dim=2)
            params = sum((self._params(m) for m in (layer.attention.self.query,
                                                  layer.attention.self.key, layer.attention.self.value)), ())
            r = prop(name+'.qkv', qkv_linear, (c['h'],), stacked, params)[0][0]
            hidden_r = rh + r
        hidden[0] = hidden_r
        r = ln('embedding.ln', tape['embedding_sum'], hidden_r, self.model.bert.embeddings.LayerNorm)
        (rt,rs,rp), embedding_raw = prop('embedding.add',rules.residual_addition,(tape['t'],tape['s'],tape['p']),r)
        tensors = dict(hidden=torch.stack(hidden), word=rt, position=rp, segment=rs,
                       embedding_raw=torch.stack(embedding_raw,dim=1),
                       residual_attention_raw=torch.stack(attention_branches),
                       residual_ffn_raw=torch.stack(ffn_branches),
                       probability_raw=torch.stack(probability_branch), value_raw=torch.stack(value_branch),
                       q=torch.stack(q_heads), k=torch.stack(k_heads), v=torch.stack(v_heads))
        return tensors, audits

    def gradient_x_input(self, inputs, target):
        t = F.embedding(inputs['input_ids'], self.model.bert.embeddings.word_embeddings.weight.detach())
        t = t.detach().requires_grad_(True)
        with torch.enable_grad():
            logits, _ = self.forward(inputs, word_embeddings=t)
            gradient = torch.autograd.grad(logits[0,target], t)[0]
        return (t*gradient).detach().sum(-1)[0]

    def explain(self, inputs, target=None, check_stop=None):
        with torch.no_grad():
            logits, tape = self.forward(inputs)
        target = int(logits[0].argmax()) if target is None else int(target)
        if not 0 <= target < logits.shape[-1]:
            raise ValueError('Invalid target class')
        onehot = F.one_hot(torch.tensor([target],device=logits.device),logits.shape[-1]).to(logits.dtype)
        pos, audit_pos = self.explain_seed(tape,rules.normalize_sum(onehot),check_stop)
        neg, audit_neg = self.explain_seed(tape,rules.normalize_sum(1-onehot),check_stop)
        contrast = {key:pos[key]-neg[key] for key in pos}
        scores = dict(abslrp=contrast['word'].sum(-1)[0], abslrp_target=pos['word'].sum(-1)[0],
                      grad_x_input=self.gradient_x_input(inputs,target))
        return dict(logits=logits,target=target,scores=scores,
                    relevance=dict(contrast=contrast,target=pos,others=neg),
                    attentions=torch.stack([c['probabilities'] for c in tape['layers']]),
                    audits=dict(target=audit_pos,others=audit_neg))
