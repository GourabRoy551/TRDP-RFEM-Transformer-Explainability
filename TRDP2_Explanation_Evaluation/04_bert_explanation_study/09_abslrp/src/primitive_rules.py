"""Independent functional absLRP primitives. No third-party imports or copied modules."""
import torch
import torch.nn.functional as F

EPS = 1e-9


def normalize_sum(relevance):
    axes = tuple(range(1, relevance.ndim))
    return relevance / (relevance.abs().sum(dim=axes, keepdim=True) + EPS)


def linear(x, weight, bias):
    return F.linear(x, weight, bias)


def layer_norm(x, weight, bias, eps):
    mean = x.mean(dim=-1, keepdim=True).detach()
    variance = x.var(dim=-1, keepdim=True, unbiased=False).detach()
    return (x - mean) / torch.sqrt(variance + eps) * weight + bias


def softmax_attention(x):
    exponent = (x - x.amax(dim=-1, keepdim=True).detach()).exp()
    return exponent / exponent.sum(dim=-1, keepdim=True).detach()


def qk_multiply(q, k):
    return torch.matmul(q, k.transpose(-1, -2))


def attention_v_multiply(probabilities, value):
    return torch.matmul(probabilities, value)


def residual_addition(*inputs):
    result = inputs[0]
    for value in inputs[1:]:
        result = result + value
    return result


def propagate(operation, inputs, relevance, parameters=(), constants=()):
    """Local rule, with independent original/absolute forwards and per-input L1 scaling.

    `parameters` holds weight/bias tensors; `constants` holds e.g. LayerNorm eps.
    Detached local leaves prevent propagation through a neighbouring operation.
    Return raw tensors too, for unnormalised branch-mass diagnostics.
    """
    with torch.enable_grad():
        leaves = tuple(value.detach().requires_grad_(True) for value in inputs)
        params = tuple(None if p is None else p.detach() for p in parameters)
        original = operation(*leaves, *params, *constants)
        absolute = operation(*(value.abs() for value in leaves),
                             *(None if p is None else p.abs() for p in params), *constants)
        scaling = relevance.detach() / (original.detach().abs() + EPS)
        gradients = torch.autograd.grad(original + absolute, leaves, grad_outputs=scaling)
        raw = tuple((value * grad).detach() for value, grad in zip(leaves, gradients))
    return tuple(normalize_sum(value) for value in raw), raw
