"""
Simplified SpikeLLM model recreation
Quantize with spiking neurons, and give extra spiking steps only to
salient channels (found by OBSpiking) so they are encoded better.


"""



import torch
torch.manual_seed(0)


# ---------- 1. Neurons ----------

def if_neuron(z, T, vth):
    # Plain Integrate-and-Fire: T binary steps, soft reset (paper Eq. 1-3).
    v, spikes = torch.full_like(z, 0.5 * vth), []

    for _ in range(T):
        v = v + z / T
        s = (v >= vth).float()
        v = v- s * vth
        spikes.append(s)


    return torch.stack(spikes)

# ---Recreated Neurons---
def gif_neuron(z, steps, L, zmax):
    # Generalized IF neuron: each step fires one of L levels instead of 0/1.
    # steps are spiking steps per channel. more steps = finer result (steps * L levels).
    steps = steps.clamp(min=1)
    delta = zmax / (steps * L) # size of one level
    v = 0.5 * delta # start at half a level -> rounding
    out = torch.zeros_like(z)
    for t in range(int(steps.max())):
        active = (t < steps).float()
        v = v + active * z / steps # charge membrane
        k = torch.clamp(torch.floor(v/ delta), 0, L) * active   # multi-level spike
        v = v - k * delta # soft reset keeps the remainder
        out = out + k * delta # decode spikes back to a value
    return out


def spike_quant(x, bits, salient=None, T_sal=2):
    # Quantizer made of GIF neurons. Salient channels get T_sal steps, the rest get 1.
    L = 2 ** bits - 1
    xmin = x.min(-1, keepdim=True).values
    z = x - xmin # shift so values are >= 0
    zmax = z.max(-1, keepdim=True).values.clamp(min=1e-8)
    steps = torch.ones(x.shape[-1])
    if salient is not None:
        steps[salient] = T_sal
    return gif_neuron(z, steps, L, zmax) + xmin


# ---OBSpiking---

def activation_saliency(X, W):
    # First-order saliency X * (W^T W X), averaged per channel (paper Eq. 9).
    G = (X @ W.T) @ W
    return (X * G).abs().mean(0)


def weight_saliency(X, W, damp=0.01):
    # Second-order saliency W^2 / [H^-1]_i^2 with H = 2X^T, averaged per input channel
    H = 2 * X.T @ X
    H = H + damp * H.diag().mean() * torch.eye(H.shape[0])
    hinv = torch.linalg.inv(H).diag()
    return ((W ** 2) / (hinv ** 2)).mean(0)


def top_mask(score, frac):
    # Boolean mask for the top `frac` of channels by score.
    k = max(1, int(frac * score.numel()))
    m = torch.zeros_like(score, dtype=torch.bool)
    m[score.topk(k).indices] = True
    return m


# --- Example ---
def rel_err(Y, Yq):
    return ((Y - Yq).norm() / Y.norm()).item()


if __name__ == "__main__":
    # Bit-length example from the paper (Sec 4.1): T=32 levels
    print("IF neuron: 32 bits | GIF (L=16, 2 steps): 8 bits | plain 5-bit quantizer: 5 bits\n")

    # Testing example layer
    tokens, d_in, d_out = 512, 256, 256
    X = torch.randn(tokens, d_in) * torch.exp(0.8 * torch.randn(d_in))
    W = torch.randn(d_out, d_in) / d_in ** 0.5 * torch.exp(torch.randn(d_in))
    Y = X @ W.T

    # Test A: 4-bit activations
    obs = top_mask(activation_saliency(X, W), 0.10)
    rnd = top_mask(torch.rand(d_in), 0.10)
    Wq = spike_quant(W, 4)
    print("Output error (lower = better)")
    print(f"  plain quantization : {rel_err(Y, spike_quant(X, 4) @ Wq.T):.4f}")
    print(f"  random 10% channels: {rel_err(Y, spike_quant(X, 4, rnd) @ Wq.T):.4f}")
    print(f"  OBSpiking 10%      : {rel_err(Y, spike_quant(X, 4, obs) @ Wq.T):.4f}\n")

    # Test B: 2-bit weights
    W2 = W.clone()
    W2[:, torch.randperm(d_in)[:6]] *= 15
    Y2 = X @ W2.T
    wobs = top_mask(weight_saliency(X, W2), 0.10)
    wrnd = top_mask(torch.rand(d_in), 0.10)
    print("output error")
    print(f"  plain quantization : {rel_err(Y2, X @ spike_quant(W2, 2).T):.4f}")
    print(f"  random 10% channels: {rel_err(Y2, X @ spike_quant(W2, 2, wrnd).T):.4f}")
    print(f"  OBSpiking 10%      : {rel_err(Y2, X @ spike_quant(W2, 2, wobs).T):.4f}")