"""Convert a Beat This! checkpoint to a Core ML model: input spect (1, 1500, 128) log-mel, outputs beat/downbeat logits (1, 1500)."""
import sys, torch, numpy as np, coremltools as ct
from beat_this.inference import load_model
from rotary_embedding_torch import RotaryEmbedding


def _rotate(self, t, seq_dim=None, offset=0, scale=None, inverse=False):
    # Core ML cannot trace the library's length-dependent position code: the shapes are fixed here, so the
    # cos/sin tables become constants
    n = int(t.shape[-2])
    # same table as RotaryEmbedding.forward ("lang" freqs, each repeated for its pair), built without touching the
    # module's cache buffers (a buffer write would make Core ML treat the model as stateful)
    # (filled by an eager run before export, so export sees ready-made constants)
    if not hasattr(self, f"amb_cos_{n}"):
        f = np.outer(np.arange(n, dtype=np.float64), self.freqs.detach().double().numpy()).repeat(2, axis=-1)
        self.register_buffer(f"amb_cos_{n}", torch.tensor(np.cos(f), dtype=torch.float32), persistent=False)
        self.register_buffer(f"amb_sin_{n}", torch.tensor(np.sin(f), dtype=torch.float32), persistent=False)
    cos, sin = getattr(self, f"amb_cos_{n}"), getattr(self, f"amb_sin_{n}")
    rd = cos.shape[-1]
    tm, tr = t[..., :rd], t[..., rd:]
    x = tm.unflatten(-1, (rd // 2, 2))
    rh = torch.stack((-x[..., 1], x[..., 0]), -1).flatten(-2)
    out = tm * cos + rh * sin
    return torch.cat([out, tr], -1) if t.shape[-1] > rd else out


RotaryEmbedding.rotate_queries_or_keys = _rotate

name, out = sys.argv[1], sys.argv[2]
model = load_model(name, device="cpu").eval()


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, spect):
        # SumHead without its autocast switch (export cannot trace it): beat = beat + downbeat logits
        h = self.m.transformer_blocks(self.m.frontend(spect))
        bd = self.m.task_heads.beat_downbeat_lin(h)
        return bd[..., 0] + bd[..., 1], bd[..., 1]


w = Wrap(model).eval()
x = torch.randn(1, 1500, 128)
with torch.no_grad():
    w(x)                # eager pass: fills the rotary tables for every sequence length the model uses
with torch.no_grad():   # torch.export keeps every shape static (jit.trace turns einops' shape arithmetic into tensors)
    exported = torch.export.export(w, (x,)).run_decompositions({})
for node in list(exported.graph.nodes):   # aten.alias (from the head's slicing) is a no-op that Core ML does not know
    if node.op == "call_function" and "alias" in str(node.target):
        node.replace_all_uses_with(node.args[0]); exported.graph.erase_node(node)
exported.graph.lint()
ml = ct.convert(exported, outputs=[ct.TensorType(name="beat"), ct.TensorType(name="downbeat")],
                minimum_deployment_target=ct.target.iOS16, compute_precision=ct.precision.FLOAT16, convert_to="mlprogram")
ml.short_description = f"Beat This! {name} (CPJKU, MIT): 30 s log-mel chunk -> beat/downbeat logits at 50 fps"
ml.save(out)
print("saved", out)
