"""Regression tests proving fixes for audit bugs B1-B20 (v0.2.0 baseline)."""

import importlib
import inspect
import json
import re
import sys
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import stackkernels
from stackkernels._core.activation import elementwise as core_elementwise
from stackkernels._core.activation import glu as core_glu
from stackkernels._core.attention import decode as core_decode
from stackkernels._core.attention import flash_bwd as core_flash_bwd
from stackkernels._core.attention import flash_fwd as core_flash_fwd
from stackkernels._core.loss import cross_entropy as core_ce
from stackkernels._core.loss import fused_linear_ce as core_flce
from stackkernels._core.norm import fused_add_norm as core_fused_add_norm
from stackkernels._core.norm import layer_norm as core_layer_norm
from stackkernels._core.norm import rms_norm as core_rms_norm
from stackkernels._core.positional import rope as core_rope
from stackkernels._opt import cache as opt_cache
opt_pick = importlib.import_module("stackkernels._opt.pick")
opt_tune = importlib.import_module("stackkernels._opt.tune")
from stackkernels._opt.occupancy import ProbeResult
from stackkernels._opt.profile import bench as opt_bench
from stackkernels._opt.profile.cost_model import rms_norm_bytes_moved
from stackkernels.cli import main as cli_main
from stackkernels.torch import _dispatch
from stackkernels.torch import activation as torch_activation
from stackkernels.torch import attention as torch_attention
torch_dropout = importlib.import_module("stackkernels.torch.dropout")
from stackkernels.torch import embedding as torch_embedding
from stackkernels.torch import loss as torch_loss
from stackkernels.torch import norm as torch_norm
from tests.fixtures.profiles import A100_PROFILE, T4_PROFILE

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Phase 1: B1-B5, hot-path caching, and CLI bench
# ---------------------------------------------------------------------------


def test_b1_tune_raises_not_implemented_for_unsupported_op(tmp_path):
    """B1: GPU tune() raises NotImplementedError instead of silently benchmarking rms_norm."""
    cache = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False, load_user=False)
    with patch.object(opt_tune, "is_gpu_available", return_value=True):
        with pytest.raises(NotImplementedError, match="Tuning not yet supported for layer_norm"):
            opt_tune.tune(
                "layer_norm",
                shape=(4, 128),
                dtype="float16",
                profile=T4_PROFILE,
                cache=cache,
                write_to_disk=False,
            )


def test_b1_b3_b4_tune_dispatches_op_passes_cfg_probes_real_kernel_and_computes_bytes(tmp_path):
    """B1/B3/B4: tune() dispatches real op with candidate cfg, passes real kernel to probe(),
    records None (not fake 32/0/4) when probe returns None, and computes op-specific bytes.
    """
    cache = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False, load_user=False)
    seen_dropout_cfgs = []
    seen_probe_calls = []

    def fake_dropout_fwd(x, p=0.5, seed=0, config=None):
        seen_dropout_cfgs.append(dict(config or {}))
        return x

    def fake_bench_fn(fn, *args, warmup=20, iters=50, l2_flush=True, device=None, **kwargs):
        fn()
        assert device == "cuda"
        return opt_bench.BenchResult(mean_ms=0.5, median_ms=0.5, min_ms=0.4, max_ms=0.6, std_ms=0.05)

    def fake_probe(kernel, args=None, kwargs=None, profile=None, num_warps=4):
        seen_probe_calls.append((kernel, args, kwargs))
        return None  # simulate unavailable compiler probe

    orig_empty_like = torch.empty_like

    def fake_randn(shape, dtype=None, device=None):
        return torch.zeros(shape, dtype=dtype, device="cpu")

    def fake_empty_like(t):
        return orig_empty_like(t)

    cands = [
        {"BLOCK_SIZE": 256, "num_warps": 2, "num_stages": 1},
        {"BLOCK_SIZE": 512, "num_warps": 4, "num_stages": 1},
    ]

    with (
        patch.object(opt_tune, "is_gpu_available", return_value=True),
        patch.object(opt_bench, "bench_fn", side_effect=fake_bench_fn),
        patch.object(opt_tune, "probe", side_effect=fake_probe),
        patch.object(torch, "randn", side_effect=fake_randn),
        patch.object(torch, "empty_like", side_effect=fake_empty_like),
        patch("stackkernels._core.dropout.dropout.dropout_fwd", side_effect=fake_dropout_fwd),
        patch("stackkernels.torch.norm.rms_norm", side_effect=AssertionError("must not call rms_norm")),
    ):
        opt_tune.tune(
            "dropout",
            shape=(4, 256),
            dtype="float16",
            candidate_configs=cands,
            profile=T4_PROFILE,
            cache=cache,
            write_to_disk=False,
        )

    assert seen_dropout_cfgs == cands
    assert len(seen_probe_calls) == 2
    assert seen_probe_calls[0][0] is not None
    assert "grid" in seen_probe_calls[0][2]

    meta = cache.get_metadata(
        op="dropout",
        arch=T4_PROFILE.fingerprint(),
        dtype="float16",
        bucket=(4, 256),
    )
    assert meta is not None
    # B3: honest None instead of fake 32, 0, 4
    assert meta["n_regs"] is None
    assert meta["n_spills"] is None
    assert meta["programs_per_sm"] is None
    # B4: dropout bytes moved = 2 * 4 * 256 * 2 = 4096 bytes over 0.5 ms = 0.008192 GB/s
    expected_gbps = round(4096 / (0.5 * 1e6), 2)
    assert meta["achieved_gbps"] == expected_gbps


def test_b1_b3_b4_tune_rms_norm_respects_has_weight_and_real_probe(tmp_path):
    """B1/B3/B4: rms_norm tuning honors has_weight=False and records real probe metrics."""
    cache = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False, load_user=False)
    seen_probe_kernels = []

    def fake_rms_fwd(x, weight=None, eps=1e-6, config=None):
        assert weight is None
        return x, torch.ones((x.shape[0],), dtype=torch.float32)

    def fake_bench_fn(fn, *args, warmup=20, iters=50, l2_flush=True, device=None, **kwargs):
        fn()
        return opt_bench.BenchResult(mean_ms=1.0, median_ms=1.0, min_ms=1.0, max_ms=1.0, std_ms=0.0)

    def fake_probe(kernel, args=None, kwargs=None, profile=None, num_warps=4):
        seen_probe_kernels.append((kernel, kwargs))
        return ProbeResult(n_regs=40, n_spills=0, smem_bytes=0, programs_per_sm=8)

    orig_empty_like = torch.empty_like
    orig_empty = torch.empty

    with (
        patch.object(opt_tune, "is_gpu_available", return_value=True),
        patch.object(opt_bench, "bench_fn", side_effect=fake_bench_fn),
        patch.object(opt_tune, "probe", side_effect=fake_probe),
        patch.object(torch, "randn", side_effect=lambda shape, dtype=None, device=None: torch.zeros(shape, dtype=dtype)),
        patch.object(torch, "empty_like", side_effect=orig_empty_like),
        patch.object(torch, "empty", side_effect=lambda shape, dtype=None, device=None: orig_empty(shape, dtype=dtype)),
        patch.object(core_rms_norm, "rms_norm_fwd", side_effect=fake_rms_fwd),
    ):
        opt_tune.tune(
            "rms_norm",
            shape=(2, 64),
            dtype="float16",
            has_weight=False,
            candidate_configs=[{"BLOCK_SIZE": 64, "num_warps": 1, "num_stages": 1}],
            profile=T4_PROFILE,
            cache=cache,
            write_to_disk=False,
        )

    assert seen_probe_kernels[0][0] is core_rms_norm._rms_norm_fwd_kernel
    assert seen_probe_kernels[0][1]["SINGLE_PASS"] is True
    assert seen_probe_kernels[0][1]["HAS_WEIGHT"] is False

    meta = cache.get_metadata(
        op="rms_norm",
        arch=T4_PROFILE.fingerprint(),
        dtype="float16",
        bucket=(2, 64),
    )
    assert meta["n_regs"] == 40
    assert meta["n_spills"] == 0
    assert meta["programs_per_sm"] == 8
    expected_bytes = rms_norm_bytes_moved((2, 64), dtype="float16", mode="fwd", has_weight=False)
    assert meta["achieved_gbps"] == round(expected_bytes / (1.0 * 1e6), 2)


def test_b4_bytes_moved_by_op():
    """B4: _compute_bytes_moved handles specific ops and returns None without cost model."""
    with_w = opt_tune._compute_bytes_moved("rms_norm", (2, 16), "float16", has_weight=True)
    without_w = opt_tune._compute_bytes_moved("rms_norm", (2, 16), "float16", has_weight=False)
    assert with_w - without_w == 16 * 2
    assert opt_tune._compute_bytes_moved("dropout", (2, 16), "float16") == 2 * 32 * 2
    assert opt_tune._compute_bytes_moved("fused_dropout_add", (2, 16), "float16") == 3 * 32 * 2
    assert opt_tune._compute_bytes_moved("layer_norm", (2, 16), "float16") is None


def test_b2_bench_fn_zero_arg_and_nontensor_args_sync_cuda():
    """B2: bench_fn syncs CUDA events for zero-arg lambdas and safely finds tensor device."""
    sync_calls = []

    class FakeEvent:
        def __init__(self, enable_timing=True):
            self.enable_timing = enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 0.25

    fake_cuda_tensor = MagicMock(spec=torch.Tensor)
    fake_cuda_tensor.is_cuda = True
    fake_cuda_tensor.device = torch.device("cuda", 0)

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "synchronize", side_effect=lambda dev=None: sync_calls.append(dev)),
        patch.object(torch.cuda, "Event", side_effect=FakeEvent),
    ):
        # 1. Zero-arg lambda
        res_lambda = opt_bench.bench_fn(lambda: None, warmup=1, iters=3, l2_flush=False)
        assert res_lambda.median_ms == 0.25
        assert len(sync_calls) == 2

        # 2. First positional arg is NOT a tensor
        sync_calls.clear()
        res_mixed = opt_bench.bench_fn(
            lambda n, t: t, 42, fake_cuda_tensor, warmup=1, iters=2, l2_flush=False
        )
        assert res_mixed.median_ms == 0.25
        assert len(sync_calls) == 2

        # 3. Explicit device='cpu' skips CUDA sync
        sync_calls.clear()
        opt_bench.bench_fn(lambda: None, warmup=1, iters=2, device="cpu")
        assert sync_calls == []


def test_b5_cache_autoloads_user_cache_and_handles_corrupt_json(tmp_path):
    """B5: TuningCache loads user_cache.json on init and warns gracefully on corrupt JSON."""
    c1 = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False)
    cfg = {"BLOCK_SIZE": 512, "num_warps": 4}
    c1.set(op="rms_norm", arch="sm_75", dtype="float16", bucket=(4, 512), config=cfg)
    path = c1.save_user_cache()
    assert path == tmp_path / "user_cache.json"

    c2 = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False)
    assert c2.get_user(op="rms_norm", arch="sm_75", dtype="float16", bucket=(4, 512)) == cfg

    # Corrupt JSON should warn, not crash
    (tmp_path / "user_cache.json").write_text("{not valid json", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match="Failed to load user tuning cache"):
        c3 = opt_cache.TuningCache(cache_dir=tmp_path, load_shipped=False)
    assert c3.get_user(op="rms_norm", arch="sm_75", dtype="float16", bucket=(4, 512)) is None


def test_hot_path_version_and_rev_caching():
    """Cached version and kernel revision lookups avoid repeated imports."""
    opt_cache.get_current_triton_version.cache_clear()
    opt_cache.get_current_kernel_rev.cache_clear()

    v1 = opt_cache.get_current_triton_version()
    v2 = opt_cache.get_current_triton_version()
    assert v1 == v2
    assert opt_cache.get_current_triton_version.cache_info().hits >= 1

    r1 = opt_cache.get_current_kernel_rev("rms_norm")
    r2 = opt_cache.get_current_kernel_rev("rms_norm")
    assert r1 == r2
    assert opt_cache.get_current_kernel_rev.cache_info().hits >= 1


def test_cli_bench_self_contained_and_rejects_unknown_op(capsys):
    """CLI bench runs without importing benchmarks.* and reports unsupported ops cleanly."""
    with patch.dict(sys.modules, {"benchmarks": None, "benchmarks.bench_norm": None}):
        rc = cli_main(["bench", "--op", "rms_norm", "--shape", "2", "16", "32", "--warmup", "1", "--iters", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "median=" in out
    assert "achieved_bw=" in out

    rc_bad = cli_main(["bench", "--op", "does_not_exist", "--shape", "2", "16"])
    assert rc_bad == 2
    err = capsys.readouterr().err
    assert "Supported ops:" in err


# ---------------------------------------------------------------------------
# Phase 2: B6-B16 (CPU structural/wrapper checks + CUDA-gated kernel tests)
# ---------------------------------------------------------------------------


def test_b6_cross_entropy_scalar_grad_guard():
    """B6: _cross_entropy_bwd_kernel handles scalar grad via IS_SCALAR_GRAD and stride_dloss."""
    src = inspect.getsource(core_ce._cross_entropy_bwd_kernel.fn)
    assert "IS_SCALAR_GRAD" in src
    assert "stride_dloss" in src
    assert "if IS_SCALAR_GRAD:" in src
    # Verify CPU parity for all reductions
    logits = torch.randn(4, 16, requires_grad=True)
    target = torch.randint(0, 16, (4,))
    for red in ("mean", "sum", "none"):
        loss = torch_loss.cross_entropy(logits, target, reduction=red)
        ref = torch.nn.functional.cross_entropy(logits, target, reduction=red)
        torch.testing.assert_close(loss, ref)


def test_b7_fused_linear_ce_cleanup_and_no_item_sync():
    """B7: dead kernel removed, float32 accumulation in bwd, no .item() sync in torch/loss.py."""
    assert not hasattr(core_flce, "_fused_linear_ce_fwd_kernel")
    flce_src = inspect.getsource(core_flce.fused_linear_cross_entropy_bwd)
    assert "dtype=torch.float32" in flce_src
    assert "dweight_acc.to(weight.dtype)" in flce_src
    loss_src = inspect.getsource(torch_loss)
    assert ".item()" not in loss_src


def test_b8_rms_norm_chunked_loop_present():
    """B8: rms_norm kernels support chunked loops when N > BLOCK_SIZE."""
    for fn in (
        core_rms_norm._rms_norm_fwd_kernel.fn,
        core_rms_norm._rms_norm_fwd_persistent_kernel.fn,
        core_rms_norm._rms_norm_bwd_kernel.fn,
    ):
        src = inspect.getsource(fn)
        assert "SINGLE_PASS" in src
        assert "range(0, N, BLOCK_SIZE)" in src


def test_b9_pick_injects_sm_count_for_persistent_variant():
    """B9: pick() injects prof.sm_count when selecting RMSNorm persistent variant."""
    cfg_t4 = opt_pick.pick("rms_norm", shape=(200, 512), dtype="float16", profile=T4_PROFILE)
    assert cfg_t4["variant"] == "persistent"
    assert cfg_t4["sm_count"] == T4_PROFILE.sm_count

    cfg_a100 = opt_pick.pick("rms_norm", shape=(500, 1024), dtype="float16", profile=A100_PROFILE)
    assert cfg_a100["variant"] == "persistent"
    assert cfg_a100["sm_count"] == A100_PROFILE.sm_count

    rms_src = inspect.getsource(core_rms_norm.rms_norm_fwd)
    assert 'cfg.get("sm_count", 40)' not in rms_src


def test_b10_norm_bwd_atomic_add_documented_and_fp32_accum():
    """B10: norm backward kernels document tl.atomic_add nondeterminism and accumulate in fp32."""
    for kfn, launcher in (
        (core_rms_norm._rms_norm_bwd_kernel.fn, core_rms_norm.rms_norm_bwd),
        (core_layer_norm._layer_norm_bwd_kernel.fn, core_layer_norm.layer_norm_bwd),
        (core_fused_add_norm._fused_add_rms_norm_bwd_kernel.fn, core_fused_add_norm.fused_add_norm_bwd),
        (core_fused_add_norm._fused_add_layer_norm_bwd_kernel.fn, core_fused_add_norm.fused_add_norm_bwd),
    ):
        doc = kfn.__doc__ or ""
        assert "tl.atomic_add" in doc
        assert "nondeterministic" in doc
        lsrc = inspect.getsource(launcher)
        assert "dtype=torch.float32" in lsrc


def test_b11_gelu_tanh_uses_stable_tanh():
    """B11: elementwise and GLU gelu_tanh kernels avoid exp(2*k) overflow."""
    for mod, kernels in (
        (core_elementwise, (core_elementwise._elementwise_fwd_kernel.fn, core_elementwise._elementwise_bwd_kernel.fn)),
        (core_glu, (core_glu._glu_fwd_kernel.fn, core_glu._glu_bwd_kernel.fn)),
    ):
        assert hasattr(mod, "_stable_tanh")
        for kfn in kernels:
            src = inspect.getsource(kfn)
            assert "_stable_tanh" in src
            assert "tl.exp(2.0 *" not in src


def test_b12_int64_indexing_and_glu_shape_validation():
    """B12: int64 program ID casts in kernels and shape checks in glu_fwd/glu_bwd."""
    for kfn in (
        core_rms_norm._rms_norm_fwd_kernel.fn,
        core_rms_norm._rms_norm_bwd_kernel.fn,
        core_layer_norm._layer_norm_fwd_kernel.fn,
        core_layer_norm._layer_norm_bwd_kernel.fn,
        core_fused_add_norm._fused_add_rms_norm_fwd_kernel.fn,
        core_fused_add_norm._fused_add_layer_norm_bwd_kernel.fn,
        core_ce._cross_entropy_fwd_kernel.fn,
        core_ce._cross_entropy_bwd_kernel.fn,
        core_elementwise._elementwise_fwd_kernel.fn,
        core_elementwise._elementwise_bwd_kernel.fn,
        core_glu._glu_fwd_kernel.fn,
        core_glu._glu_bwd_kernel.fn,
    ):
        assert ".to(tl.int64)" in inspect.getsource(kfn)

    with pytest.raises(ValueError, match="same shape"):
        core_glu.glu_fwd(torch.zeros(2, 4), torch.zeros(2, 8))
    with pytest.raises(ValueError, match="same shape"):
        core_glu.glu_bwd(torch.zeros(2, 4), torch.zeros(2, 4), torch.zeros(2, 8))
    with pytest.raises(ValueError, match="dy must match gate shape"):
        core_glu.glu_bwd(torch.zeros(2, 8), torch.zeros(2, 4), torch.zeros(2, 4))


def test_b13_b14_flash_decode_pow2_split_and_fp32_promotion():
    """B13/B14: decode reduce uses SPLIT_KV_CONST with mask_s and split promotes q/k/v to fp32."""
    dec_src = inspect.getsource(core_decode.flash_decode)
    assert "SPLIT_KV=SPLIT_KV_CONST" in dec_src
    reduce_src = inspect.getsource(core_decode._flash_decode_reduce_kernel.fn)
    assert "mask_s = offs_s < num_splits" in reduce_src
    split_src = inspect.getsource(core_decode._flash_decode_split_kernel.fn)
    assert split_src.count(".to(tl.float32)") >= 3


def test_b15_flash_fwd_all_masked_causal_guard():
    """B15: flash_fwd guards all-masked causal rows against (-inf) - (-inf) NaN."""
    fwd_src = inspect.getsource(core_flash_fwd._flash_fwd_kernel.fn)
    assert "is_all_masked" in fwd_src
    assert "new_m_safe" in fwd_src


def test_b16_flash_bwd_batch_strides_and_tensor_core_do():
    """B16: _bwd_preprocess_kernel uses batch strides; _flash_bwd_dkv_kernel keeps do in input dtype."""
    prep_src = inspect.getsource(core_flash_bwd._bwd_preprocess_kernel.fn)
    assert "batch_id = pid_bh // H_q" in prep_src
    assert "head_q = pid_bh % H_q" in prep_src
    assert "stride_ob" in prep_src and "batch_id * stride_ob" in prep_src
    assert "batch_id * stride_dob" in prep_src
    assert "batch_id * stride_db" in prep_src

    dkv_src = inspect.getsource(core_flash_bwd._flash_bwd_dkv_kernel.fn)
    assert "do = tl.load(dO_ptr + do_offset, mask=mask_m[:, None] & mask_d[None, :], other=0.0)\n" in dkv_src


# ---------------------------------------------------------------------------
# Phase 3: B17-B20
# ---------------------------------------------------------------------------


def test_b17_dispatch_bf16_fallback_on_pre_ampere():
    """B17: should_use_triton returns False for bfloat16 on compute capability < (8, 0)."""
    orig = stackkernels.get_backend()
    fake_bf16 = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device("cuda", 0))
    fake_fp16 = SimpleNamespace(is_cuda=True, dtype=torch.float16, device=torch.device("cuda", 0))
    try:
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
            for mode in ("auto", "triton"):
                stackkernels.set_backend(mode)
                assert _dispatch.should_use_triton(fake_bf16) is False
            stackkernels.set_backend("auto")
            assert _dispatch.should_use_triton(fake_fp16) is True

        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)):
            stackkernels.set_backend("auto")
            assert _dispatch.should_use_triton(fake_bf16) is True
    finally:
        stackkernels.set_backend(orig)


def test_b18_no_unused_broken_custom_op_stubs():
    """B18: unused custom_op stubs without autograd/opcheck are removed from torch wrappers."""
    for mod in (torch_norm, torch_loss, torch_activation, torch_attention, torch_embedding, torch_dropout):
        src = inspect.getsource(mod)
        assert "@torch.library.custom_op" not in src


def test_b19_rope_bounds_and_dropout_warning_and_jax_key():
    """B19: RoPE validates start_pos + S, Dropout warns on inplace=True, JAX dropout requires key."""
    x = torch.zeros(1, 4, 2, 8)
    cos = torch.zeros(6, 8)
    sin = torch.zeros(6, 8)
    with pytest.raises(ValueError, match="non-negative"):
        core_rope.rope_fwd(x, cos, sin, start_pos=-1)
    with pytest.raises(ValueError, match="cos table too short"):
        core_rope.rope_fwd(x, cos, sin, start_pos=3)
    with pytest.raises(ValueError, match="sin table too short"):
        core_rope.rope_fwd(x, torch.zeros(10, 8), sin, start_pos=3)
    with pytest.raises(ValueError, match="cos table too short"):
        core_rope.rope_bwd(x, cos, sin, start_pos=3)

    with pytest.warns(UserWarning, match="does not support in-place"):
        torch_dropout.Dropout(p=0.5, inplace=True)

    # Docstring notes CUDA graph seed behavior
    assert "CUDA Graph" in (torch_dropout.dropout.__doc__ or "")
    assert "CUDA Graph" in (torch_dropout.fused_dropout_add.__doc__ or "")

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from stackkernels.jax import dropout as jax_dropout
    from stackkernels.jax import fused_dropout_add as jax_fused_dropout_add

    jx = jnp.ones((4, 8), dtype=jnp.float32)
    with pytest.raises(ValueError, match="explicit JAX PRNG key"):
        jax_dropout(jx, p=0.5, training=True, key=None)
    with pytest.raises(ValueError, match="explicit JAX PRNG key"):
        jax_fused_dropout_add(jx, jx, p=0.5, training=True, key=None)
    # Eval mode and p=0 still work without key
    assert jnp.allclose(jax_dropout(jx, p=0.5, training=False, key=None), jx)
    assert jnp.allclose(jax_dropout(jx, p=0.0, training=True, key=None), jx)


def test_b20_version_packaging_and_truthful_readme():
    """B20: version unified to 0.2.0, triton moved out of required deps, README truthful."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        pyproject = tomllib.loads(pyproject_text)
        assert pyproject["project"]["version"] == "0.2.0"
        deps = pyproject["project"].get("dependencies", [])
        assert not any("triton" in d.lower() for d in deps)
        opt_deps = pyproject["project"].get("optional-dependencies", {})
        assert "triton" in opt_deps
    else:
        assert re.search(r'^version\s*=\s*"0\.2\.0"', pyproject_text, re.MULTILINE)
        deps_match = re.search(r"^dependencies\s*=\s*\[(.*?)\]", pyproject_text, re.MULTILINE | re.DOTALL)
        assert deps_match is not None and "triton" not in deps_match.group(1).lower()
        assert re.search(r"^triton\s*=\s*\[", pyproject_text, re.MULTILINE)
    assert stackkernels.__version__ == "0.2.0"

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.2.0]" in changelog

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "never import `torch`, `jax`, or `_opt`" not in readme
    assert "pure JAX reference" in readme
    assert "torch.matmul" in readme
    for stub in ("paged.py", "varlen.py", "kv_update.py", "topk_topp.py"):
        assert stub in readme


# ---------------------------------------------------------------------------
# GPU-only Triton kernel regression tests (skipped on CPU-only environments)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b6_cross_entropy_scalar_and_per_token_grad():
    torch.manual_seed(0)
    logits = torch.randn(32, 128, device="cuda", dtype=torch.float16, requires_grad=True)
    target = torch.randint(0, 128, (32,), device="cuda")
    for red in ("mean", "sum", "none"):
        l_ref = logits.detach().float().clone().requires_grad_(True)
        loss = torch_loss.cross_entropy(logits, target, reduction=red)
        ref = torch.nn.functional.cross_entropy(l_ref, target, reduction=red)
        torch.testing.assert_close(loss, ref, atol=1e-2, rtol=1e-2)
        grad_out = torch.ones_like(loss) if red == "none" else torch.tensor(1.5, device="cuda")
        logits.grad = None
        loss.backward(grad_out)
        ref.backward(grad_out)
        torch.testing.assert_close(logits.grad.float(), l_ref.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b7_fused_linear_ce_fp32_accum():
    torch.manual_seed(0)
    x = torch.randn(64, 32, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.randn(64, 32, device="cuda", dtype=torch.float16, requires_grad=True)
    b = torch.randn(64, device="cuda", dtype=torch.float16, requires_grad=True)
    t = torch.randint(0, 64, (64,), device="cuda")
    loss, lse = core_flce.fused_linear_cross_entropy_fwd(x, w, t, bias=b, chunk_size=8)
    dx, dw, db = core_flce.fused_linear_cross_entropy_bwd(
        torch.tensor(1.0, device="cuda"), x, w, t, lse, bias=b, chunk_size=8
    )
    x_r = x.detach().float().requires_grad_(True)
    w_r = w.detach().float().requires_grad_(True)
    b_r = b.detach().float().requires_grad_(True)
    ref = torch.nn.functional.cross_entropy(x_r @ w_r.t() + b_r, t, reduction="sum")
    ref.backward()
    torch.testing.assert_close(dx.float(), x_r.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dw.float(), w_r.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(db.float(), b_r.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b8_rms_norm_large_n_and_chunked_block():
    torch.manual_seed(0)
    x = torch.randn(4, 10000, device="cuda", dtype=torch.float16)
    w = torch.randn(10000, device="cuda", dtype=torch.float16)
    y, rstd = core_rms_norm.rms_norm_fwd(x, w, eps=1e-6, config={"BLOCK_SIZE": 4096, "num_warps": 8})
    x_f = x.float()
    ref = (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(torch.float16)
    torch.testing.assert_close(y, ref, atol=1e-2, rtol=1e-2)
    dy = torch.randn_like(x)
    dx, dw = core_rms_norm.rms_norm_bwd(dy, x, w, rstd)
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b11_gelu_tanh_large_inputs_no_nan():
    x = torch.tensor([-50.0, -20.0, -10.1, 0.0, 10.1, 20.0, 50.0], device="cuda", dtype=torch.float32)
    y = core_elementwise.elementwise_fwd(x, act="gelu", approximate="tanh")
    ref = torch.nn.functional.gelu(x, approximate="tanh")
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    dx = core_elementwise.elementwise_bwd(torch.ones_like(x), x, act="gelu", approximate="tanh")
    assert torch.isfinite(dx).all()

    yg = core_glu.glu_fwd(x, torch.ones_like(x), act="gelu")
    assert torch.isfinite(yg).all()
    dg, du = core_glu.glu_bwd(torch.ones_like(x), x, torch.ones_like(x), act="gelu")
    assert torch.isfinite(dg).all() and torch.isfinite(du).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b13_b14_flash_decode_non_pow2_and_large_fp16():
    torch.manual_seed(0)
    q = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.float16) * 20.0
    k = torch.randn(1, 2, 200, 64, device="cuda", dtype=torch.float16) * 20.0
    v = torch.randn(1, 2, 200, 64, device="cuda", dtype=torch.float16)
    out = core_decode.flash_decode(q, k, v)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b15_flash_fwd_causal_sq_gt_sk_no_nan():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 32, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.float16)
    out, _ = core_flash_fwd.flash_attn_fwd(q, k, v, is_causal=True)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_b16_flash_bwd_multibatch_gqa():
    torch.manual_seed(0)
    q = torch.randn(3, 4, 64, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(3, 2, 64, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(3, 2, 64, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    out = torch_attention.flash_attention(q, k, v, is_causal=True)
    do = torch.randn_like(out)
    out.backward(do)
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()
