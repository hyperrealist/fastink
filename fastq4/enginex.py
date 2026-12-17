"""Engine X (pfBNQHASMGDKLX, a5d80d8) installed in one call: the installs of bench/2026-12-08-q4-throttle/
q4throttle_bench.py's pfBNQHASMGDKLX arm, in the same order with the same settings, for scripts that need the
engine without a bench runner (checks, Stage B).

The process must start with MLX_MAX_OPS_PER_BUFFER=100000 MLX_MAX_MB_PER_BUFFER=100000 (since 2026-12-09; the
benches until then used 1000, which can time out the gate in long steps: fastq4/generate.py's requirements note;
generate.install refuses fewer than its minimums and warns below 100000). X's runs set Q4_QSALEN_BRANCH=0 Q4_QSALEN_TPL=2048: the defaults
here are those values.

usage: from fastq4 import enginex
       ctl = enginex.install(model, "models/qwen4-ext-il")     # after mlx_vlm.utils.load; returns the Controller
"""
from . import generate as fg

MOE_CFG = (2, 4, 2, 2, 2)   # rps_gu, rps_dn, nsh_gu, nsh_dn, froute (froute 2 since bench/2026-12-10-q4-router, rps_dn 4 since bench/2026-12-11-q4-down42)


def install(model, model_path, qsalen_branch=0, qsalen_tpl=(2048,)):
    from . import fused, gdn, gdnpf, kvplace, moe, moepf, prefill, qmmd, qsa, qsadec, qsaidx, qsalen, qsaskip
    from . import embedpf, novision, pleconv, plefuse, qsaidxpf
    ctl = fg.install(model)             # no prefill_layer_eval: the pf arms use prefill.install's buffers instead
    fg.set_enabled(True)
    fused.install()
    gdn.install(max_t=1)
    c = MOE_CFG
    moe.install(max_t=1, rps_gu=c[0], rps_dn=c[1], nsh_gu=c[2], nsh_dn=c[3], froute=int(c[4]))
    prefill.install(model, buffers=True, rows="ahead")
    qsa.install()
    fused.set_prefill(True)
    kvplace.install()
    qsadec.install()
    qsaidx.install()
    qsaidx.FUSED_SELECT = True
    moepf.install()
    gdnpf.install(lpr=8, pf=1, tgy=4)
    qmmd.install(qmmd.STAGE1)
    qsaskip.install()
    qsalen.install(branch=int(qsalen_branch), tpl_lens=[int(v) for v in qsalen_tpl])
    qsaidxpf.install()
    embedpf.install(model)
    pleconv.install()                   # the PLE layer's short conv (bench/2026-12-10-q4-ple)
    plefuse.install()                   # the PLE layer's glue in one exact kernel, decode and verify rows, over
                                        # prefill's wrapper (bench/2026-12-11-q4-plefusee)
    novision.detach(model, model_path)
    return ctl
