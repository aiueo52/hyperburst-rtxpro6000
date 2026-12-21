"""CLI and native C++ shortlist contracts exercised on CPU without a GPU."""
from __future__ import annotations

import pytest

from hyperburst_mistral5 import server


@pytest.mark.parametrize("precision", ["normal", "turbo"])
@pytest.mark.parametrize("spec_mode", ["linear3", "tree8"])
@pytest.mark.parametrize("name", [None, "rank", "model"])
def test_shortlist_round_trip(host_scheduler, precision, spec_mode, name):
    cli = server.build_parser()
    argv = ["--precision", precision, "--spec-mode", spec_mode]
    if name is not None:
        argv += ["--draft-shortlist", name]
    args, engine_args = server.resolve_engine_kwargs(cli, cli.parse_args(argv))
    assert (args.precision, args.spec_mode, args.draft_shortlist) == (precision, spec_mode, name or "model")
    assert engine_args["draft_shortlist"] == args.draft_shortlist
    if name is None:
        del engine_args["draft_shortlist"]
    e = host_scheduler.Engine(**engine_args)
    try:
        info = e.stats()
        assert info["fixture_draft_model"] == int((name or "model") == "model")
        assert info["fixture_turbo"] == int(precision == "turbo")
        assert info["fixture_tree8"] == int(spec_mode == "tree8")
        for k in (0, 1, 32768, 32769, 262144):
            d = e.submit([100], max_new_tokens=1, top_k=k).collect()
            assert d.finished and d.tokens == [100]
    finally:
        e.close()


@pytest.mark.parametrize("name", ["", "MODEL", "model ", "other", "0", "rank,model"])
def test_invalid_shortlist(host_scheduler, capsys, name):
    with pytest.raises(ValueError):
        host_scheduler.Engine(draft_shortlist=name)
    cli = server.build_parser()
    with pytest.raises(SystemExit) as stopped:
        cli.parse_args(["--draft-shortlist", name])
    assert stopped.value.code == 2
    assert "--draft-shortlist" in capsys.readouterr().err
