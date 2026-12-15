import pytest

from demo_steps.vram import (
    FLUX_WEIGHTS_GB,
    GpuSlot,
    MemoryLog,
    PromptEmbedCache,
    choose_flux_quant,
    flux_activation_gb,
    gguf_filename,
)


def test_activation_grows_with_canvas():
    assert flux_activation_gb(768) < flux_activation_gb(1024)


@pytest.mark.parametrize(
    "free_gb,max_side,expect",
    [
        (40.0, 1024, ("bf16", "none")),  # big card keeps original weights
        (14.5, 1024, ("Q8_0", "none")),  # 16 GB card after CUDA context
        (7.2, 768, ("Q3_K_S", "none")),  # 8 GB laptop: Q4 + activations does not fit
        (10.0, 768, ("Q5_K_S", "none")),
        (9.0, 768, ("Q4_K_S", "none")),
        (4.0, 768, ("Q4_K_S", "sequential")),  # nothing fits whole: stream layers from CPU
    ],
)
def test_choose_flux_quant(free_gb, max_side, expect):
    assert choose_flux_quant(free_gb, max_side) == expect


def test_choose_flux_quant_respects_forced_choice():
    assert choose_flux_quant(7.2, 768, forced="Q4_K_S") == ("Q4_K_S", "sequential")
    assert choose_flux_quant(9.0, 768, forced="Q4_K_S") == ("Q4_K_S", "none")


def test_gguf_names_match_hf_repo():
    assert gguf_filename("Q4_K_S") == "flux1-fill-dev-Q4_K_S.gguf"
    assert FLUX_WEIGHTS_GB["Q4_K_S"] == pytest.approx(6.81)


class FakeModel:
    def __init__(self, name, where):
        self.name, self.where = name, where
        where[name] = "cuda"

    def unload(self):
        self.where[self.name] = "cpu"


def test_gpu_slot_holds_one_model():
    where = {}
    slot = GpuSlot()
    a = slot.acquire("qwen", FakeModel("qwen", where))
    b = slot.acquire("sam", FakeModel("sam", where))
    assert where == {"qwen": "cpu", "sam": "cuda"}
    assert slot.acquire("sam", b) is b  # same model: no reload
    slot.release()
    assert list(where.values()) == ["cpu", "cpu"]
    assert [e for e in slot.events if e[0] == "unload"] == [("unload", "qwen"), ("unload", "sam")]
    del a


class FakeMem:
    def __init__(self):
        self.peak = 0.0

    def reset_peak(self):
        self.peak = 0.0

    def peak_gb(self):
        return self.peak

    def free_gb(self):
        return 7.0


def test_memory_log_records_peak_per_step():
    mem = FakeMem()
    log = MemoryLog(mem)
    with log.step("step2_qwen"):
        mem.peak = 3.4
    with log.step("step7_flux"):
        mem.peak = 6.9
    with log.step("step7_flux"):  # second seed: keep the max
        mem.peak = 6.5
    assert log.as_dict() == {"step2_qwen": 3.4, "step7_flux": 6.9}


def test_memory_log_without_gpu_is_noop():
    log = MemoryLog(None)
    with log.step("x"):
        pass
    assert log.as_dict() == {}


def test_memory_log_keeps_failed_step():
    mem = FakeMem()
    log = MemoryLog(mem)
    with pytest.raises(RuntimeError):
        with log.step("step7_flux"):
            mem.peak = 7.9
            raise RuntimeError("CUDA out of memory")
    assert log.as_dict() == {"step7_flux": 7.9}
    assert log.failed == "step7_flux"


def test_prompt_cache_encodes_once():
    calls = []
    store = {}
    cache = PromptEmbedCache(lambda p: calls.append(p) or ("emb", p), save_fn=store.__setitem__, load_fn=store.get)
    assert cache.get("a sky") == ("emb", "a sky")
    assert cache.get("a sky") == ("emb", "a sky")
    cache2 = PromptEmbedCache(lambda p: calls.append(p) or ("emb2", p), save_fn=store.__setitem__, load_fn=store.get)
    assert cache2.get("a sky") == ("emb", "a sky")  # from disk store, not re-encoded
    assert calls == ["a sky"]
