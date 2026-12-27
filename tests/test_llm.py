from echo.llm import DiskCachedLLM, FakeLLM


def test_cache_calls_backend_once(tmp_path):
    fake = FakeLLM({"Pune": "moved"})
    llm = DiskCachedLLM(fake, model="fake", cache_dir=tmp_path)

    assert llm.complete("I moved to Pune") == "moved"
    assert llm.complete("I moved to Pune") == "moved"
    assert fake.calls == 1

def test_cache_is_separate_per_model(tmp_path):
    fake = FakeLLM()
    
    DiskCachedLLM(fake, model="a", cache_dir=tmp_path).complete("hi")
    DiskCachedLLM(fake, model="b", cache_dir=tmp_path).complete("hi")
    assert fake.calls == 2